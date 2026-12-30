# ============================================================
# 1. IMPORTS
# ============================================================

import rasterio                        # biblioteca que lê e escreve geotiffs
import geopandas as gpd                # biblioteca de trabalho com dados geoespaciais
import numpy as np                     # biblioteca de operações matemáticas com vetores e matrizes
import pandas as pd                    # biblioteca de análise de dados e estatística
import matplotlib.pyplot as plt        # biblioteca de plotagem
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches  # usado na legenda dos mapas de classificação
import os                              # biblioteca para uso do sistema operacional

from rasterio.features import rasterize, sieve
from rasterio.enums import Resampling

from scipy.ndimage import (
    distance_transform_edt,
    binary_erosion,
    uniform_filter,
    zoom,
    label as cc_label,
    generate_binary_structure
)  # biblioteca para trabalhar com imagens n-dimensionais

from skimage.feature import graycomatrix, graycoprops  # trabalhar com textura GLCM

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
    accuracy_score,
    f1_score
)  # biblioteca para trabalhar com machine learning

from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.utils import resample
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier  # biblioteca própria para xgboost
from sklearn.svm import SVC, LinearSVC
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import Pipeline


from google.colab import drive  # biblioteca para operar coisas do google

drive.mount('/content/drive')  # solicita acesso ao drive

# ============================================================
# 2. CAMINHOS
# ============================================================

# dicionario contendo os caminhos do raster e do shp de cada reservatorio
scenes = {
    "Barra Bonita": {
        "raster": "/content/drive/MyDrive/Treino_e_teste/Barra_Bonita.tif",
        "shp":    "/content/drive/MyDrive/Treino_e_teste/Mascara_barra_bonita.shp"
    },
    "Paranoa": {
        "raster": "/content/drive/MyDrive/Treino_e_teste/Paranoa.tif",
        "shp":    "/content/drive/MyDrive/Treino_e_teste/Mascara_paranoa2.shp"
    },
    "Mimoso": {
        "raster": "/content/drive/MyDrive/Treino_e_teste/Mimoso.tif",
        "shp":    "/content/drive/MyDrive/Treino_e_teste/Mascara_mimoso.shp"
    },
    "Salto Grande": {
        "raster": "/content/drive/MyDrive/Treino_e_teste/Salto_Grande.tif",
        "shp":    "/content/drive/MyDrive/Treino_e_teste/Mascara_salto_grande.shp"
    },
    "Sao Roque": {
        "raster": "/content/drive/MyDrive/Treino_e_teste/Sao_Roque.tif",
        "shp":    "/content/drive/MyDrive/Treino_e_teste/treino-2023-24-09.shp"
    }
}

# pasta de saída no drive
OUTPUT_DIR = "/content/drive/MyDrive"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 3. TEXTURA — GLCM (Gray-Level Co-occurrence Matrix)
# ============================================================


def glcm(arr, size=5, levels=32, prop="contrast",
          distances=(1,), angles=(0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
          stride=2):
    if size % 2 == 0:
        raise ValueError("`size` deve ser um número ímpar.")

    h, w = arr.shape
    half = size // 2

    # --- Quantização robusta em `levels` níveis inteiros -------------
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        # Cena sem nenhum valor válido: devolve mapa de textura nulo
        # em vez de estourar erro no np.percentile.
        return np.zeros((h, w), dtype=np.float32)

    vmin, vmax = np.percentile(finite, [1, 99])
    if vmax <= vmin:
        vmax = vmin + 1e-6

    arr_filled  = np.nan_to_num(arr, nan=vmin)
    arr_clipped = np.clip(arr_filled, vmin, vmax)
    arr_q       = ((arr_clipped - vmin) / (vmax - vmin) * (levels - 1))
    arr_q       = arr_q.astype(np.uint8)

    # --- Preenchimento de borda por reflexão --------------------------
    arr_padded = np.pad(arr_q, half, mode="reflect")

    rows = list(range(0, h, stride))
    cols = list(range(0, w, stride))
    small = np.zeros((len(rows), len(cols)), dtype=np.float32)

    for ii, i in enumerate(rows):
        for jj, j in enumerate(cols):
            window = arr_padded[i:i + size, j:j + size]
            mat = graycomatrix(
                window,
                distances=list(distances),
                angles=list(angles),
                levels=levels,
                symmetric=True,
                normed=True
            )
            small[ii, jj] = graycoprops(mat, prop).mean()

    if stride == 1:
        return small.astype(np.float32)

    # --- Reamostragem de volta para a resolução original --------------
    zoom_r = h / small.shape[0]
    zoom_c = w / small.shape[1]
    texture_map = zoom(small, (zoom_r, zoom_c), order=1)

    # Corrige eventuais diferenças de 1 pixel por arredondamento
    texture_map = texture_map[:h, :w]
    if texture_map.shape != (h, w):
        texture_map = np.pad(
            texture_map,
            ((0, h - texture_map.shape[0]), (0, w - texture_map.shape[1])),
            mode="edge"
        )

    return texture_map.astype(np.float32)


def compute_ndvi_textures(ndvi, texture_stride=2):
    t5x5 = glcm(ndvi, size=5, stride=texture_stride)
    t3x3 = glcm(ndvi, size=3, stride=texture_stride)
    return t5x5, t3x3


# ============================================================
# 4. FEATURES
# ============================================================

# descrevendo quais serão as variáveis preditivas para o classificador de
# água e não água e depois para o classificador geral.

WATER_FEATURES = [
    "B2", "B3", "B4", "B8", "B11",
    "SAVI", "WAVI", "MNDWI", "NDVI",
    "TEXTURE_NDVI_5x5",
    "TEXTURE_NDVI_3x3"
]

DIST_FEATURES = ["DIST_WATER"]

ALL_FEATURES = WATER_FEATURES + DIST_FEATURES

WATER_CLASS_CODE      = 0
SOIL_CLASS_CODE       = 1
MACROPHYTE_CLASS_CODE = 2

# ============================================================
# 5. REGRA FÍSICA DE PROXIMIDADE À ÁGUA
# ============================================================

# Teto (em pixels) usado para normalizar DIST_WATER.
DIST_NORM_CAP_PX = 200

# Distância máxima (em pixels) que a margem de uma mancha de macrófita
# pode estar da água mais próxima para a mancha inteira ser aceita
# como fisicamente plausível.
MAX_MACROPHYTE_DIST_PX = 5


def enforce_water_proximity_connected(pred_map, dist_water_px,
                                       max_dist=MAX_MACROPHYTE_DIST_PX,
                                       macrophyte_code=MACROPHYTE_CLASS_CODE,
                                       soil_code=SOIL_CLASS_CODE):

    pred_map      = np.asarray(pred_map)
    dist_water_px = np.asarray(dist_water_px)

    macro_mask = (pred_map == macrophyte_code)
    if not macro_mask.any():
        return pred_map.copy(), 0

    structure = generate_binary_structure(2, 2)   # 8-conectividade
    labeled, _ = cc_label(macro_mask, structure=structure)

    # Sementes: pixels de macrófita que já satisfazem a regra local de
    # proximidade — servem para "validar" o componente conexo inteiro.
    seed_mask   = macro_mask & (dist_water_px <= max_dist)
    seed_labels = np.unique(labeled[seed_mask])
    seed_labels = seed_labels[seed_labels != 0]

    keep_mask = np.isin(labeled, seed_labels) if seed_labels.size > 0 \
        else np.zeros_like(macro_mask)

    reject_mask = macro_mask & ~keep_mask
    n_corrected = int(reject_mask.sum())

    pred_corrected = pred_map.copy()
    pred_corrected[reject_mask] = soil_code
    return pred_corrected, n_corrected


# ============================================================
# 5b. FILTRO SIEVE — REMOÇÃO DE POLÍGONOS PEQUENOS (RUÍDO)
# ============================================================

PIXEL_SIZE_M          = 10.0
MIN_POLYGON_AREA_M2   = 2000.0  # área mínima de polígono a preservar (m²)
MIN_POLYGON_SIZE_PX   = int(round(MIN_POLYGON_AREA_M2 / (PIXEL_SIZE_M ** 2)))


def sieve_classification_map(pred_map, valid_data_mask,
                              min_size_px=MIN_POLYGON_SIZE_PX,
                              connectivity=8):

    pred_map        = np.asarray(pred_map)
    valid_data_mask = np.asarray(valid_data_mask)

    # rasterio.features.sieve exige um raster inteiro e uma máscara
    # uint8/bool do mesmo shape; convertemos e devolvemos no dtype
    # original ao final.
    pred_int = pred_map.astype(np.int32, copy=True)
    mask_u8  = valid_data_mask.astype(np.uint8)

    pred_sieved = sieve(
        pred_int, size=min_size_px,
        mask=mask_u8, connectivity=connectivity
    ).astype(pred_map.dtype)

    # "Alterado" só conta pixels que de fato mudaram de classe dentro
    # da área de dado válido (pixels inválidos nunca são tocados).
    changed = (pred_sieved != pred_map) & valid_data_mask
    n_changed = int(changed.sum())

    return pred_sieved, n_changed


# ============================================================
# 6. PROCESSAMENTO DE CENA
# ============================================================

def process_scene(raster_path, shp_path, water_model, texture_stride=2,
                   textures=None):
    # lendo as bandas do raster
    src = rasterio.open(raster_path)

    B2  = src.read(1).astype(np.float32)
    B3  = src.read(2).astype(np.float32)
    B4  = src.read(3).astype(np.float32)
    B8  = src.read(4).astype(np.float32)

    B11 = src.read(5, out_shape=(src.height, src.width),
                    resampling=Resampling.nearest).astype(np.float32)

    SAVI  = src.read(7).astype(np.float32)
    WAVI  = src.read(8).astype(np.float32)
    MNDWI = src.read(9).astype(np.float32)
    NDVI  = src.read(10).astype(np.float32)

    # texturas de NDVI: reaproveita o cache se fornecido, só calcula
    # do zero se não houver cache disponível
    if textures is None:
        texture_ndvi_5x5, texture_ndvi_3x3 = compute_ndvi_textures(
            NDVI, texture_stride)
    else:
        texture_ndvi_5x5, texture_ndvi_3x3 = textures

    # alinhando o sistema de referencia de coordenadas do shp e do raster
    gdf    = gpd.read_file(shp_path).to_crs(src.crs)
    shapes = [(geom, value) for geom, value in zip(gdf.geometry, gdf["class"])]

    # transformando o shp em raster
    label_raster = rasterize(
        shapes=shapes,
        out_shape=src.shape,
        transform=src.transform,
        fill=-1,
        dtype=np.int16
    )

    # removendo dois pixels válidos da borda de cada polígono (tornando-os inválidos)
    valid  = label_raster != -1
    eroded = binary_erosion(valid, iterations=2)
    label_raster[~eroded] = -1

    # empilhando os valores usados pelo water_model
    base_stack = np.stack([
        B2, B3, B4, B8, B11,
        SAVI, WAVI, MNDWI, NDVI,
        texture_ndvi_5x5,
        texture_ndvi_3x3
    ], axis=-1)

    # máscara de água
    if water_model is None:
        water_mask = MNDWI > 0
    else:
        flat = pd.DataFrame(
            base_stack.reshape(-1, base_stack.shape[-1]),
            columns=WATER_FEATURES
        )
        pred       = water_model.predict(flat).reshape(src.height, src.width)
        water_mask = pred == 1

    distance_water_px = distance_transform_edt(~water_mask).astype(np.float32)
    distance_water_norm = np.clip(
        distance_water_px / DIST_NORM_CAP_PX, 0.0, 1.0
    ).astype(np.float32)

    stack_features = np.stack([
        B2, B3, B4, B8, B11,
        SAVI, WAVI, MNDWI, NDVI,
        texture_ndvi_5x5,
        texture_ndvi_3x3,
        distance_water_norm      # feature de treino (normalizada, teto fixo)
    ], axis=-1)

    stack = np.concatenate(
        [stack_features, distance_water_px[:, :, None]], axis=-1
    )   # última coluna = DIST_WATER_PX cru — NÃO é feature de treino,
        # mantida só para aplicar a regra de proximidade após a
        # predição (ver enforce_water_proximity_connected)

    valid_data_mask = (
        np.isfinite(B2) & np.isfinite(B3) & np.isfinite(B4) &
        np.isfinite(B8) & np.isfinite(B11)
    )

    mask = (
        (label_raster != -1) &
        valid_data_mask &
        np.all(np.isfinite(stack), axis=-1)
    )

    X  = stack[mask]
    y  = label_raster[mask]
    df = pd.DataFrame(X, columns=ALL_FEATURES + ["DIST_WATER_PX"])
    df["class"] = y

    # Guardar shape e transform para U-Net
    df.attrs["height"]       = src.height
    df.attrs["width"]        = src.width
    df.attrs["transform"]    = src.transform
    df.attrs["crs"]          = src.crs
    df.attrs["mask"]         = mask
    df.attrs["label_raster"] = label_raster
    df.attrs["stack_full"]           = stack_features   # (H, W, 13)
    df.attrs["dist_water_px_full"]   = distance_water_px  # (H, W)
    df.attrs["valid_data_mask_full"] = valid_data_mask     # (H, W) True = dado válido

    return df

# ============================================================
# 7. U-NET ResNet34  (implementação PyTorch nativa)
# ============================================================

# ---- Dependências -------------------------------------------

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    TORCH_OK = True
except ImportError:
    TORCH_OK = False
    print("[AVISO] PyTorch não encontrado. Instalando...")

if not TORCH_OK:
    import subprocess
    subprocess.run(["pip", "install", "torch", "torchvision", "--quiet"],
                    check=True)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    TORCH_OK = True

# ---- Blocos ResNet ------------------------------------------


class ResidualBlock(nn.Module):
    """Bloco residual básico (ResNet-34 usa blocos com 2x conv 3×3)."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3,
                                stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                                stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_channels)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.downsample(x)
        return self.relu(out + identity)


def make_layer(in_ch, out_ch, blocks, stride=1):
    layers = [ResidualBlock(in_ch, out_ch, stride)]
    for _ in range(1, blocks):
        layers.append(ResidualBlock(out_ch, out_ch))
    return nn.Sequential(*layers)


# ---- Decodificador (bloco de upsampling) --------------------

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_channels, out_channels,
                                        kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels,
                       3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = self.up(x)
        # Ajuste de tamanho (caso haja diferença de 1 pixel)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:])
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ---- U-Net ResNet34 -----------------------------------------

class UNetResNet34(nn.Module):

    def __init__(self, in_channels=16, num_classes=3):
        super().__init__()

        # Encoder – stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)

        # Encoder – camadas ResNet-34: [3, 4, 6, 3] blocos
        self.layer1 = make_layer(64,  64,  3, stride=1)
        self.layer2 = make_layer(64,  128, 4, stride=2)
        self.layer3 = make_layer(128, 256, 6, stride=2)
        self.layer4 = make_layer(256, 512, 3, stride=2)

        # Bridge
        self.bridge = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

        # Decoder
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64,  64)
        self.dec1 = DecoderBlock(64,  64,  64)

        # Upsampling final (stem reduziu /2, pool reduziu /2)
        self.final_up  = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.final_up2 = nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2)

        # Cabeça de classificação
        self.classifier = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        # Guardar tamanho original
        h0, w0 = x.shape[2], x.shape[3]

        # Encoder
        x0 = self.stem(x)                # /2
        x1 = self.layer1(self.pool(x0))  # /4
        x2 = self.layer2(x1)             # /8
        x3 = self.layer3(x2)             # /16
        x4 = self.layer4(x3)             # /32

        # Bridge
        b = self.bridge(x4)

        # Decoder com skip connections
        d = self.dec4(b,  x3)
        d = self.dec3(d,  x2)
        d = self.dec2(d,  x1)
        d = self.dec1(d,  x0)

        d = self.final_up(d)
        d = self.final_up2(d)

        # Garantir tamanho original
        if d.shape[2:] != (h0, w0):
            d = F.interpolate(d, size=(h0, w0), mode='bilinear',
                               align_corners=False)

        return self.classifier(d)


# ---- Dataset para patches -----------------------------------

PATCH_SIZE = 64
STRIDE     = 32   # overlap 50%


class PatchDataset(Dataset):

    def __init__(self, stack, label_raster, patch_size=PATCH_SIZE,
                 stride=STRIDE, augment=False):
        """
        stack        : (H, W, C) float32
        label_raster : (H, W) int16  (-1 = sem label)
        """
        self.stack      = stack
        self.labels     = label_raster
        self.patch_size = patch_size
        self.augment    = augment
        H, W, _         = stack.shape
        self.patches    = []

        for r in range(0, H - patch_size + 1, stride):
            for c in range(0, W - patch_size + 1, stride):
                lbl_patch = label_raster[r:r+patch_size, c:c+patch_size]
                if (lbl_patch != -1).any():
                    self.patches.append((r, c))

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        r, c  = self.patches[idx]
        ps    = self.patch_size
        feat  = self.stack[r:r+ps, c:c+ps, :]    # (ps, ps, C)
        label = self.labels[r:r+ps, c:c+ps]       # (ps, ps)

        # Substituir -1 por 0 (ignore_index no loss)
        label_out = np.where(label == -1, 0, label).astype(np.int64)
        mask_out  = (label != -1).astype(np.float32)

        feat_t  = torch.from_numpy(feat.transpose(2, 0, 1))   # (C, ps, ps)
        label_t = torch.from_numpy(label_out)                  # (ps, ps)
        mask_t  = torch.from_numpy(mask_out)                   # (ps, ps)

        if self.augment:
            # Flip horizontal e vertical aleatório
            if torch.rand(1) > 0.5:
                feat_t  = torch.flip(feat_t,  dims=[2])
                label_t = torch.flip(label_t, dims=[1])
                mask_t  = torch.flip(mask_t,  dims=[1])
            if torch.rand(1) > 0.5:
                feat_t  = torch.flip(feat_t,  dims=[1])
                label_t = torch.flip(label_t, dims=[0])
                mask_t  = torch.flip(mask_t,  dims=[0])

        return feat_t, label_t, mask_t


# ---- Treinamento e inferência U-Net -------------------------

def train_unet(train_scenes_data, num_classes=3, n_epochs=20,
               batch_size=16, lr=1e-3, device=None):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"  [U-Net] device: {device}")

    model = UNetResNet34(in_channels=len(ALL_FEATURES),
                          num_classes=num_classes).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                   weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs)

    # Peso extra para macrófitas (classe 2)
    class_weights = torch.tensor([1.0, 1.0, 10.0], device=device)
    criterion     = nn.CrossEntropyLoss(weight=class_weights,
                                         ignore_index=-1,
                                         reduction='none')

    # Dataset
    datasets = []
    for stack_hwc, label_hw in train_scenes_data:
        ds = PatchDataset(stack_hwc, label_hw, augment=True)
        if len(ds) > 0:
            datasets.append(ds)

    from torch.utils.data import ConcatDataset
    full_ds = ConcatDataset(datasets)
    loader  = DataLoader(full_ds, batch_size=batch_size,
                          shuffle=True, num_workers=2, pin_memory=True)

    model.train()

    for epoch in range(n_epochs):
        total_loss = 0.0
        n_batches  = 0

        for feat, label, mask in loader:
            feat  = feat.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            mask  = mask.to(device, non_blocking=True)

            optimizer.zero_grad()

            logits = model(feat)                   # (B, C, H, W)
            loss   = criterion(logits, label)      # (B, H, W)

            # Aplicar máscara de pixels válidos
            loss = (loss * mask).sum() / (mask.sum() + 1e-6)
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        avg = total_loss / max(n_batches, 1)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    Epoch [{epoch+1:2d}/{n_epochs}]  loss: {avg:.4f}")

    return model


@torch.no_grad()
def predict_unet(model, stack_hwc, label_hw, device=None,
                  patch_size=PATCH_SIZE, dist_water_px=None,
                  max_dist=MAX_MACROPHYTE_DIST_PX,
                  macrophyte_code=MACROPHYTE_CLASS_CODE,
                  soil_code=SOIL_CLASS_CODE,
                  return_full_map=False):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    H, W, C = stack_hwc.shape
    num_classes = model.classifier.out_channels

    acc_logits = np.zeros((H, W, num_classes), dtype=np.float32)
    acc_count  = np.zeros((H, W), dtype=np.int32)

    # Stride = patch_size (sem overlap na inferência para velocidade)
    for r in range(0, H, patch_size):
        for c in range(0, W, patch_size):
            r_end = min(r + patch_size, H)
            c_end = min(c + patch_size, W)
            ph, pw = r_end - r, c_end - c

            # Pad se necessário
            feat_np = stack_hwc[r:r_end, c:c_end, :]          # (ph, pw, C)
            feat_np = np.pad(
                feat_np,
                ((0, patch_size - ph), (0, patch_size - pw), (0, 0)),
                mode='reflect'
            )

            feat_t = torch.from_numpy(
                feat_np.transpose(2, 0, 1)[None]
            ).to(device)                                        # (1, C, ps, ps)

            logits = model(feat_t)[0].cpu().numpy()            # (num_classes, ps, ps)

            acc_logits[r:r_end, c:c_end] += (
                logits[:, :ph, :pw].transpose(1, 2, 0)
            )
            acc_count[r:r_end, c:c_end] += 1

    # Média dos logits sobrepostos
    pred_map = np.argmax(
        acc_logits / np.maximum(acc_count[:, :, None], 1),
        axis=-1
    ).astype(np.int16)

    n_corrected = 0
    if dist_water_px is not None:
        # Regra de proximidade por componentes conexos, em vez de
        # pixel a pixel — ver enforce_water_proximity_connected
        # (Seção 5) para a justificativa.
        pred_map, n_corrected = enforce_water_proximity_connected(
            pred_map, dist_water_px,
            max_dist=max_dist,
            macrophyte_code=macrophyte_code,
            soil_code=soil_code
        )

    valid_mask = label_hw != -1
    y_true = label_hw[valid_mask]
    y_pred = pred_map[valid_mask]

    if return_full_map:
        return y_true, y_pred, n_corrected, pred_map
    return y_true, y_pred, n_corrected


def permutation_importance_unet(model, stack_hwc, label_hw, dist_water_px,
                                 feature_names, device=None, n_repeats=5,
                                 random_state=42):
    """
    Importância de variáveis por permutação para a U-Net.

    Não existe um equivalente de `feature_importances_` (RF/XGB) nem de
    `coef_` (SVM linear) para uma CNN — a importância de canal aqui é
    estimada empiricamente: embaralha-se, entre os pixels rotulados
    válidos da cena de teste, os valores de UM canal por vez (mantendo
    os demais intactos), roda-se a inferência de novo e mede-se quanto
    o F1 ponderado cai em relação à baseline (sem embaralhar nada). A
    permutação é feita apenas entre pixels válidos (não em toda a
    imagem) para não introduzir ruído de pixels sem rótulo na métrica.
    Quanto maior a queda média de F1, mais o modelo depende daquele
    canal nessa cena/fold.

    Custo: 1 inferência completa da cena por repetição por canal, então
    o tempo total escala com `n_channels * n_repeats`. `n_repeats` é
    deliberadamente pequeno (padrão 5) para manter isso viável em uma
    U-Net rodando por cena a cada fold LOSO — se tempo de GPU permitir,
    aumentar `n_repeats` reduz a variância da estimativa.
    """
    rng = np.random.default_rng(random_state)

    y_true_base, y_pred_base, _ = predict_unet(
        model, stack_hwc, label_hw, device=device,
        dist_water_px=dist_water_px
    )
    baseline_f1 = f1_score(y_true_base, y_pred_base, average='weighted')

    valid_mask = label_hw != -1
    n_channels = stack_hwc.shape[-1]
    importances_mean = np.zeros(n_channels, dtype=np.float64)
    importances_std  = np.zeros(n_channels, dtype=np.float64)

    for ch in range(n_channels):
        drops = []
        for _ in range(n_repeats):
            stack_perm = stack_hwc.copy()
            channel_full = stack_perm[:, :, ch]
            permuted_valid = rng.permutation(channel_full[valid_mask])
            channel_full = channel_full.copy()
            channel_full[valid_mask] = permuted_valid
            stack_perm[:, :, ch] = channel_full

            y_true_p, y_pred_p, _ = predict_unet(
                model, stack_perm, label_hw, device=device,
                dist_water_px=dist_water_px
            )
            f1_p = f1_score(y_true_p, y_pred_p, average='weighted')
            drops.append(baseline_f1 - f1_p)

        importances_mean[ch] = np.mean(drops)
        importances_std[ch]  = np.std(drops)

    imp_df = (
        pd.DataFrame({
            "Variavel":         feature_names,
            "Importancia":      importances_mean,
            "Importancia_std":  importances_std
        })
        .sort_values("Importancia", ascending=False)
    )
    return imp_df, baseline_f1


# ---- Auxiliar: recuperar stack (H, W, C) e label (H, W) -----

def build_stack_from_raster(raster_path, shp_path, water_mask=None,
                             texture_stride=2, textures=None):

    src = rasterio.open(raster_path)

    B2  = src.read(1).astype(np.float32)
    B3  = src.read(2).astype(np.float32)
    B4  = src.read(3).astype(np.float32)
    B8  = src.read(4).astype(np.float32)

    B11 = src.read(5, out_shape=(src.height, src.width),
                    resampling=Resampling.nearest).astype(np.float32)

    SAVI  = src.read(7).astype(np.float32)
    WAVI  = src.read(8).astype(np.float32)
    MNDWI = src.read(9).astype(np.float32)
    NDVI  = src.read(10).astype(np.float32)

    if textures is None:
        texture_ndvi_5x5, texture_ndvi_3x3 = compute_ndvi_textures(
            NDVI, texture_stride)
    else:
        texture_ndvi_5x5, texture_ndvi_3x3 = textures

    if water_mask is None:
        water_mask = MNDWI > 0

    dist_water_px = distance_transform_edt(~water_mask).astype(np.float32)
    dist_water_norm = np.clip(
        dist_water_px / DIST_NORM_CAP_PX, 0.0, 1.0
    ).astype(np.float32)

    stack = np.stack([
        B2, B3, B4, B8, B11,
        SAVI, WAVI, MNDWI, NDVI,
        texture_ndvi_5x5,
        texture_ndvi_3x3,
        dist_water_norm
    ], axis=-1)                                           # (H, W, len(ALL_FEATURES))

    # Normalização por canal (z-score robusto)
    for ch in range(stack.shape[-1]):
        ch_data = stack[:, :, ch]
        finite  = ch_data[np.isfinite(ch_data)]
        if len(finite) > 0:
            mu  = np.median(finite)
            std = np.std(finite) + 1e-8
            stack[:, :, ch] = np.where(
                np.isfinite(ch_data),
                (ch_data - mu) / std,
                0.0
            )

    # Labels
    gdf    = gpd.read_file(shp_path).to_crs(src.crs)
    shapes = [(g, c) for g, c in zip(gdf.geometry, gdf["class"])]
    label_hw = rasterize(
        shapes=shapes,
        out_shape=src.shape,
        transform=src.transform,
        fill=-1,
        dtype=np.int16
    )

    return stack, label_hw, dist_water_px

# ============================================================
# PERFIL ESPECTRAL (mantido do código original)
# ============================================================


def spectral_statistics(raster_path, shp_path):
    src   = rasterio.open(raster_path)
    bands = {
        "B2": src.read(1).astype(np.float32),
        "B3": src.read(2).astype(np.float32),
        "B4": src.read(3).astype(np.float32),
        "B8": src.read(4).astype(np.float32),
        "B11": src.read(5, out_shape=(src.height, src.width),
                         resampling=Resampling.nearest).astype(np.float32)
    }
    gdf    = gpd.read_file(shp_path).to_crs(src.crs)
    shapes = [(geom, value) for geom, value in zip(gdf.geometry, gdf["class"])]
    labels = rasterize(shapes=shapes, out_shape=src.shape,
                        transform=src.transform, fill=-1)
    results = []
    for cls in sorted(np.unique(labels)):
        if cls == -1:
            continue
        mask = labels == cls
        row  = {"class": cls}
        for band_name, band in bands.items():
            values = band[mask]
            values = values[np.isfinite(values)]
            row[f"{band_name}_mean"] = np.mean(values)
            row[f"{band_name}_std"]  = np.std(values)
        results.append(row)
    return pd.DataFrame(results)


def plot_spectral_profiles(stats_df, scene_name):
    band_names  = ["B2", "B3", "B4", "B8", "B11"]
    class_names = {0: "Água", 1: "Solo", 2: "Macrófitas"}
    plt.figure(figsize=(8, 5))
    for _, row in stats_df.iterrows():
        cls  = row["class"]
        mean = np.array([row[f"{b}_mean"] for b in band_names])
        std  = np.array([row[f"{b}_std"]  for b in band_names])
        plt.plot(band_names, mean, marker="o", linewidth=2,
                  label=class_names.get(cls, str(cls)))
        plt.fill_between(band_names, mean - std, mean + std, alpha=0.25)
    plt.title(f"Perfil espectral - {scene_name}")
    plt.ylabel("Reflectância")
    plt.xlabel("Bandas")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


for scene_name, paths in scenes.items():
    stats = spectral_statistics(paths["raster"], paths["shp"])
    plot_spectral_profiles(stats, scene_name)


# ============================================================
# 7a. PASSAGEM 0 — PRÉ-CÁLCULO DE TEXTURA (uma vez por cena)
# ============================================================

print("\nPASSAGEM 0 — pré-calculando texturas GLCM de NDVI (uma única vez por cena)")

texture_cache = {}
for name, paths in scenes.items():
    print(f"  {name}")
    with rasterio.open(paths["raster"]) as src_tmp:
        NDVI_tmp = src_tmp.read(10).astype(np.float32)
    texture_cache[name] = compute_ndvi_textures(NDVI_tmp, texture_stride=2)

# ============================================================
# 7. PASSAGEM 1 — FEATURES BASE (water_model=None)
# ============================================================

print("\nPASSAGEM 1 — lendo features base de todas as cenas")

base_data = {}
for name, paths in scenes.items():
    print(f"  {name}")
    df = process_scene(paths["raster"], paths["shp"], water_model=None,
                        textures=texture_cache[name])
    base_data[name] = df

# ============================================================
# 8. PASSAGEM 2 — TREINAR E AVALIAR WATER_MODELS (LOSO)
# ============================================================

print("\nPASSAGEM 2 — treinando e avaliando water_model para cada fold (LOSO)")

MAX_WATER_SAMPLES  = 150_000
water_models       = {}
water_model_results = []

# ------------------------------------------------------------
# Configuração do SVM (usada mais abaixo, no loop LOSO principal)
# ------------------------------------------------------------
# RBF puro (SVC) escala mal (O(n^2)-O(n^3) no fit, predict caro
# proporcional ao nº de vetores de suporte) — inviável nos volumes de
# pixel deste pipeline sem capar bastante o treino. A alternativa é
# aproximar o kernel RBF via Nystroem (mapeia as features para um
# espaço de dimensão finita que aproxima o produto interno do kernel)
# e treinar um classificador LINEAR nesse espaço aproximado — o custo
# de fit/predict passa a ser essencialmente linear em n, então dá para
# usar TODO o treino balanceado sem capar.
SVM_USE_KERNEL_APPROX     = True   # False = volta ao SVC(kernel='rbf') original
SVM_APPROX_N_COMPONENTS   = 300    # dimensão do espaço aproximado; mais
                                     # componentes = aproximação mais fiel
                                     # ao RBF real, porém mais lento
SVM_MAX_TRAIN_SAMPLES_RBF = 20_000  # cap só usado se SVM_USE_KERNEL_APPROX=False
PERM_MAX_TEST_SAMPLES     = 5_000   # cap de teste para permutation_importance do SVM

for held_out in scenes.keys():
    train_scenes = [df for name, df in base_data.items()
                     if name != held_out]
    wdf = pd.concat(train_scenes, ignore_index=True)
    wdf["water"] = (wdf["class"] == WATER_CLASS_CODE).astype(int)

    if len(wdf) > MAX_WATER_SAMPLES:
        wdf = (
            wdf.groupby("water", group_keys=False)
               .apply(lambda x: x.sample(
                   min(len(x), MAX_WATER_SAMPLES // 2), random_state=42))
               .reset_index(drop=True)
        )

    wm = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    wm.fit(wdf[WATER_FEATURES], wdf["water"])
    water_models[held_out] = wm

    # --- Avaliação LOSO do water_model na cena deixada de fora --------
    # (pedido do usuário: métricas de desempenho do classificador
    # água vs não-água que alimenta o DIST_WATER)
    test_wdf = base_data[held_out]
    y_true_w = (test_wdf["class"] == WATER_CLASS_CODE).astype(int)
    y_pred_w = wm.predict(test_wdf[WATER_FEATURES])

    acc_w   = accuracy_score(y_true_w, y_pred_w)
    f1_w    = f1_score(y_true_w, y_pred_w, average="binary", zero_division=0)
    kappa_w = cohen_kappa_score(y_true_w, y_pred_w)

    print(f"\n  water_model — teste = {held_out}  (treino: {len(wdf)} amostras)")
    print(f"    Accuracy: {acc_w:.4f} | F1: {f1_w:.4f} | Kappa: {kappa_w:.4f}")
    print(classification_report(y_true_w, y_pred_w,
                                 target_names=["Não-água", "Água"]))

    cm_w      = confusion_matrix(y_true_w, y_pred_w, labels=[0, 1])
    cm_w_norm = confusion_matrix(y_true_w, y_pred_w, labels=[0, 1],
                                  normalize="true")

    fig, axes_w = plt.subplots(1, 2, figsize=(11, 5))
    for ax_w, mat, is_norm, ttl in zip(
        axes_w, [cm_w, cm_w_norm], [False, True], ["Absoluta", "Normalizada"]
    ):
        im = ax_w.imshow(mat, cmap="Blues", vmin=0, vmax=(1 if is_norm else None))
        ax_w.set_xticks([0, 1]); ax_w.set_yticks([0, 1])
        ax_w.set_xticklabels(["Não-água", "Água"])
        ax_w.set_yticklabels(["Não-água", "Água"])
        ax_w.set_xlabel("Predito"); ax_w.set_ylabel("Real")
        ax_w.set_title(f"water_model — {held_out}\nMatriz {ttl}")
        for i in range(2):
            for j in range(2):
                val = mat[i, j]
                txt = f"{val:.2%}" if is_norm else f"{val}"
                ax_w.text(j, i, txt, ha="center", va="center", color="black")
        plt.colorbar(im, ax=ax_w)
    plt.tight_layout()
    plt.show()

    water_model_results.append({
        "scene_teste": held_out,
        "n_treino":    len(wdf),
        "n_teste":     len(y_true_w),
        "accuracy":    acc_w,
        "f1":          f1_w,
        "kappa":       kappa_w
    })

    print(f"  water_model para teste={held_out} treinado ({len(wdf)} amostras)")

water_model_results_df = pd.DataFrame(water_model_results)

print("\n" + "=" * 70)
print("MÉTRICAS DO WATER_MODEL (água vs não-água) — POR CENA (LOSO)")
print("=" * 70)
print(water_model_results_df.to_string(index=False))

water_model_summary = water_model_results_df[["accuracy", "f1", "kappa"]].mean()
print("\nMédia geral do water_model (todas as cenas):")
print(water_model_summary.to_string())

water_model_csv = os.path.join(OUTPUT_DIR, "metricas_water_model.csv")
water_model_results_df.to_csv(water_model_csv, index=False)
print(f"\nCSV exportado: {water_model_csv}")

# ============================================================
# 9. PASSAGEM 3 — PROCESSAR COM WATER_MODELS CORRETOS
# ============================================================

print("\nPASSAGEM 3 — reprocessando cenas com water_models corretos")

scene_data = {}
for name, paths in scenes.items():
    print(f"  {name}")
    df = process_scene(paths["raster"], paths["shp"],
                        water_model=water_models[name],
                        textures=texture_cache[name])
    scene_data[name] = df
    print(f"    shape: {df.shape}")

# ============================================================
# 10. PREPARAR DADOS ESPACIAIS PARA U-NET (stack HWC + label HW)
# ============================================================

print("\nPASSAGEM 4 — preparando stacks espaciais para U-Net")

spatial_data = {}   # name -> (stack_HWC, label_HW, dist_water_px_HW)

for name, paths in scenes.items():
    print(f"  {name}")
    wm = water_models[name]

    src  = rasterio.open(paths["raster"])
    H, W = src.height, src.width

    t5x5, t3x3 = texture_cache[name]

    B2    = src.read(1).astype(np.float32)
    B3    = src.read(2).astype(np.float32)
    B4    = src.read(3).astype(np.float32)
    B8    = src.read(4).astype(np.float32)
    B11   = src.read(5, out_shape=(H, W),
                      resampling=Resampling.nearest).astype(np.float32)
    SAVI  = src.read(7).astype(np.float32)
    WAVI  = src.read(8).astype(np.float32)
    MNDWI = src.read(9).astype(np.float32)
    NDVI  = src.read(10).astype(np.float32)

    base_flat = np.stack([
        B2.ravel(), B3.ravel(), B4.ravel(), B8.ravel(),
        B11.ravel(), SAVI.ravel(), WAVI.ravel(),
        MNDWI.ravel(), NDVI.ravel(),
        t5x5.ravel(),
        t3x3.ravel()
    ], axis=1)

    base_flat  = np.nan_to_num(base_flat, nan=0.0)
    water_full = wm.predict(base_flat).reshape(H, W).astype(bool)

    stack_hwc, label_hw, dist_water_px = build_stack_from_raster(
        paths["raster"], paths["shp"], water_mask=water_full,
        textures=texture_cache[name]
    )
    spatial_data[name] = (stack_hwc, label_hw, dist_water_px)
    print(f"    stack: {stack_hwc.shape}, labels únicos: {np.unique(label_hw)}")

# ============================================================
# 10b. MAPAS DE CLASSIFICAÇÃO — CONFIGURAÇÃO E FUNÇÃO AUXILIAR
# ============================================================
#
# Gera, para cada cena de teste do loop LOSO, um painel comparativo
# lado a lado: rótulo verdadeiro (ground truth, mostrando só a área
# rotulada) vs. predição de cada modelo (RF, XGB, SVM, U-Net) na cena
# INTEIRA (todos os pixels com dado válido, não só os rotulados) —
# como no exemplo de referência enviado para "Sao Roque".

CLASS_RGB = {
    WATER_CLASS_CODE:      (0.239, 0.431, 0.639),   # água — azul
    SOIL_CLASS_CODE:       (0.788, 0.678, 0.427),   # solo — marrom claro
    MACROPHYTE_CLASS_CODE: (0.298, 0.686, 0.314),   # macrófitas — verde
}
NODATA_RGB = (0.93, 0.93, 0.93)   # sem dado / sem rótulo — cinza claro


def class_map_to_rgb(class_map, background_mask=None):
    class_map = np.asarray(class_map)
    H, W = class_map.shape
    rgb = np.empty((H, W, 3), dtype=np.float32)
    rgb[:, :] = NODATA_RGB
    for code, color in CLASS_RGB.items():
        rgb[class_map == code] = color
    if background_mask is not None:
        rgb[background_mask] = NODATA_RGB
    return rgb


def plot_classification_maps(scene_name, maps_dict, valid_data_mask, output_dir):

    titles   = list(maps_dict.keys())
    n_panels = len(titles)

    # `valid_data_mask` é True onde HÁ dado; o fundo cinza precisa ser
    # pintado onde NÃO há dado, ou seja, na negação dela.
    background_nodata = ~np.asarray(valid_data_mask)

    fig, axes = plt.subplots(1, n_panels, figsize=(4.3 * n_panels, 5.3))
    if n_panels == 1:
        axes = [axes]

    for i, (title, class_map) in enumerate(maps_dict.items()):
        if i == 0:
            # Painel de rótulo verdadeiro: só mostra pixels rotulados.
            background = (class_map == -1) | background_nodata
        else:
            # Painéis de predição: mostram toda a cena com dado válido.
            background = background_nodata

        rgb = class_map_to_rgb(class_map, background_mask=background)
        axes[i].imshow(rgb)
        axes[i].set_title(title, fontsize=12, fontweight="bold")
        axes[i].set_xticks([])
        axes[i].set_yticks([])
        for spine in axes[i].spines.values():
            spine.set_edgecolor("#CCCCCC")

    legend_handles = [
        mpatches.Patch(color=CLASS_RGB[WATER_CLASS_CODE],      label="Água"),
        mpatches.Patch(color=CLASS_RGB[SOIL_CLASS_CODE],       label="Solo"),
        mpatches.Patch(color=CLASS_RGB[MACROPHYTE_CLASS_CODE], label="Macrófitas"),
        mpatches.Patch(color=NODATA_RGB,                       label="Sem dado / sem rótulo"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4,
               fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(f"Mapas de Classificação — {scene_name}\n"
                 f"(predito vs. rótulo verdadeiro, cena completa)",
                 fontsize=14, fontweight="bold", y=1.04)
    plt.tight_layout()

    safe_name = scene_name.replace(" ", "_")
    map_png = os.path.join(output_dir, f"mapas_classificacao_{safe_name}.png")
    plt.savefig(map_png, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Mapa de classificação salvo: {map_png}")
    return map_png


# ============================================================
# 11. LOOP LOSO PRINCIPAL
# ============================================================

results            = []
importance_records = []   # (scene, model, feature, importance) por fold
classification_map_files = []   # caminhos dos PNGs de mapas de classificação
device_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for test_scene in scenes.keys():

    print("\n")
    print("=" * 70)
    print("TESTE:", test_scene)
    print("=" * 70)

    # ----------------------------------------------------------
    # TRAIN / TEST  (modelos clássicos)
    # ----------------------------------------------------------

    train_dfs = [df for name, df in scene_data.items()
                  if name != test_scene]
    train_df  = pd.concat(train_dfs, ignore_index=True)
    test_df   = scene_data[test_scene]

    # Balanceamento parcial
    counts = train_df["class"].value_counts()
    target = counts.min() * 3

    balanced_parts = []
    for cls in train_df["class"].unique():
        subset = train_df[train_df["class"] == cls]
        n      = min(len(subset), target)
        balanced_parts.append(
            resample(subset, replace=False, n_samples=n, random_state=42)
        )

    train_df = pd.concat(balanced_parts).sample(frac=1, random_state=42)

    print("\nDistribuição treino:")
    print(train_df["class"].value_counts())

    # DIST_WATER_PX não é feature de treino — segue removida de
    # X_train/X_test, mas a regra de proximidade e o sieve agora são
    # aplicados em GRADE 2D COMPLETA (não mais sobre os pixels
    # esparsos e desconectados de X_test), porque componentes conexos
    # e sieve exigem a vizinhança espacial real da imagem — ver
    # Seção 5 e Seção 5b.
    X_train = train_df.drop(columns=["class", "DIST_WATER_PX"])
    y_train = train_df["class"]
    X_test  = test_df.drop(columns=["class", "DIST_WATER_PX"])
    y_test  = test_df["class"]

    # Dados em grade 2D completa da cena de teste, para a inferência
    # espacial + regra de proximidade por componentes conexos + sieve
    # e para os mapas de classificação.
    stack_full_test  = test_df.attrs["stack_full"]                # (H, W, 13)
    dist_full_test   = test_df.attrs["dist_water_px_full"]        # (H, W)
    valid_data_full_test = test_df.attrs["valid_data_mask_full"]  # (H, W) True = dado válido
    valid_mask_test  = test_df.attrs["mask"]                      # (H, W)
    label_full_test  = test_df.attrs["label_raster"]              # (H, W)
    H_test, W_test   = stack_full_test.shape[:2]

    n_classes    = len(np.unique(y_train))
    peso_classe2 = 10

    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    CLASS_WEIGHTS = {0: 1, 1: 1, 2: peso_classe2}

    sample_weights = y_train.map({0: 1, 1: 1, 2: peso_classe2}).values

    # --------------------------------------------------------------
    # Construção do modelo SVM: RBF puro ou aproximação via Nystroem.
    # --------------------------------------------------------------
    if SVM_USE_KERNEL_APPROX:
        # Nystroem aproxima o kernel RBF projetando as features em um
        # espaço de SVM_APPROX_N_COMPONENTS dimensões; LinearSVC nesse
        # espaço se comporta, na prática, como um SVM-RBF, mas com
        # custo de treino/predição ordens de magnitude menor. gamma
        # segue a mesma lógica do 'scale' do SVC: 1 / (n_features * var(X)).
        gamma_scale = 1.0 / (X_train_scaled.shape[1] * X_train_scaled.var())
        svm_model = Pipeline([
            ("nystroem", Nystroem(kernel="rbf", gamma=gamma_scale,
                                    n_components=SVM_APPROX_N_COMPONENTS,
                                    random_state=42)),
            ("clf", LinearSVC(C=10, class_weight=CLASS_WEIGHTS,
                                max_iter=5000, dual="auto"))
        ])
    else:
        svm_model = SVC(kernel='rbf', C=10, gamma='scale',
                          class_weight=CLASS_WEIGHTS)

    models = {
        "RF": RandomForestClassifier(
            n_estimators=400, random_state=42, n_jobs=-1,
            class_weight=CLASS_WEIGHTS
        ),
        "XGB": XGBClassifier(
            n_estimators=400, max_depth=8, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            objective='multi:softmax', num_class=n_classes,
            eval_metric='mlogloss', random_state=42
        ),
        "SVM": svm_model
    }

    # Guarda o mapa 2D final (regra de água + sieve) de cada modelo
    # clássico desta cena de teste, para gerar o painel de mapas de
    # classificação ao final do fold (junto com a U-Net, mais abaixo).
    classification_maps_scene = {}

    # ----------------------------------------------------------
    # MODELOS CLÁSSICOS
    # ----------------------------------------------------------

    for model_name, model in models.items():

        print("\n")
        print("-" * 60)
        approx_tag = " (Nystroem + LinearSVC)" if (
            model_name == "SVM" and SVM_USE_KERNEL_APPROX
        ) else ""
        print(f"{model_name}{approx_tag}")
        print("-" * 60)

        if model_name == "SVM":
            if SVM_USE_KERNEL_APPROX:
                # Sem necessidade de cap: fit é aproximadamente linear
                # em n com Nystroem + LinearSVC, então usa o treino
                # balanceado inteiro, igual a RF/XGB.
                model.fit(X_train_scaled, y_train)
            else:
                # RBF puro: cap agressivo no treino, senão o fit pode
                # travar (O(n^2)-O(n^3) em nº de amostras).
                if len(X_train_scaled) > SVM_MAX_TRAIN_SAMPLES_RBF:
                    rng_svm = np.random.default_rng(42)
                    idx_svm = rng_svm.choice(
                        len(X_train_scaled), SVM_MAX_TRAIN_SAMPLES_RBF,
                        replace=False
                    )
                    model.fit(X_train_scaled[idx_svm], y_train.iloc[idx_svm])
                else:
                    model.fit(X_train_scaled, y_train)
        elif model_name == "XGB":
            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train, y_train)

        # ------------------------------------------------------
        # INFERÊNCIA EM GRADE 2D COMPLETA (todos os pixels válidos
        # da cena, não só os rotulados) — necessária para aplicar a
        # regra de proximidade por componentes conexos, o filtro
        # sieve e para gerar o mapa de classificação da cena inteira.
        # ------------------------------------------------------
        flat_full = pd.DataFrame(
            stack_full_test.reshape(-1, len(ALL_FEATURES)),
            columns=ALL_FEATURES
        )
        # nodata: substitui não-finitos por 0 só para não quebrar o
        # predict; esses pixels são descartados depois via
        # valid_mask_test/valid_data_full_test, então o valor usado
        # aqui é irrelevante para o resultado final ou para o mapa
        # exibido.
        flat_full = flat_full.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        if model_name == "SVM":
            flat_full_input = scaler.transform(flat_full)
        else:
            flat_full_input = flat_full

        pred_full = model.predict(flat_full_input).reshape(H_test, W_test)

        # Regra física por componentes conexos: uma mancha de
        # macrófita inteira é aceita se tocar a faixa de proximidade
        # à água em pelo menos um pixel (ver Seção 5).
        pred_full_corrected, n_corrected = enforce_water_proximity_connected(
            pred_full, dist_full_test
        )
        if n_corrected > 0:
            print(f"\n  [Regra água] {n_corrected} pixel(is) de macrófita "
                  f"reclassificado(s) como solo (mancha sem nenhum pixel "
                  f"a até {MAX_MACROPHYTE_DIST_PX} px da água).")

        # Filtro sieve — remoção de polígonos < 2000 m², fundidos na
        # classe vizinha de maior área (Seção 5b). Aplicado por último,
        # como limpeza final ANTES da avaliação do modelo.
        pred_full_corrected, n_sieved = sieve_classification_map(
            pred_full_corrected, valid_data_full_test
        )
        if n_sieved > 0:
            print(f"\n  [Sieve] {n_sieved} pixel(is) fundido(s) na classe "
                  f"vizinha de maior área (polígono(s) < "
                  f"{MIN_POLYGON_AREA_M2:.0f} m² / {MIN_POLYGON_SIZE_PX} px).")

        # Guarda o mapa 2D final (já com regra de água + sieve) para o
        # painel de mapas de classificação gerado ao final deste fold.
        classification_maps_scene[model_name] = pred_full_corrected

        # Recorta de volta para os pixels rotulados válidos — mesma
        # máscara usada em process_scene, então a ordem bate com
        # test_df["class"]. Como o sieve pode ter alterado pixels
        # dentro da área rotulada, é este mapa (já limpo) que entra na
        # avaliação — exatamente o que o pedido do usuário implica
        # ("antes da avaliação dos modelos").
        y_pred = pred_full_corrected[valid_mask_test]
        y_test_grid = label_full_test[valid_mask_test]
        assert np.array_equal(y_test_grid, y_test.values), \
            "Ordem dos pixels rotulados divergiu entre test_df e a grade 2D."

        accuracy = accuracy_score(y_test, y_pred)
        f1       = f1_score(y_test, y_pred, average='weighted')
        kappa    = cohen_kappa_score(y_test, y_pred)

        print(f"\nAccuracy : {accuracy:.4f}")
        print(f"F1       : {f1:.4f}")
        print(f"Kappa    : {kappa:.4f}")
        print("\nClassification Report:\n")
        print(classification_report(y_test, y_pred))

        labels_sorted = sorted(np.unique(y_test))
        cm_abs  = confusion_matrix(y_test, y_pred, labels=labels_sorted)
        cm_norm = confusion_matrix(y_test, y_pred, labels=labels_sorted,
                                    normalize="true")

        # Matriz absoluta
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(cm_abs, cmap="Blues")
        ax.set_xticks(range(len(labels_sorted)))
        ax.set_yticks(range(len(labels_sorted)))
        ax.set_xticklabels(labels_sorted)
        ax.set_yticklabels(labels_sorted)
        ax.set_xlabel("Predito")
        ax.set_ylabel("Real")
        ax.set_title(f"{model_name} — {test_scene}\nMatriz Absoluta")
        for i in range(cm_abs.shape[0]):
            for j in range(cm_abs.shape[1]):
                ax.text(j, i, f"{cm_abs[i, j]}", ha="center", va="center",
                        color="black")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.show()

        # Matriz normalizada
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels_sorted)))
        ax.set_yticks(range(len(labels_sorted)))
        ax.set_xticklabels(labels_sorted)
        ax.set_yticklabels(labels_sorted)
        ax.set_xlabel("Predito")
        ax.set_ylabel("Real")
        ax.set_title(f"{model_name} — {test_scene}\nMatriz Normalizada")
        for i in range(cm_norm.shape[0]):
            for j in range(cm_norm.shape[1]):
                ax.text(j, i, f"{cm_norm[i, j]:.2%}", ha="center", va="center",
                        color="black")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.show()

        if model_name in ["RF", "XGB"]:
            # Importância por impureza (Gini/gain) — nativa da árvore.
            # NOTA sobre limitações desta métrica (relevante para o
            # artigo): importância por impureza tende a inflar
            # features contínuas/de alta cardinalidade e é sensível a
            # correlação entre features (o "crédito" de duas features
            # correlacionadas se divide entre elas de forma instável
            # entre folds). Por isso complementamos com importância
            # por permutação abaixo, calculada sobre o conjunto de
            # teste (fora da amostra), que é mais confiável para
            # comparação entre modelos.
            importance = (
                pd.DataFrame({
                    "Variavel":    X_train.columns,
                    "Importancia": model.feature_importances_
                })
                .sort_values("Importancia", ascending=False)
            )
            print("\nImportância (impureza/gain):\n")
            print(importance.to_string(index=False))

            for _, row in importance.iterrows():
                importance_records.append({
                    "scene":      test_scene,
                    "model":      model_name,
                    "method":     "impurity",
                    "feature":    row["Variavel"],
                    "importance": row["Importancia"]
                })

            # Importância por permutação (mesma base de comparação
            # usada para SVM e U-Net), para permitir comparar as
            # quatro abordagens na mesma escala (queda de F1).
            perm = permutation_importance(
                model, X_test, y_test, n_repeats=10, random_state=42,
                scoring='f1_weighted', n_jobs=-1
            )
            importance_perm = (
                pd.DataFrame({
                    "Variavel":        X_train.columns,
                    "Importancia":     perm.importances_mean,
                    "Importancia_std": perm.importances_std
                })
                .sort_values("Importancia", ascending=False)
            )
            print("\nImportância (permutação, queda em F1 ponderado):\n")
            print(importance_perm.to_string(index=False))

            for _, row in importance_perm.iterrows():
                importance_records.append({
                    "scene":      test_scene,
                    "model":      model_name,
                    "method":     "permutation",
                    "feature":    row["Variavel"],
                    "importance": row["Importancia"]
                })

        elif model_name == "SVM":
            # LinearSVC (via Nystroem) não expõe coef_ diretamente
            # interpretável no espaço original das features — o coef_
            # existe, mas está no espaço aproximado de
            # SVM_APPROX_N_COMPONENTS dimensões, sem correspondência
            # 1:1 com ALL_FEATURES. Por isso, tanto no modo aproximado
            # quanto no RBF puro, a única forma de importância
            # comparável às outras é por permutação nas features
            # originais.
            #
            # Custo: n_repeats x len(ALL_FEATURES) chamadas de
            # `predict`. Com Nystroem+LinearSVC isso é barato (predict
            # linear), então n_jobs=-1 é seguro. Com SVC(RBF) puro,
            # cada `predict` é caro e paralelizar com n_jobs=-1 copia
            # o modelo (com seus vetores de suporte) para cada
            # processo filho, podendo estourar memória — por isso
            # n_jobs=1 nesse caso.
            print("  Calculando importância por permutação (SVM)...")

            rng_perm = np.random.default_rng(42)
            if len(X_test_scaled) > PERM_MAX_TEST_SAMPLES:
                idx_perm = rng_perm.choice(len(X_test_scaled),
                                            PERM_MAX_TEST_SAMPLES,
                                            replace=False)
                X_perm = X_test_scaled[idx_perm]
                y_perm = y_test.iloc[idx_perm]
            else:
                X_perm = X_test_scaled
                y_perm = y_test

            perm_n_repeats = 10 if SVM_USE_KERNEL_APPROX else 5
            perm_n_jobs    = -1 if SVM_USE_KERNEL_APPROX else 1

            perm = permutation_importance(
                model, X_perm, y_perm,
                n_repeats=perm_n_repeats,
                random_state=42,
                scoring='f1_weighted',
                n_jobs=perm_n_jobs
            )
            importance = (
                pd.DataFrame({
                    "Variavel":        X_train.columns,
                    "Importancia":     perm.importances_mean,
                    "Importancia_std": perm.importances_std
                })
                .sort_values("Importancia", ascending=False)
            )
            print(f"\nImportância (permutação, queda em F1 ponderado, "
                  f"amostra de {len(X_perm)} pixels de teste):\n")
            print(importance.to_string(index=False))

            for _, row in importance.iterrows():
                importance_records.append({
                    "scene":      test_scene,
                    "model":      model_name,
                    "method":     "permutation",
                    "feature":    row["Variavel"],
                    "importance": row["Importancia"]
                })

            print("  Importância por permutação (SVM) concluída.")

        results.append({
            "scene":    test_scene,
            "model":    model_name,
            "accuracy": accuracy,
            "f1":       f1,
            "kappa":    kappa
        })

    # ----------------------------------------------------------
    # U-NET ResNet34
    # ----------------------------------------------------------

    print("\n")
    print("-" * 60)
    print("U-Net ResNet34")
    print("-" * 60)

    # Dados de treino espaciais (excluindo cena de teste) — só stack e
    # label são necessários para treinar
    train_spatial = [
        (spatial_data[n][0], spatial_data[n][1])
        for n in scenes.keys()
        if n != test_scene
    ]

    # Treinar
    print("  Treinando U-Net...")
    unet_model = train_unet(
        train_scenes_data=train_spatial,
        num_classes=3,
        n_epochs=25,
        batch_size=8,
        lr=5e-4,
        device=device_gpu
    )

    # Inferência
    print("  Inferência U-Net...")
    test_stack, test_label, test_dist_px = spatial_data[test_scene]
    y_true_un, y_pred_un, n_corr_un, pred_map_un_full = predict_unet(
        unet_model, test_stack, test_label, device=device_gpu,
        dist_water_px=test_dist_px, return_full_map=True
    )
    if n_corr_un > 0:
        print(f"\n  [Regra água] {n_corr_un} pixel(is) de macrófita "
              f"reclassificado(s) como solo (mancha sem nenhum pixel "
              f"a até {MAX_MACROPHYTE_DIST_PX} px da água).")

    # Filtro sieve — mesmo pós-processamento aplicado aos modelos
    # clássicos, para manter os quatro modelos comparáveis na mesma
    # etapa de limpeza antes da avaliação (Seção 5b). `valid_data_full_test`
    # é o mesmo array já calculado nesta iteração para os modelos
    # clássicos (mesma cena de teste).
    pred_map_un_full, n_sieved_un = sieve_classification_map(
        pred_map_un_full, valid_data_full_test
    )
    if n_sieved_un > 0:
        print(f"\n  [Sieve] {n_sieved_un} pixel(is) fundido(s) na classe "
              f"vizinha de maior área (polígono(s) < "
              f"{MIN_POLYGON_AREA_M2:.0f} m² / {MIN_POLYGON_SIZE_PX} px).")

    # Recorta de volta para os pixels rotulados válidos usando o mapa
    # JÁ SIEVED — y_true_un/y_pred_un originais, retornados por
    # predict_unet, vinham do mapa pré-sieve e ficariam inconsistentes
    # com o mapa usado na avaliação e na figura.
    valid_mask_un = test_label != -1
    y_true_un = test_label[valid_mask_un]
    y_pred_un = pred_map_un_full[valid_mask_un]

    accuracy_un = accuracy_score(y_true_un, y_pred_un)
    f1_un       = f1_score(y_true_un, y_pred_un, average='weighted')
    kappa_un    = cohen_kappa_score(y_true_un, y_pred_un)

    print(f"\nAccuracy : {accuracy_un:.4f}")
    print(f"F1       : {f1_un:.4f}")
    print(f"Kappa    : {kappa_un:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_true_un, y_pred_un))

    labels_sorted_un = sorted(np.unique(y_true_un))
    cm_abs_un  = confusion_matrix(y_true_un, y_pred_un,
                                   labels=labels_sorted_un)
    cm_norm_un = confusion_matrix(y_true_un, y_pred_un,
                                   labels=labels_sorted_un, normalize="true")

    # Matriz absoluta
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm_abs_un, cmap="Purples")
    ax.set_xticks(range(len(labels_sorted_un)))
    ax.set_yticks(range(len(labels_sorted_un)))
    ax.set_xticklabels(labels_sorted_un)
    ax.set_yticklabels(labels_sorted_un)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(f"U-Net ResNet34 — {test_scene}\nMatriz Absoluta")
    for i in range(cm_abs_un.shape[0]):
        for j in range(cm_abs_un.shape[1]):
            ax.text(j, i, f"{cm_abs_un[i, j]}", ha="center", va="center",
                    color="black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()

    # Matriz normalizada
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm_norm_un, cmap="Purples", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels_sorted_un)))
    ax.set_yticks(range(len(labels_sorted_un)))
    ax.set_xticklabels(labels_sorted_un)
    ax.set_yticklabels(labels_sorted_un)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(f"U-Net ResNet34 — {test_scene}\nMatriz Normalizada")
    for i in range(cm_norm_un.shape[0]):
        for j in range(cm_norm_un.shape[1]):
            ax.text(j, i, f"{cm_norm_un[i, j]:.2%}", ha="center", va="center",
                    color="black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()

    # Importância por permutação de canal (ver docstring de
    # permutation_importance_unet). n_repeats baixo (3) por padrão
    # porque cada repetição custa uma inferência completa da cena —
    # aumentar se o orçamento de tempo/GPU permitir maior precisão
    # para a versão final dos resultados do artigo.
    #
    # NOTA: esta importância é calculada sobre o mapa pré-sieve
    # (dentro de predict_unet), igual antes — o sieve é um
    # pós-processamento espacial, não uma transformação de feature, e
    # não faz sentido reaplicá-lo a cada uma das permutações de canal
    # (custaria muito mais e não mudaria a interpretação: a
    # importância mede dependência do MODELO em cada canal, não do
    # pipeline de limpeza posterior).
    print("\n  Calculando importância por permutação (U-Net)...")
    importance_un, _ = permutation_importance_unet(
        unet_model, test_stack, test_label, test_dist_px,
        feature_names=ALL_FEATURES, device=device_gpu,
        n_repeats=3, random_state=42
    )
    print("\nImportância (permutação, queda em F1 ponderado):\n")
    print(importance_un.to_string(index=False))

    for _, row in importance_un.iterrows():
        importance_records.append({
            "scene":      test_scene,
            "model":      "U-Net ResNet34",
            "method":     "permutation",
            "feature":    row["Variavel"],
            "importance": row["Importancia"]
        })

    results.append({
        "scene":    test_scene,
        "model":    "U-Net ResNet34",
        "accuracy": accuracy_un,
        "f1":       f1_un,
        "kappa":    kappa_un
    })

    # ----------------------------------------------------------
    # MAPAS DE CLASSIFICAÇÃO DA CENA (ground truth + 4 modelos)
    # ----------------------------------------------------------
    print("\n  Gerando mapas de classificação da cena...")
    maps_for_scene = {
        "Rótulo verdadeiro\n(ground truth)": label_full_test,
        "RF":              classification_maps_scene["RF"],
        "XGB":             classification_maps_scene["XGB"],
        "SVM":             classification_maps_scene["SVM"],
        "U-Net ResNet34":  pred_map_un_full
    }
    map_png_path = plot_classification_maps(
        test_scene, maps_for_scene, valid_data_full_test, OUTPUT_DIR
    )
    classification_map_files.append(map_png_path)

    # Liberar memória GPU
    del unet_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ============================================================
# 12. RESULTADOS CONSOLIDADOS
# ============================================================

results_df = pd.DataFrame(results)

print("\n")
print("=" * 70)
print("RESULTADOS POR CENA E MODELO")
print("=" * 70)
print(results_df.to_string(index=False))

# ============================================================
# 13. MÉDIAS POR MODELO
# ============================================================

summary = (
    results_df
    .groupby("model")[["accuracy", "f1", "kappa"]]
    .mean()
    .reset_index()
)

print("\n")
print("=" * 70)
print("MÉDIAS POR MODELO")
print("=" * 70)
print(summary.to_string(index=False))

# ============================================================
# 14. EXPORTAR CSV
# ============================================================

results_csv = os.path.join(OUTPUT_DIR, "comparacao_4modelos.csv")
summary_csv = os.path.join(OUTPUT_DIR, "medias_4modelos.csv")

results_df.to_csv(results_csv, index=False)
summary.to_csv(summary_csv, index=False)

print(f"\nCSV exportado: {results_csv}")
print(f"CSV exportado: {summary_csv}")

MODEL_ORDER  = ["RF", "XGB", "SVM", "U-Net ResNet34"]
MODEL_COLORS = {
    "RF":             "#4C72B0",
    "XGB":            "#DD8452",
    "SVM":            "#55A868",
    "U-Net ResNet34": "#C44E52"
}

# ============================================================
# 14b. IMPORTÂNCIA DE VARIÁVEIS — CONSOLIDAÇÃO
# ============================================================
#
# `importance_records` acumula, por fold LOSO (cena de teste) e por
# modelo, a importância de cada feature:
#   - RF/XGB : impureza (nativa) E permutação (mesma escala do resto)
#   - SVM    : permutação (não há alternativa para kernel RBF nem para
#              LinearSVC no espaço aproximado do Nystroem)
#   - U-Net  : permutação por canal (não há alternativa para CNN)
#
# Reportar SÓ a permutação entre os 4 modelos é o que faz a
# comparação ser honesta — impureza e permutação não estão na mesma
# escala/semântica, então o gráfico comparativo abaixo usa apenas
# "permutation". A tabela de impureza fica disponível no CSV bruto
# para quem quiser reportá-la separadamente para RF/XGB no artigo.

importance_df = pd.DataFrame(importance_records)

importance_raw_csv = os.path.join(OUTPUT_DIR, "importancia_variaveis_por_fold.csv")
importance_df.to_csv(importance_raw_csv, index=False)
print(f"\nCSV exportado: {importance_raw_csv}")

# Média (± desvio-padrão) através dos folds LOSO — é essa média, não
# um único fold, que deve ser reportada no artigo, dado que a
# importância pode variar bastante de cena para cena.
importance_summary = (
    importance_df
    .groupby(["model", "method", "feature"])["importance"]
    .agg(["mean", "std"])
    .reset_index()
    .rename(columns={"mean": "importance_mean", "std": "importance_std"})
    .sort_values(["model", "method", "importance_mean"], ascending=[True, True, False])
)

importance_summary_csv = os.path.join(OUTPUT_DIR, "importancia_variaveis_media.csv")
importance_summary.to_csv(importance_summary_csv, index=False)
print(f"CSV exportado: {importance_summary_csv}")

print("\n")
print("=" * 70)
print("IMPORTÂNCIA DE VARIÁVEIS — MÉDIA ENTRE FOLDS LOSO (permutação)")
print("=" * 70)
perm_only = importance_summary[importance_summary["method"] == "permutation"]
for model_name in perm_only["model"].unique():
    sub = perm_only[perm_only["model"] == model_name].head(len(ALL_FEATURES))
    print(f"\n{model_name}:")
    print(sub[["feature", "importance_mean", "importance_std"]]
          .to_string(index=False))

# ---- Gráfico comparativo: importância média por variável e modelo --
# Usa só "permutation" para manter os 4 modelos na mesma escala
# (queda de F1 ponderado ao embaralhar a variável).
pivot_imp = perm_only.pivot(index="feature", columns="model",
                             values="importance_mean")
model_cols_present = [m for m in MODEL_ORDER if m in pivot_imp.columns]
pivot_imp = pivot_imp[model_cols_present]
# Ordena as linhas pela importância média entre modelos, maior no topo
pivot_imp = pivot_imp.loc[pivot_imp.mean(axis=1).sort_values(ascending=True).index]

fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(pivot_imp))))
y_pos = np.arange(len(pivot_imp))
bar_h = 0.8 / len(model_cols_present)

for k, model_name in enumerate(model_cols_present):
    ax.barh(y_pos + k * bar_h, pivot_imp[model_name],
            height=bar_h, label=model_name,
            color=MODEL_COLORS.get(model_name, None))

ax.set_yticks(y_pos + bar_h * (len(model_cols_present) - 1) / 2)
ax.set_yticklabels(pivot_imp.index)
ax.set_xlabel("Importância por permutação (queda média de F1 ponderado)")
ax.set_title("Importância de Variáveis por Modelo\n"
              "(média ± entre folds LOSO, importância por permutação)",
              fontsize=12, fontweight="bold")
ax.axvline(0, color="black", linewidth=0.8)
ax.legend(fontsize=9)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()

importance_png = os.path.join(OUTPUT_DIR, "importancia_variaveis_modelos.png")
plt.savefig(importance_png, dpi=150, bbox_inches="tight")
plt.show()
print(f"\nGráfico salvo: {importance_png}")

# ============================================================
# 15. GRÁFICOS COMPARATIVOS — MÉTRICAS MÉDIAS (barras)
# ============================================================

MODEL_ORDER  = ["RF", "XGB", "SVM", "U-Net ResNet34"]
MODEL_COLORS = {
    "RF":             "#4C72B0",
    "XGB":            "#DD8452",
    "SVM":            "#55A868",
    "U-Net ResNet34": "#C44E52"
}

# Reordenar summary
summary["model"] = pd.Categorical(summary["model"],
                                   categories=MODEL_ORDER, ordered=True)
summary = summary.sort_values("model").reset_index(drop=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=False)

metrics     = ["accuracy", "f1", "kappa"]
metric_lbls = ["Acurácia", "F1 Ponderado", "Kappa de Cohen"]

for ax, metric, lbl in zip(axes, metrics, metric_lbls):
    colors = [MODEL_COLORS[m] for m in summary["model"]]
    bars   = ax.bar(summary["model"], summary[metric],
                     color=colors, edgecolor="white", linewidth=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_title(lbl, fontsize=13, fontweight="bold")
    ax.set_ylabel("Valor", fontsize=11)
    ax.set_xlabel("Modelo", fontsize=11)
    ax.tick_params(axis='x', rotation=20)
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, summary[metric]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.01,
                 f"{val:.3f}",
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

fig.suptitle("Comparação de Métricas — RF, XGB, SVM, U-Net ResNet34\n"
              "(média LOSO sobre todas as cenas)",
              fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()

bar_png = os.path.join(OUTPUT_DIR, "grafico_metricas_medias.png")
plt.savefig(bar_png, dpi=150, bbox_inches="tight")
plt.show()
print(f"Gráfico salvo: {bar_png}")

# ============================================================
# 16. GRÁFICO POR CENA E MODELO (heatmap de acurácia)
# ============================================================

# Pivot: linhas = cenas, colunas = modelos
for metric, lbl in zip(metrics, metric_lbls):
    pivot = results_df.pivot(index="scene", columns="model",
                              values=metric)[MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(10, 5))
    im      = ax.imshow(pivot.values, cmap="YlGn", vmin=0, vmax=1,
                         aspect="auto")

    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels(MODEL_ORDER, fontsize=11, rotation=15)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=11)
    ax.set_title(f"Heatmap — {lbl} por Cena e Modelo",
                  fontsize=13, fontweight="bold")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val   = pivot.values[i, j]
            color = "black" if val < 0.65 else "white"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=10, color=color, fontweight="bold")

    plt.colorbar(im, ax=ax, label=lbl)
    plt.tight_layout()

    hm_png = os.path.join(OUTPUT_DIR,
                           f"heatmap_{metric}_cena_modelo.png")
    plt.savefig(hm_png, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Heatmap salvo: {hm_png}")

# ============================================================
# 17. GRÁFICO DE LINHAS — EVOLUÇÃO POR CENA
# ============================================================

for metric, lbl in zip(metrics, metric_lbls):
    fig, ax = plt.subplots(figsize=(10, 5))

    for model in MODEL_ORDER:
        subset = results_df[results_df["model"] == model]
        ax.plot(subset["scene"], subset[metric],
                 marker="o", linewidth=2,
                 color=MODEL_COLORS[model],
                 label=model)

    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"{lbl} por Cena — Comparação dos 4 Modelos",
                  fontsize=13, fontweight="bold")
    ax.set_ylabel(lbl, fontsize=11)
    ax.set_xlabel("Cena (fold LOSO)", fontsize=11)
    ax.tick_params(axis='x', rotation=15)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    line_png = os.path.join(OUTPUT_DIR,
                             f"linhas_{metric}_por_cena.png")
    plt.savefig(line_png, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Gráfico de linhas salvo: {line_png}")


# ============================================================
# 20. RESUMO FINAL
# ============================================================

print("\n")
print("=" * 70)
print("ARQUIVOS SALVOS NO DRIVE:")
print("=" * 70)

saved_files = [
    water_model_csv,
    results_csv,
    summary_csv,
    importance_raw_csv,
    importance_summary_csv,
    importance_png,
    bar_png
]

saved_files.extend(classification_map_files)

for metric in metrics:
    saved_files.append(
        os.path.join(OUTPUT_DIR, f"heatmap_{metric}_cena_modelo.png"))
    saved_files.append(
        os.path.join(OUTPUT_DIR, f"linhas_{metric}_por_cena.png"))

for f in saved_files:
    print(f"  ✓ {f}")

print("\nFIM DO PIPELINE")
