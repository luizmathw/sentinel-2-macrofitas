from google.colab import drive

drive.mount('/content/drive')

import rasterio

from rasterio.features import rasterize
from rasterio.features import shapes

import geopandas as gpd

import numpy as np

from scipy.spatial.distance import cdist

from scipy.ndimage import generic_filter
from scipy.ndimage import binary_opening
from scipy.ndimage import binary_closing

from shapely.geometry import shape

# ============================================================
# CAMINHOS DOS ARQUIVOS
# ============================================================

# TIFF multibanda
imagem_path = "/content/drive/MyDrive/Sao_Roque/S2_2023-09.tif"

# SHP de entrada
shp_path = "/content/drive/MyDrive/Sao_Roque/macrof_preref.shp"

# TIFF refinado
saida_tif = "/content/drive/MyDrive/Sao_Roque/macrof_posref.tif"

# SHP refinado
saida_shp = "/content/drive/MyDrive/Sao_Roque/macrof_posref.shp"

# ============================================================
# LEITURA DO TIFF
# ============================================================

with rasterio.open(imagem_path) as src:

    # Lê bandas
    img = src.read()

    # Perfil do raster
    profile = src.profile

    # Transformação espacial
    transform = src.transform

    # CRS
    crs = src.crs

    # Dimensões
    height = src.height
    width = src.width

# ============================================================
# LEITURA DO SHAPEFILE
# ============================================================

gdf = gpd.read_file(shp_path)

# ============================================================
# GARANTE MESMO CRS
# ============================================================

if gdf.crs != crs:
    gdf = gdf.to_crs(crs)

# ============================================================
# RASTERIZAÇÃO DOS POLÍGONOS
# ============================================================
shapes_input = [

    (geom, value)

    for geom, value in zip(
        gdf.geometry,
        gdf["class"]
    )
]
mask = rasterize(

    shapes=shapes_input,

    out_shape=(height, width),

    transform=transform,

    fill=-1,

    dtype="int16"
)
# ============================================================
# ORGANIZAÇÃO DOS DADOS
# ============================================================

bands, h, w = img.shape

# ============================================================
# CONVERSÃO PARA FORMATO TABULAR
# ============================================================

# (bandas, altura, largura) -> (pixels, bandas)
X = img.reshape(bands, -1).T

# Máscara para vetor
y = mask.flatten()

# ============================================================
# PIXELS ROTULADOS
# ============================================================

valid_labels = y != -1

X_valid = X[valid_labels]

y_valid = y[valid_labels]

# ============================================================
# REMOVE NaN E INF
# ============================================================

finite_mask = np.isfinite(X_valid).all(axis=1)

X_valid = X_valid[finite_mask]

y_valid = y_valid[finite_mask]

# ============================================================
# RECONSTRÓI MÁSCARA FINAL DE PIXELS VÁLIDOS
# ============================================================

valid = np.zeros(len(y), dtype=bool)

label_indices = np.where(valid_labels)[0]

final_indices = label_indices[finite_mask]

valid[final_indices] = True

# ============================================================
# NORMALIZAÇÃO
# ============================================================

mean = X_valid.mean(axis=0)

std = X_valid.std(axis=0)

# Evita divisão por zero
std[std == 0] = 1e-6

X_norm = (X_valid - mean) / std

# ============================================================
# PERFIS ESPECTRAIS MÉDIOS
# ============================================================

class_means = {}

for cls in np.unique(y_valid):

    pixels_class = X_norm[y_valid == cls]

    class_means[cls] = pixels_class.mean(axis=0)

# ============================================================
# REFINAMENTO ESPECTRAL
# ============================================================

new_y = y_valid.copy()

# ============================================================
# LOOP PRINCIPAL
# ============================================================

for i in range(len(X_norm)):

    # Pixel atual
    pixel = X_norm[i].reshape(1, -1)

    # Classe original
    original_class = y_valid[i]

    # ========================================================
    # DISTÂNCIA PARA CADA CLASSE
    # ========================================================

    distance_dict = {}

    for cls in class_means:

        d = cdist(

            pixel,

            [class_means[cls]]

        )[0][0]

        distance_dict[cls] = d

    # ========================================================
    # CLASSE MAIS PRÓXIMA
    # ========================================================

    predicted_class = min(

        distance_dict,

        key=distance_dict.get
    )

    # ========================================================
    # REGRA DE CORREÇÃO
    # ========================================================

    if predicted_class != original_class:

        dist_original = distance_dict[original_class]

        dist_pred = distance_dict[predicted_class]

        # ====================================================
        # CRITÉRIO CONSERVADOR
        # ====================================================

        if dist_pred < 0.7 * dist_original:

            new_y[i] = predicted_class

# ============================================================
# RECONSTRUÇÃO DA MÁSCARA
# ============================================================

refined_flat = np.full(

    y.shape,

    -1,

    dtype="int16"
)

refined_flat[valid] = new_y

refined_mask = refined_flat.reshape(h, w)

# ============================================================
# FUNÇÃO DE MAIORIA
# ============================================================

def majority(window):

    # Remove pixels não rotulados
    window = window[window != -1]

    # Janela vazia
    if len(window) == 0:
        return -1

    # Moda local
    values, counts = np.unique(

        window,

        return_counts=True
    )

    return values[np.argmax(counts)]

# ============================================================
# FILTRO ESPACIAL 3x3
# ============================================================

filtered = generic_filter(

    refined_mask,

    majority,

    size=3
)

# ============================================================
# APLICA SOMENTE NOS PIXELS ROTULADOS
# ============================================================

refined_mask[refined_mask != -1] = (

    filtered[refined_mask != -1]
)

# ============================================================
# OPERAÇÕES MORFOLÓGICAS
# ============================================================

final_mask = refined_mask.copy()

# ============================================================
# REFINAMENTO MORFOLÓGICO
# ============================================================

for cls in np.unique(y_valid):

    # Máscara binária
    binary = refined_mask == cls

    # ========================================================
    # ABERTURA
    # ========================================================

    binary = binary_opening(binary)

    # ========================================================
    # FECHAMENTO
    # ========================================================

    binary = binary_closing(binary)

    # ========================================================
    # ATUALIZA CLASSE
    # ========================================================

    final_mask[binary] = cls

# ============================================================
# GARANTE QUE PIXELS NÃO ROTULADOS
# CONTINUEM COMO -1
# ============================================================

final_mask[mask == -1] = -1

# ============================================================
# ATUALIZA PERFIL
# ============================================================

profile.update(

    count=1,

    dtype="int16"
)

# ============================================================
# SALVA TIFF
# ============================================================

with rasterio.open(

    saida_tif,

    "w",

    **profile

) as dst:

    dst.write(

        final_mask.astype("int16"),

        1
    )

# ============================================================
# EXTRAI GEOMETRIAS
# ============================================================

results = shapes(

    final_mask.astype("int16"),

    mask=final_mask != -1,

    transform=transform
)

# ============================================================
# CRIA FEATURES
# ============================================================

features = []

for geom, value in results:

    features.append({

        "geometry": shape(geom),

        "class": int(value)
    })

# ============================================================
# CRIA GEODATAFRAME
# ============================================================

gdf_out = gpd.GeoDataFrame(

    features,

    crs=crs
)

# ============================================================
# REMOVE GEOMETRIAS VAZIAS
# ============================================================

gdf_out = gdf_out[

    ~gdf_out.geometry.is_empty
]

# ============================================================
# REMOVE POLÍGONOS MUITO PEQUENOS
# ============================================================

gdf_out = gdf_out[

    gdf_out.geometry.area > 10
]

# ============================================================
# SALVA SHAPEFILE
# ============================================================

gdf_out.to_file(saida_shp)

# ============================================================
# ESTATÍSTICAS
# ============================================================

changed = np.sum(new_y != y_valid)

total = len(y_valid)

percent = 100 * changed / total

# ============================================================
# RESULTADO FINAL
# ============================================================

print("======================================")
print("REFINAMENTO CONCLUÍDO")
print("======================================")
print(f"Pixels corrigidos: {changed}")
print(f"Percentual corrigido: {percent:.2f}%")
print("======================================")
print("TIFF salvo em:")
print(saida_tif)
print("======================================")
print("SHP salvo em:")
print(saida_shp)
print("======================================")
