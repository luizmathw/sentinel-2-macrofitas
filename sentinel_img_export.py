#===================================
#Levantamento de dados
#===================================

import ee #Biblioteca do Google Earth Engine
ee.Authenticate() #Dando permissões ao Google
ee.Initialize(project='ee-USERNAME') #Iniciando o processamento no projeto que criei no Google Cloud

# =========================
#      ÁREA DE ESTUDO
# =========================

lon, lat = -47.267118292800475, -22.711976941793182 #Definindo latitude e longitude, pegar sempre a 2km de distância do barramento
roi = ee.Geometry.Point([lon, lat]).buffer(2000).bounds() #Colocando o ponto referente a latitude e longitude no mapa e selecionando toda a região a 2 km de distância

# =========================
#         PROJEÇÃO
# =========================

ref = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') #Buscando imagens harmonizadas a nivel de superficie do sentinel 2
       .filterBounds(roi) #Filtra cenas que passam pela área de buffer
       .first()) #Seleciona a imagem da primeira cena, apenas

projection = ref.select('B2').projection() #Captura a projeção (o datum) da camada B2. Tem que ser feito a nível de banda porque diferente bandas podem estar em projeções diferentes

# =========================
#     PRÉ-PROCESSAMENTO
# =========================

def preprocess(img):

  scaled = img.select(['B.*']).divide(10000) #os valores de reflectância estão originalmente aproximadamente entre 0 e 10000, scaled normaliza os valores para serem melhores de trabalhar em ML

  scl = img.select('SCL')

  # máscara mais leve para evitar remover tudo
  mask = scl.neq(3) # sombra de nuvem
  mask = mask.And(scl.neq(1)) # pixel estourado
  mask = mask.And(scl.neq(8)) # nuvem media
  mask = mask.And(scl.neq(9)) # nuvem alta
  mask = mask.And(scl.neq(10)) # cirros
  mask = mask.And(img.select('B2').gt(0)) # remove pixels inválidos

  img_masked = scaled.updateMask(mask) #retira coisas que foram barradas na máscara

  return img_masked.copyProperties(img, img.propertyNames()) #mantém propriedades

# =========================
#          ÍNDICES
# =========================

def add_indices(img): #índices importantes para o treinamento

    fai = img.expression(
        'NIR - (RED + (SWIR - RED) * (835.1 - 664.5)/(1613.7 - 664.5))',
        {
            'NIR': img.select('B8'),
            'RED': img.select('B4'),
            'SWIR': img.select('B11')
        }
    ).rename('FAI')
    ndvi = img.normalizedDifference(['B8','B4']).rename('NDVI')
    savi = img.expression(
        '(1 + L) * (NIR - RED) / (NIR + RED + L)',
     {
         'NIR': img.select('B8'),
         'RED': img.select('B4'),
         'L': 0.5
         }
    ).rename('SAVI')
    mndwi = img.normalizedDifference(['B3','B11']).rename('MNDWI')
    wavi = img.expression(
        '(1 + L) * (NIR - BLUE) / (NIR + BLUE + L)',
      {
        'NIR': img.select('B8'),
        'BLUE': img.select('B2'),
        'L': 0.5
        }
    ).rename('WAVI')

    return img.addBands([ndvi, savi, mndwi, wavi, fai]).toFloat()


# =========================
#       COLEÇÃO BASE
# =========================

base = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(roi)
        .filterDate('2026-03-23', '2026-03-25')
        .map(preprocess)
        .map(add_indices))

print("Numero base de imagens:", base.size().getInfo()) #Verificar se há imagens

# ==========================================
# MANTER APENAS 1 IMAGEM POR DIA
# ==========================================

# lista de datas únicas
dates = ee.List(
    base.aggregate_array('system:time_start')
        .map(lambda d: ee.Date(d).format('YYYY-MM-dd'))
).distinct()

# função para pegar a melhor imagem do dia, com menos nuvens
def get_first_image(date_str):

    date = ee.Date(date_str)

    img = (
        base
        .filterDate(date, date.advance(1, 'day'))
        .sort('CLOUDY_PIXEL_PERCENTAGE')
        .first()
    )

    return ee.Image(img).set(
        'system:time_start',
        date.millis()
    )

# nova coleção com apenas 1 imagem/dia
daily_first = ee.ImageCollection(
    dates.map(get_first_image)
)

print('Imagens distintas:', daily_first.size().getInfo())


# =========================
#     SELEÇÃO DE BANDAS
# =========================

bands = ['B2', 'B3', 'B4', 'B8', 'B11', 'FAI', 'SAVI','WAVI','MNDWI', 'NDVI']

imagens = daily_first.select(bands)

# =========================
#        EXPORTAÇÃO
# =========================

def export_image(img):

    date = ee.Date(img.get('system:time_start')).format('YYYY-MM-dd')

    task = ee.batch.Export.image.toDrive(
        image=img.clip(roi), #aplica o recorte aqui
        description=ee.String('S2_').cat(date).getInfo(),
        folder='After_BarraBonita',
        fileNamePrefix=ee.String('S2_').cat(date).getInfo(),
        region=roi,
        scale=10,
        crs=projection,
        maxPixels=1e13
    )

    task.start()

# transformar coleção em lista para iterar
n = imagens.size().getInfo()
img_list = imagens.toList(n)

for i in range(n):
    img = ee.Image(img_list.get(i))
    export_image(img)
