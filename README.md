# Caracterización climática de la Región del Maule con HAC-Ward y ERA5-Land

Código, datos y resultados de la memoria de título *Caracterización climática de la Región del Maule mediante agrupamiento jerárquico (HAC) con datos de ERA5-Land* (Ingeniería Civil en Bioinformática, Universidad de Talca, diciembre de 2026).

- **Autor:** Benjamín Vera Garrido
- **Profesor tutor:** José Antonio Reyes
- **Profesor informante:** Mauricio Arenas

El trabajo delimita y caracteriza zonas climáticas del Maule a partir de datos diarios de ERA5-Land (1991-2025) en 340 celdas de 0,1°.
Para cada celda se calculan descriptores climáticos, y las celdas se agrupan con agrupamiento jerárquico aglomerativo con el criterio de Ward (HAC-Ward).
El árbol se corta de K = 2 a K = 10. Cada corte se evalúa con la silueta, el índice de Davies-Bouldin y la razón BSS/TSS, y su estabilidad en el tiempo se mide con ventanas de 5 y 10 años y el índice de Rand ajustado (ARI).
El producto final es un GeoPackage con los nueve cortes, la ficha climática de cada zona y la calidad y estabilidad de cada corte.

---

## Contenido del repositorio

```
├── notebooks/                 11 cuadernos de Jupyter, uno por actividad (ejecutar en orden)
├── datos/
│   ├── entrada/               límite regional de SUBDERE (se descarga, ver datos/entrada/README.md)
│   ├── 1_1 … 1_5/             grilla, celdas con datos, descriptores y matriz estandarizada (OE1)
│   ├── 2_1 … 2_3/             grupos del HAC, componentes del PCA y grupos por ventana (OE2)
│   └── 3_1 … 3_3/             divisiones, estabilidad, fichas y GeoPackage final (OE3)
├── informes/OE1, OE2, OE3/    figuras que generan los cuadernos (las de la memoria)
├── reproducir.py              ejecuta los cuadernos en orden
├── verificar_resultados.py    compara los resultados con los valores de la memoria
├── pyproject.toml, uv.lock    dependencias y sus versiones exactas
├── VERSIONES.md               resumen de las versiones de Python y de las librerías
└── CITATION.cff               cómo citar este trabajo
```

Los datos diarios descargados (`datos/1_2/datos_crudos.parquet` y `datos/1_3/datos_procesados.parquet`) no están en el repositorio por su tamaño.
Se pueden volver a descargar con los cuadernos 1.1 y 1.2, o bajar desde la publicación **v1.0-memoria** del repositorio (sección *Releases* de GitHub), que tiene los archivos exactos usados en la memoria.

---

## Requisitos

- **Python 3.12** (la memoria usó 3.12.3) y **[uv](https://docs.astral.sh/uv/)**, que instala el entorno con las versiones fijadas en `uv.lock`.
- **Git**, para clonar el repositorio.
- Solo para descargar los datos (cuadernos 1.1 y 1.2): una cuenta de Google con acceso a **Google Earth Engine** y un proyecto de Google Cloud registrado para Earth Engine (el uso no comercial es gratuito).

Instalar uv (Linux o macOS):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

En Windows: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

## Instalación

```bash
git clone <URL de este repositorio>
cd <carpeta del repositorio>
uv sync                      # crea .venv con las versiones exactas de uv.lock
uv run jupyter lab           # opcional: abrir los cuadernos para recorrerlos
```

---

## Datos de entrada

| Dato | Fuente | Dónde va | Quién lo usa |
|---|---|---|---|
| Límite regional (DPA 2023) | SUBDERE, ver `datos/entrada/README.md` | `datos/entrada/subdere_dpa_2023/REGIONES/` | Actividad 1.1 |
| Clima diario ERA5-Land, 1991-2025 | Google Earth Engine, colección `ECMWF/ERA5_LAND/DAILY_AGGR` | se descarga a `datos/1_2/` | Actividad 1.2 |

Para descargar desde Google Earth Engine:

1. Autenticarse una vez: `uv run earthengine authenticate`.
2. En la primera celda de código de `1_1_grilla.ipynb` y de `1_2_extraccion_era5.ipynb`, cambiar `PROYECTO_GEE` por el ID de tu propio proyecto de Google Cloud.

La descarga de los 35 años puede tardar varias horas.
ERA5-Land puede ser reprocesado por el ECMWF, así que una descarga nueva podría diferir levemente; los archivos de la publicación v1.0-memoria son los usados en la memoria.

---

## Orden de ejecución

Cada cuaderno lee los archivos de las actividades anteriores y guarda los suyos en `datos/<actividad>/` y sus figuras en `informes/`.

| Cuaderno | Qué hace | Entradas principales | Salidas |
|---|---|---|---|
| `1_1_grilla` | Grilla de celdas ERA5-Land del Maule | límite SUBDERE, GEE | `grilla.gpkg`, `maule.gpkg` |
| `1_2_extraccion_era5` | Descarga el clima diario 1991-2025 | grilla, GEE | `datos_crudos.parquet`, `celdas_con_datos.csv` |
| `1_3_procesamiento` | Unidades, rapidez del viento, HR y VPD | datos crudos | `datos_procesados.parquet` |
| `1_4_descriptores` | 15 descriptores 1991-2020 y selección por correlación | datos procesados | `descriptores.csv`, `seleccion_descriptores.csv` |
| `1_5_estandarizacion` | Puntaje z de los 9 descriptores conservados | descriptores | `matriz_estandarizada.csv`, `referencia_estandarizacion.csv` |
| `2_1_hac` | HAC-Ward, cortes K = 2 a 10 y evaluación interna | matriz | `zonas_hac.csv`, `metricas_k.csv` |
| `2_2_pca` | PCA, pesos y grupos en el plano CP1-CP2 | matriz, zonas | `componentes.csv` |
| `2_3_ventanas` | HAC en 10 ventanas de 5 y 10 años | datos procesados, referencia, zonas | `zonas_por_ventana.csv`, `cambios_por_celda.csv` |
| `3_1_cortes` | Qué clima separa cada corte del árbol | zonas, matriz, descriptores | `divisiones.csv` |
| `3_2_estabilidad` | ARI de cada ventana con 1991-2020 | zonas, zonas por ventana | `estabilidad.csv` |
| `3_3_producto_final` | Fichas de las zonas y GeoPackage final | todo lo anterior | `fichas_zonas.csv`, `zonas_climaticas_maule.gpkg` |

## Reproducir los resultados

Desde la carpeta raíz del repositorio:

```bash
uv run python reproducir.py --desde 1_5 --saltar 2_3   # solo con los archivos incluidos en el repositorio
uv run python reproducir.py --desde 1_3     # con los datos de la publicación v1.0-memoria en datos/1_2 y datos/1_3
uv run python reproducir.py                 # todo desde cero, descargando desde Google Earth Engine
uv run python verificar_resultados.py       # compara con los valores de la memoria
```

Con `--desde 1_5 --saltar 2_3` se reproducen 1.5, 2.1, 2.2, 3.1, 3.2 y 3.3 con los archivos del repositorio. La 2.3, y también la 1.4, necesitan `datos_procesados.parquet`.
El HAC, el PCA y el ARI no usan números aleatorios, así que con los mismos datos se obtienen los mismos resultados.

### Valores que comprueba `verificar_resultados.py`

| Resultado | Valor en la memoria |
|---|---|
| Celdas de la grilla / con datos | 353 / 340 |
| Descriptores propuestos / conservados | 15 / 9 |
| Variación explicada por CP1 y CP2 | 57,87 % y 25,89 % (83,76 % juntas) |
| Silueta K = 2, 3, 4, 5 | 0,48, 0,51, 0,46, 0,36 |
| Davies-Bouldin K = 3, 4 | 0,71, 0,78 |
| ARI promedio K = 2, 3, 4, 10 | 0,86, 0,84, 0,79, 0,55 |
| Celdas sensibles K = 2, 3, 4, 10 | 1,2 %, 2,4 %, 5,9 %, 29,7 % |
| Zonas en las fichas (K = 2 a 10) | 54 |

---

## Productos

- **`datos/3_3/zonas_climaticas_maule.gpkg`**, GeoPackage con tres capas:
  - `zonas`: un polígono por zona de cada corte, con su ficha. La columna `K` indica el corte; en QGIS se elige un corte filtrando por `K`.
  - `celdas`: las 340 celdas con su grupo para K = 2 a 10 y en cuántas ventanas cambia.
  - `cortes`: silueta, Davies-Bouldin, BSS/TSS, ARI y porcentaje de celdas sensibles de cada K.
- **`datos/3_3/fichas_zonas.csv`**: una fila por zona (54), con su superficie, el porcentaje de celdas sensibles y el promedio de los 15 descriptores en unidades físicas.
- **`informes/`**: todas las figuras de la memoria.

## Librerías

Python 3.12 con pandas, pyarrow, NumPy, geopandas, shapely, pyogrio, scikit-learn, SciPy, matplotlib, libpysal y earthengine-api.
Las versiones exactas de estas librerías y de sus dependencias están fijadas en `uv.lock` (se instalan con `uv sync`), y `VERSIONES.md` resume las principales.

## Cómo citar

Vera Garrido, B. (2026). *Caracterización climática de la Región del Maule mediante agrupamiento jerárquico (HAC) con datos de ERA5-Land* [Memoria de título, Universidad de Talca].

Datos: Muñoz-Sabater, J., y col. (2021). ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data*, 13, 4349–4383. https://doi.org/10.5194/essd-13-4349-2021
