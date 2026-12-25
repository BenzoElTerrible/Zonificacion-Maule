# Datos de entrada

## Límite regional (SUBDERE, DPA 2023)

La Actividad 1.1 usa el límite de la Región del Maule de la División Político Administrativa (DPA) 2023, publicada por la Subsecretaría de Desarrollo Regional y Administrativo (SUBDERE) en su Infraestructura de Datos Espaciales:
https://www.subdere.gov.cl/node/82960

Descargar la capa de **regiones** en formato shapefile y dejar sus archivos en:

```
datos/entrada/subdere_dpa_2023/REGIONES/REGIONES_v1.shp   (y .shx, .dbf, .prj, .cpg)
```

No se incluye en el repositorio porque es un archivo nacional grande y se descarga de la fuente oficial.
Si solo se quieren reproducir las actividades desde la 1.2 en adelante, no hace falta: `datos/1_1/maule.gpkg` y `datos/1_1/grilla.gpkg` ya están en el repositorio.

## Clima diario ERA5-Land

Lo descarga el cuaderno `1_2_extraccion_era5.ipynb` desde Google Earth Engine (colección `ECMWF/ERA5_LAND/DAILY_AGGR`). Ver el README principal.
