# Registro de ejecuciones

## OE1 - Actividad 1.1

### Grilla canónica ERA5-Land con SUBDERE 2023

Commit:

`15d0718`

Mensaje:

`feat: finalize ERA5 grid with SUBDERE 2023 boundary`

Resultados:

- celdas de soporte: 353;
- celdas interiores: 250;
- celdas de frontera: 103;
- celdas de análisis: 302;
- celdas excluidas: 51;
- pixel_id únicos: sí;
- geometrías válidas: sí;
- componentes Rook de análisis: 1;
- islas Rook: 0.

Archivos principales:

`data/processed/grid_era5.parquet`

`data/processed/grid_era5.gpkg`

`data/processed/maule_subdere2023.gpkg`

`data/processed/grid_metadata.json`

`outputs/figures/grid_era5.png`

`outputs/maps/grid_era5_interactivo.html`

Estado:

**VALIDADA**

---

# OE1 - Actividad 1.2

## Piloto ERA5-Land - Enero 2024

Código de extracción inicial:

`25b147b`

Branch:

`feat/oe1-era5-pilot-act1.2`

Periodo:

`2024-01-01` a `2024-02-01`, fin exclusivo.

Dominio inicial:

302 celdas.

Días:

31.

Filas esperadas:

9362.

Filas obtenidas:

9362.

Duplicados:

0.

### Hallazgo principal

Se detectaron 62 filas con todas las bandas faltantes.

Posteriormente se determinó que correspondían a dos celdas durante los
31 días.

### Datos

`data/raw/era5/pilot/era5_pilot_2024_01.parquet`

### QA

`outputs/reports/act_1_2_era5_pilot_qa.csv`

### Metadata

`outputs/reports/act_1_2_era5_pilot_metadata.json`

### Bitácora

`docs/bitacora/act_1_2_era5_pilot.md`

### Log

`outputs/logs/act_1_2_era5_pilot.log`

### Tag del hito

`oe1-a1.2-pilot-2024-01-v1`

La documentación del piloto fue incorporada posteriormente mediante el
commit:

`6668741`

Estado:

**VALIDADO CON INCIDENCIA DOCUMENTADA**

---

## Diagnóstico de celdas faltantes

Script:

`src/zonificacion_maule/diagnose_missing.py`

Commit del script:

`a801a7f`

Celdas:

`ERA5_r1252_c1077`

`ERA5_r1256_c1074`

Fechas de diagnóstico:

- 1991-01-15;
- 2000-01-15;
- 2010-01-15;
- 2020-01-15;
- 2024-01-15.

Resultado:

ambas celdas permanecieron enmascaradas en todas las fechas
inspeccionadas.

Log:

`outputs/logs/act_1_2_missing_cells_temporal.log`

Estado:

**DIAGNÓSTICO COMPLETADO**

---

## Validación de conectividad del dominio climático

Dominio espacial:

302 celdas.

Exclusiones ERA5-Land:

2 celdas.

Dominio climático:

300 celdas.

Resultado Rook:

- componentes: 1;
- islas: 0.

Log:

`outputs/logs/act_1_2_era5_domain_rook.log`

Estado:

**PASS**

---

## Validación anual ERA5-Land - 2024

Run ID:

`era5_2024_2ea6d1b`

Commit:

`2ea6d1b8ed834d65a011e10cbe2b19759e918e6c`

Branch:

`feat/oe1-era5-pilot-act1.2`

Tag:

`oe1-a1.2-era5-2024-v1`

Dominio:

300 celdas ERA5-Land.

Periodo:

2024 completo.

Días:

366.

Filas esperadas:

109800.

Filas obtenidas:

109800.

Duplicados:

0.

Valores faltantes:

0.

Filas con faltantes:

0.

Estado:

**PASS**

### QA mensual

Los doce meses finalizaron con:

- cantidad esperada de filas;
- 0 duplicados;
- 0 valores faltantes;
- estado PASS.

### Dataset anual

`data/raw/era5/2024/era5_2024_2ea6d1b/era5_2024.parquet`

### QA anual

`outputs/runs/oe1/act_1_2/era5_2024_2ea6d1b/annual_qa.csv`

### Metadata

`outputs/runs/oe1/act_1_2/era5_2024_2ea6d1b/metadata.json`

### Manifest

`outputs/runs/oe1/act_1_2/era5_2024_2ea6d1b/manifest.json`

### Reporte

`outputs/runs/oe1/act_1_2/era5_2024_2ea6d1b/report.md`

### Log de terminal

`outputs/logs/act_1_2_era5_2024_2ea6d1b.log`

### Conclusión

La extracción diaria ERA5-Land fue validada durante un año completo
incluyendo las distintas estaciones del año.

La estructura del dataset, cobertura temporal y disponibilidad de las
300 celdas seleccionadas fueron consistentes durante 2024.

Este run habilita el paso a la extracción climatológica 1991-2020,
manteniendo controles de QA y almacenamiento incremental.

---

## Actividad 1.6 - Caracterización topográfica

Run ID:

`topography_e2aa21f`

Commit productor:

`e2aa21f02cb852765da6416451f0d217733a137c`

Branch de implementación:

`feat/oe1-topography-act1.6`

Tag:

`oe1-a1.6-topography-v1`

Dominio:

300 celdas ERA5-Land.

Topología espacial:

- componentes Rook: 1;
- islas: 0.

Fuente principal:

Copernicus DEM GLO-30 2024_1.

Fuente de contraste:

NASADEM.

Descriptores candidatos:

- `elevation_mean_m`;
- `elevation_sd_m`;
- `relief_p90_p10_m`;
- `slope_mean_deg`;
- `tpi500_abs_mean_m`.

Control de calidad:

- Copernicus: PASS;
- NASADEM: PASS;
- 300 `pixel_id` únicos en ambas fuentes;
- 0 valores faltantes;
- 0 valores infinitos;
- mismo dominio espacial de 300 celdas utilizado por M0.

Comparación Copernicus versus NASADEM:

- elevación media: Pearson = 0.999997, Spearman = 0.999936;
- desviación estándar de elevación: Pearson = 0.999959, Spearman = 0.999904;
- relieve P90-P10: Pearson = 0.999897, Spearman = 0.999774;
- pendiente media: Pearson = 0.997836, Spearman = 0.998064;
- TPI500 absoluto medio: Pearson = 0.999600, Spearman = 0.999540.

La mayor discrepancia puntual fue observada principalmente en celdas de
relieve elevado. Estas diferencias no alteran la elevada correspondencia
espacial observada entre ambas fuentes.

Conclusión:

Los descriptores topográficos agregados presentan una elevada estabilidad
frente a la fuente DEM utilizada. Copernicus DEM GLO-30 2024_1 se mantiene
como fuente principal para M1 y NASADEM como contraste de sensibilidad.

La comparación no considera NASADEM como verdad de terreno.

Estado:

**PASS**



---

## Actividad 1.7 - Construcción del escenario M1

Run ID:

`m1_features_1991_2020_be2d1a3`

Commit productor:

`be2d1a3cd86de7539e303bc67e1014f050c37fae`

Branch de implementación:

`feat/oe1-m1-act1.7`

Fuentes:

- M0 climático: `m0_features_1991_2020_0832ec9`;
- topografía: `topography_e2aa21f`;
- fuente topográfica seleccionada: Copernicus DEM GLO-30 2024_1.

Dominio:

300 celdas ERA5-Land.

Composición inicial:

- 15 características climáticas candidatas;
- 5 características topográficas candidatas;
- 20 características candidatas en total.

Control de calidad:

- filas: 300;
- `pixel_id` únicos: 300;
- celdas compartidas entre M0 y topografía: 300;
- valores faltantes: 0;
- valores infinitos: 0;
- relación de integración: uno a uno mediante `pixel_id`.

La Actividad 1.7 no realiza selección de variables, estandarización,
PCA ni clustering. Estas operaciones corresponden al Objetivo
Específico 2 y deberán ajustarse específicamente para M1.

Estado:

**PASS**


---

## Actividad 2.1 - Redundancia y estandarización de M1

### Diagnóstico de redundancia 2.1a

Run ID:

`m1_redundancy_f1b6189`

Commit productor:

`f1b6189a45fb448ef4c4bbff72952061032def45`

Entrada:

- escenario M1;
- 300 celdas;
- 20 características candidatas.

Control de calidad:

- 300 `pixel_id` únicos;
- 0 valores faltantes;
- 0 valores infinitos;
- 0 duplicados;
- 0 características constantes.

Criterio:

Correlación de Pearson con umbral de revisión `|r| >= 0.90`.

Resultado:

- 39 pares candidatos a redundancia;
- 28 pares clima-clima;
- 6 pares topografía-topografía;
- 5 pares clima-topografía.

El umbral se utilizó como criterio de diagnóstico y no como regla de
eliminación automática.

### Selección y estandarización 2.1b

Run ID:

`m1_standardized_edafe25`

Commit productor:

`edafe25c8bc9dbfc87cf4188ac4d5e2581347433`

Se conservaron las siete variables climáticas utilizadas por M0:

- `temp_mean_annual_c`;
- `temp_annual_range_c`;
- `precip_annual_mm`;
- `precip_seasonality_cv_pct`;
- `net_solar_radiation_mean_mj_m2_day`;
- `vpd_mean_kpa`;
- `wind_mean_vector_m_s`.

Como dimensión topográfica se seleccionó:

- `relief_p90_p10_m`.

La elevación media fue excluida por su elevada redundancia con el
gradiente térmico. Las restantes métricas de rugosidad fueron excluidas
por su elevada redundancia interna, manteniéndose `relief_p90_p10_m`
como descriptor representativo de heterogeneidad altitudinal intrapíxel.

Matriz final:

- celdas: 300;
- variables: 8;
- missing: 0;
- infinitos: 0.

Las variables fueron estandarizadas mediante `StandardScaler` ajustado
exclusivamente sobre M1 1991-2020.

Estado:

**PASS**


---

## Actividad 2.2 - PCA del escenario M1

Run ID:

`m1_pca_2b041d5`

Commit productor:

`2b041d5bb05428c16dd5722b5325d2048d5b51bc`

Entrada:

- escenario M1 estandarizado;
- 300 celdas;
- 8 variables;
- 7 variables climáticas;
- 1 descriptor topográfico: `relief_p90_p10_m`.

Metadata espacial:

- 300 `pixel_id` compartidos con la grilla canónica;
- 0 coordenadas faltantes;
- 0 coordenadas infinitas;
- 1 componente Rook;
- 0 islas.

Configuración PCA:

- `svd_solver='full'`;
- sin whitening;
- umbral de retención: 90% de varianza acumulada.

Varianza explicada:

- PC1: 73.4585%;
- PC2: 11.7373%;
- PC3: 8.5047%;
- acumulada PC1-PC3: 93.7005%.

Se retuvieron tres componentes principales.

El descriptor `relief_p90_p10_m` presentó loadings de:

- PC1: -0.3528;
- PC2: 0.0318;
- PC3: 0.4789.

La incorporación de relieve modifica la estructura latente respecto de M0,
pero no aumenta el número de componentes requeridos para superar el
umbral de 90% de varianza acumulada.

Los scores PCA retenidos contienen:

- 300 celdas;
- 3 componentes;
- 0 valores faltantes;
- 0 valores infinitos.

Estado:

**PASS**


---

## Actividad 2.3 - HAC-Ward del escenario M1

Run ID:

`m1_hac_c7e03fc`

Commit productor:

`c7e03fc19d953cbce362c26964a03b36a3979482`

Entrada:

- escenario M1;
- 300 celdas;
- 3 componentes principales;
- varianza PCA retenida: 93.7005%;
- 0 valores faltantes;
- 0 valores infinitos;
- 0 `pixel_id` duplicados.

Configuración:

- Hierarchical Agglomerative Clustering;
- linkage Ward;
- distancia euclidiana;
- una única jerarquía;
- K evaluado entre 2 y 10;
- scores PCA sin reestandarización posterior.

Resultados:

| K | Silhouette | Davies-Bouldin | WSS | Min cluster | Max cluster | Singletons |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.591468 | 0.587899 | 767.218764 | 100 | 200 | 0 |
| 3 | 0.508822 | 0.667492 | 528.023968 | 36 | 164 | 0 |
| 4 | 0.498022 | 0.629974 | 344.671348 | 36 | 123 | 0 |
| 5 | 0.505265 | 0.637809 | 214.845018 | 35 | 123 | 0 |
| 6 | 0.474663 | 0.688682 | 185.320154 | 24 | 123 | 0 |
| 7 | 0.354064 | 0.849946 | 158.796272 | 24 | 65 | 0 |
| 8 | 0.351948 | 0.822916 | 137.563987 | 8 | 65 | 0 |
| 9 | 0.357904 | 0.805765 | 119.224541 | 8 | 65 | 0 |
| 10 | 0.350035 | 0.810225 | 105.448857 | 8 | 65 | 0 |

Óptimos internos individuales:

- mayor Silhouette: K=2, 0.591468;
- menor Davies-Bouldin: K=2, 0.587899.

No se fija K final en esta actividad.

La selección final de K se realizará posteriormente mediante evaluación
multicriterio e integración de los resultados HAC-Ward y SKATER.

Estado:

**PASS**


---

## Actividad 2.4 - SKATER del escenario M1

Run ID:

`m1_skater_a498174`

Commit productor:

`a498174015c5d8e991e1b2de15f09bc3a9973a7d`

Entrada:

- escenario M1;
- 300 celdas;
- 3 componentes principales;
- varianza PCA retenida: 93.7005%;
- 0 valores faltantes;
- 0 valores infinitos;
- 0 geometrías inválidas.

Grafo espacial:

- contigüidad Rook;
- 300 nodos;
- 1 componente conexo;
- 0 islas;
- mínimo de vecinos: 1;
- máximo de vecinos: 4;
- promedio de vecinos: 3.6733.

Configuración:

- método SKATER;
- variables de clustering: PC1, PC2 y PC3;
- K evaluado entre 2 y 10;
- `floor=1`;
- restricción de conectividad espacial.

Resultados:

| K | Silhouette | Davies-Bouldin | WSS | Min | Max | Singletons | F |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.576279 | 0.636728 | 776.006352 | 124 | 176 | 0 | 0 |
| 3 | 0.492246 | 0.737488 | 556.447324 | 59 | 176 | 0 | 0 |
| 4 | 0.416146 | 0.792434 | 401.086846 | 28 | 148 | 0 | 0 |
| 5 | 0.325858 | 0.810111 | 350.897525 | 12 | 136 | 0 | 0 |
| 6 | 0.218068 | 1.073844 | 330.387344 | 12 | 101 | 0 | 0 |
| 7 | 0.222914 | 1.332566 | 287.323018 | 8 | 93 | 0 | 0 |
| 8 | 0.187213 | 1.442557 | 252.825325 | 8 | 93 | 0 | 0 |
| 9 | 0.131412 | 1.444323 | 234.465872 | 8 | 93 | 0 | 0 |
| 10 | 0.143413 | 1.406404 | 212.609091 | 8 | 93 | 0 | 0 |

Óptimos internos individuales:

- mayor Silhouette: K=2, 0.576279;
- menor Davies-Bouldin: K=2, 0.636728.

Todas las soluciones presentaron `fragmentation_excess = 0` y
0 clusters desconectados.

No se fija K final en esta actividad.

La selección de K se realizará en la Actividad 2.5 mediante evaluación
multicriterio.

Estado:

**PASS**


---

## Actividad 2.5 - Selección multicriterio del número de macrozonas

Run diagnóstico:

`k_diagnostics_2afd76f`

Commit productor del diagnóstico:

`2afd76f71d7986a24813b85620fdde5b48c811b1`

Se evaluaron valores de K entre 2 y 10 integrando:

- Silhouette;
- Davies-Bouldin;
- comportamiento de WSS;
- tamaño de clusters;
- presencia de singletons;
- fragmentación espacial mediante contigüidad Rook;
- estabilidad M0-M1 mediante ARI y NMI;
- coherencia cartográfica entre HAC-Ward y SKATER.

M0 se mantuvo como escenario principal y M1 como escenario de
sensibilidad a la incorporación de información topográfica.

Los principales codos WSS se localizaron en:

- M0 HAC: K=5;
- M0 SKATER: K=5;
- M1 HAC: K=5;
- M1 SKATER: K=4.

La evaluación automática priorizó inicialmente K=2, K=3 y K=4. Se
incorporó K=5 a la revisión cartográfica debido a la convergencia de los
codos WSS.

La revisión cartográfica mostró que:

- K=2 genera una regionalización robusta pero excesivamente general;
- K=3 genera tres grandes regiones espaciales coherentes y relativamente
  estables entre escenarios y métodos;
- K=4 introduce una subdivisión con mayor sensibilidad a método y escenario;
- K=5 presenta apoyo mediante WSS, pero sus subdivisiones adicionales
  muestran menor estabilidad cartográfica.

En K=3 no se observó fragmentación HAC en M0 ni M1. Las soluciones SKATER
permanecieron espacialmente conexas.

Se seleccionó un número común de macrozonas para mantener comparabilidad
entre M0 y M1 y entre HAC-Ward y SKATER.

K seleccionado:

**K = 3**

La selección representa un compromiso entre calidad interna, estabilidad,
coherencia espacial, parsimonia e interpretabilidad cartográfica.

Estado:

**PASS**


---

## Actividad 2.6 - Comparación HAC-Ward vs SKATER

Run ID:

`method_comparison_k3_ac597f1`

Commit productor:

`ac597f145f650f49e313850f1ad20af4b4bdf971`

Se compararon las soluciones HAC-Ward y SKATER utilizando el número
común de macrozonas seleccionado en la Actividad 2.5:

**K = 3**

La comparación se realizó separadamente para M0 y M1 mediante:

- Adjusted Rand Index (ARI);
- Normalized Mutual Information (NMI);
- coincidencia por celda después de alinear las etiquetas mediante
  asignación óptima de Hungarian.

Resultados:

| Escenario | ARI | NMI | Coincidencia | Desacuerdos |
|---|---:|---:|---:|---:|
| M0 | 0.396741 | 0.512840 | 66.67% | 100 |
| M1 | 0.461623 | 0.533583 | 66.33% | 101 |

Los resultados muestran una concordancia parcial entre HAC-Ward y SKATER.

Ambos métodos recuperan una estructura macroregional común, pero las
fronteras y asignaciones de una proporción relevante de celdas cambian
cuando se incorpora explícitamente la restricción de contigüidad espacial.

La concordancia estructural medida mediante ARI y NMI es ligeramente
mayor en M1 que en M0. Esta diferencia se interpreta descriptivamente y
no como evidencia de significancia estadística.

HAC-Ward se mantiene como referencia de clustering no restringido
espacialmente, mientras SKATER permite evaluar el efecto de imponer
regiones espacialmente contiguas.

Estado:

**PASS**


---

## Cierre del Objetivo Específico 2

El Objetivo Específico 2 quedó compuesto por las siguientes actividades:

- 2.1: análisis de redundancia y estandarización;
- 2.2: reducción dimensional mediante PCA;
- 2.3: clustering jerárquico HAC-Ward;
- 2.4: regionalización espacial SKATER;
- 2.5: selección multicriterio del número de macrozonas;
- 2.6: comparación HAC-Ward vs SKATER.

Se analizaron dos escenarios:

- M0: variables climáticas;
- M1: mismas variables climáticas más un descriptor de relieve.

En ambos escenarios el PCA retuvo tres componentes principales.

Se exploraron soluciones entre K=2 y K=10 y se seleccionó un número común
de tres macrozonas:

**K = 3**

La selección consideró métricas internas, WSS, tamaños de cluster,
fragmentación espacial, estabilidad frente a la incorporación de
topografía y revisión cartográfica.

La comparación final mostró que HAC-Ward y SKATER recuperan una estructura
regional parcialmente común, aunque presentan diferencias relevantes en
las fronteras debido a sus distintas formulaciones metodológicas.

Estado OE2:

**PASS**
