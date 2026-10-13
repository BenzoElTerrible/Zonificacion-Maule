# Registro de decisiones

## D001 - Fuente del límite administrativo regional

### Situación inicial

La primera versión de la grilla utilizaba FAO/GAUL 2015 como límite
administrativo de la Región del Maule.

Resultados aproximados de esa versión:

- celdas de soporte: 354;
- celdas de análisis: 301;
- celdas de frontera: 103;
- componentes Rook: 1;
- islas Rook: 0.

### Cambio

Se reemplazó FAO/GAUL por SUBDERE DPA 2023.

Resultados con SUBDERE:

- celdas de soporte: 353;
- celdas de análisis: 302;
- celdas de frontera: 103;
- componentes Rook: 1;
- islas Rook: 0.

### Justificación

SUBDERE corresponde a una fuente administrativa oficial chilena y
permite utilizar un límite regional coherente con el contexto nacional
y con otros componentes del proyecto.

### Decisión

SUBDERE DPA 2023 queda establecido como límite administrativo canónico
del proyecto.

### Impacto

El cambio produjo una diferencia pequeña en el número de celdas y no
alteró la conectividad Rook del dominio.

---

## D002 - Unidad espacial canónica

La unidad espacial corresponde a la grilla nativa de ERA5-Land.

Características principales:

- CRS: EPSG:4326;
- resolución angular: 0.1 grados;
- transformación afín ERA5-Land:
  `[0.1, 0, -180.05, 0, -0.1, 90.05]`.

Cada celda posee un identificador espacial estable `pixel_id`.

Ejemplo:

`ERA5_r1252_c1077`

### Decisión

No generar una grilla arbitraria independiente.

La grilla ERA5-Land constituye la unidad espacial común sobre la que se
integrarán las variables climáticas y los descriptores derivados.

---

## D003 - Criterio de pertenencia al Maule

Una celda se considera parte del dominio de análisis cuando el centro
de su píxel ERA5-Land se encuentra dentro del límite SUBDERE del Maule.

Las geometrías almacenadas corresponden a las celdas ERA5-Land
completas.

### Decisión

No recortar geométricamente las celdas ERA5-Land al límite
administrativo.

Esto conserva la identidad y geometría nativa del píxel.

---

## D004 - Separación entre dominio espacial y dominio climático

La grilla canónica contiene 302 celdas espaciales.

Durante el piloto ERA5-Land se detectaron dos celdas que pertenecen
espacialmente al Maule pero presentan valores ERA5-Land enmascarados.

Celdas:

- `ERA5_r1252_c1077`;
- `ERA5_r1256_c1074`.

### Decisión

Mantener las 302 celdas en la grilla espacial canónica.

Para las operaciones climáticas ERA5-Land utilizar únicamente las 300
celdas con datos disponibles.

Por tanto:

- dominio espacial: 302;
- dominio climático ERA5-Land: 300.

---

## D005 - Tratamiento de las dos celdas ERA5-Land sin datos

No se realizará interpolación ni imputación automática de estas celdas.

### Justificación

Los valores faltantes no corresponden a observaciones aisladas dentro
de una serie temporal, sino a posiciones que presentan ausencia
sistemática de las variables ERA5-Land analizadas.

Imputarlas introduciría valores artificiales sin una necesidad
metodológica demostrada.

### Decisión

Excluirlas únicamente del dominio climático ERA5-Land y mantener
registro explícito de la exclusión.

---

## D006 - Conectividad espacial

La contigüidad Rook se utiliza como criterio espacial principal.

Después de excluir las dos celdas sin información ERA5-Land:

- celdas: 300;
- componentes Rook: 1;
- islas Rook: 0.

### Decisión

El dominio de 300 celdas es espacialmente adecuado para los análisis
posteriores que requieran conectividad, incluyendo SKATER.

---

## D007 - Estrategia progresiva de extracción ERA5-Land

La extracción no se escala directamente a 1991-2020.

Se adoptó la secuencia:

1. piloto mensual;
2. QA del piloto;
3. validación anual;
4. QA anual;
5. extracción climatológica completa.

### Justificación

Esta estrategia permite detectar problemas de unidades, máscaras,
rangos, disponibilidad y estructura antes de realizar una extracción
de treinta años.

---

## D008 - Variable potential_evaporation_sum

`potential_evaporation_sum` se mantiene actualmente como variable
extraída para diagnóstico.

Durante 2024 mostró una fuerte predominancia de valores negativos.

### Decisión actual

No utilizar todavía esta variable como descriptor climático definitivo.

Antes de incorporarla se debe confirmar:

- definición física;
- convención de signo;
- unidades;
- transformación apropiada;
- interpretación dentro de ERA5-Land.

Estado:

**Pendiente de validación física.**

---

## D009 - Precipitación ligeramente negativa

Durante el QA anual 2024 se observaron valores negativos extremadamente
pequeños de `total_precipitation_sum`.

Mínimo observado:

`-2.231729e-08 m`

equivalente aproximadamente a:

`-0.000022 mm`.

### Decisión actual

No modificar todavía los datos originales.

Antes de aplicar una corrección como truncar valores negativos a cero,
la decisión debe quedar documentada y realizarse durante la etapa de
transformaciones físicas y QA.

Estado:

**Pendiente de decisión en preprocesamiento.**

---

## D010 - Versionado y registro de ejecuciones

Se separan cuatro conceptos:

- branch: línea de desarrollo;
- commit: versión exacta del código;
- tag: hito validado;
- run: ejecución y resultados producidos.

Los datos brutos grandes no se utilizarán como mecanismo de versionado
Git.

Los resultados importantes se asociarán a su commit y run mediante
metadata, manifests, logs y reportes.

---

## D011 - Caracterización topográfica para el escenario M1

### Propósito

La topografía se incorpora como análisis de sensibilidad del escenario
climático principal M0. Su función es evaluar cuánto cambia la
regionalización cuando se añade una representación parsimoniosa del
relieve.

### Dominio espacial

Se utilizarán las mismas 300 celdas del dominio climático ERA5-Land.

No se construirá una nueva grilla y no se realizará downscaling de las
variables climáticas.

Las geometrías corresponden a las celdas ERA5-Land completas ya
establecidas como unidad espacial canónica.

Dentro de cada geometría se utilizarán únicamente píxeles terrestres
válidos del producto topográfico para evitar que cuerpos de agua,
especialmente el océano en las celdas costeras, modifiquen los
descriptores del relieve.

### Fuente principal

Copernicus DEM GLO-30 2024_1.

### Fuente de contraste

NASADEM.

NASADEM no será considerado verdad de terreno. Su función es proporcionar
una segunda representación de elevación con origen y procesamiento
diferentes para evaluar la sensibilidad de los descriptores agregados a
la fuente DEM utilizada.

### Descriptores candidatos

1. elevación media;
2. desviación estándar de elevación;
3. relieve interno P90-P10;
4. pendiente media;
5. media del valor absoluto de TPI con radio de 500 m.

### Alcance

No se incorporarán en el núcleo actual aspecto, CHILI, geomorphons,
landforms, litología ni otros productos fisiográficos.

La selección posterior de variables para M1 se realizará en la
Actividad 2.1 mediante análisis de redundancia y criterio físico.

### Decisión

Copernicus DEM GLO-30 2024_1 queda establecido como fuente topográfica
principal y NASADEM como contraste de sensibilidad para la Actividad 1.6.


---

## D012 - Construcción del escenario M1

### Definición

El escenario M1 se define como la integración de las características
climáticas candidatas de M0 con los descriptores topográficos validados
en la Actividad 1.6.

La integración se realizará mediante una relación uno a uno utilizando
`pixel_id`.

### Composición inicial

M1 contendrá:

- 15 características climáticas candidatas;
- 5 características topográficas candidatas;
- 300 celdas ERA5-Land.

Por tanto, antes de la selección de redundancia, M1 dispondrá de 20
características candidatas.

### Fuente topográfica

Se utilizarán los descriptores derivados de Copernicus DEM GLO-30 2024_1.

NASADEM permanece como fuente de contraste utilizada durante la
Actividad 1.6 y no se añadirá como un segundo conjunto de variables a M1.

### Alcance

La Actividad 1.7 no realiza selección de variables, estandarización,
PCA ni clustering.

Estas operaciones corresponden al Objetivo Específico 2 y deberán
ajustarse específicamente sobre M1.

### Decisión

M0 permanece como escenario climático principal y M1 se utiliza como
experimento de sensibilidad para cuantificar el efecto de incorporar
topografía.
