# Registro técnico y experimental

## Zonificación climática de la Región del Maule

Este directorio mantiene un registro resumido y navegable de las
principales decisiones metodológicas, incidencias técnicas, ejecuciones
y resultados intermedios del proyecto.

El objetivo es conservar la trazabilidad entre:

- código;
- versión Git;
- datos utilizados;
- resultados generados;
- problemas detectados;
- decisiones tomadas;
- justificación de los cambios.

Este registro complementa los logs, archivos de metadata y resultados
generados automáticamente por el pipeline.

---

## Estado actual

| Objetivo | Actividad | Etapa | Estado |
|---|---|---|---|
| OE1 | A1.1 | Grilla espacial canónica ERA5-Land | Validada |
| OE1 | A1.2 | Piloto ERA5-Land enero 2024 | Validado |
| OE1 | A1.2 | Validación anual ERA5-Land 2024 | Validada |
| OE1 | A1.3 | Extracción climatológica 1991-2020 | Pendiente |

---

## Dominio espacial actual

Grilla espacial canónica:

- fuente administrativa: SUBDERE DPA 2023;
- resolución espacial ERA5-Land: 0.1 grados;
- celdas espaciales de análisis: 302;
- criterio de pertenencia: centro del píxel ERA5-Land dentro del Maule.

Dominio climático ERA5-Land:

- celdas espaciales canónicas: 302;
- celdas ERA5-Land no disponibles: 2;
- celdas climáticas utilizables: 300;
- componentes Rook: 1;
- islas Rook: 0.

---

## Último run validado

Run:

`era5_2024_2ea6d1b`

Commit:

`2ea6d1b8ed834d65a011e10cbe2b19759e918e6c`

Tag:

`oe1-a1.2-era5-2024-v1`

Resultado:

- 366 días;
- 300 celdas;
- 109800 registros esperados;
- 109800 registros obtenidos;
- 0 duplicados;
- 0 valores faltantes;
- estado: PASS.

---

## Registro detallado

- [Decisiones metodológicas y técnicas](decisiones.md)
- [Incidencias y diagnósticos](incidencias.md)
- [Ejecuciones y resultados](ejecuciones.md)

---

## Convención de trazabilidad

Se utilizan cuatro elementos diferentes:

**Branch**

Representa una línea de trabajo o desarrollo.

**Commit**

Identifica exactamente una versión del código.

**Tag**

Marca un hito validado del proyecto.

**Run**

Representa una ejecución concreta y los resultados producidos por una
versión específica del código.

Por tanto:

`branch -> commit -> run -> resultados`

y, cuando el resultado constituye un hito:

`commit -> tag`