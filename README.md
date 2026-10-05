# Zonificación Climática de la Región del Maule

Memoria de título orientada a la construcción y evaluación de una zonificación climática de la Región del Maule mediante técnicas de clustering no supervisado y análisis espacial.

## Dataset climático principal

- ERA5-Land

## Periodo climatológico principal

- 1991–2020

## Pipeline general

ERA5-Land diario
→ control de calidad
→ descriptores climatológicos por celda
→ estandarización
→ PCA
→ HAC-Ward / SKATER
→ evaluación espacial y temporal

## Estado actual

Configuración inicial del entorno reproducible y preparación de la Actividad 1.1: definición de la unidad espacial basada en ERA5-Land.
