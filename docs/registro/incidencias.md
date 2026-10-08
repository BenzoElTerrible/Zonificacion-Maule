# Registro de incidencias

## I001 - Valores faltantes en el piloto ERA5-Land

### Actividad

OE1 - Actividad 1.2.

### Detección

Piloto enero 2024.

### Síntoma

El dataset contenía:

- 9362 filas esperadas;
- 9362 filas obtenidas;
- 0 duplicados;
- 62 valores faltantes por banda.

### Diagnóstico

Los faltantes no estaban distribuidos aleatoriamente.

Las 62 filas correspondían exactamente a:

`2 celdas x 31 días`

Celdas afectadas:

`ERA5_r1252_c1077`

- longitud: -72.3;
- latitud: -35.2;
- cobertura SUBDERE: 82.77 %;
- celda de frontera: sí.

`ERA5_r1256_c1074`

- longitud: -72.6;
- latitud: -35.6;
- cobertura SUBDERE: 73.15 %;
- celda de frontera: sí.

### Estado

Resuelta mediante diagnóstico y exclusión explícita del dominio
climático.

---

## I002 - Máscara tierra-mar no explica directamente los faltantes

Se evaluó inicialmente si las dos celdas correspondían a posiciones
marinas.

Resultados de `land_sea_mask`:

`ERA5_r1252_c1077`

`0.9851779937744141`

`ERA5_r1256_c1074`

`0.9934029579162598`

Ambas presentan una fracción terrestre muy alta.

Sin embargo, `temperature_2m` apareció enmascarada en ambas posiciones.

### Conclusión

La hipótesis simple de que las celdas no tenían datos por corresponder
a píxeles marinos no fue suficiente para explicar el comportamiento.

### Estado

Diagnosticada.

---

## I003 - Persistencia temporal de las dos celdas enmascaradas

Se inspeccionó `temperature_2m` en fechas separadas:

- 1991-01-15;
- 2000-01-15;
- 2010-01-15;
- 2020-01-15;
- 2024-01-15.

En todos los casos las dos celdas permanecieron enmascaradas.

Además, durante los 31 días de enero de 2024 ambas presentaron ausencia
de todas las bandas seleccionadas.

### Precisión metodológica

La prueba no demuestra exhaustivamente que las celdas estén
enmascaradas en cada día existente entre 1991 y 2024.

Sí entrega evidencia suficiente para tratarlas como una incidencia
sistemática y volver a verificar la disponibilidad durante las
extracciones posteriores.

### Estado

Resuelta para la definición actual del dominio climático.

---

## I004 - Efecto de la exclusión sobre conectividad Rook

Después de excluir las dos celdas se comprobó:

- dominio climático: 300 celdas;
- componentes Rook: 1;
- islas Rook: 0.

### Conclusión

La exclusión no fragmenta el dominio espacial utilizado por ERA5-Land.

### Estado

Resuelta.

---

## I005 - Valores negativos mínimos de precipitación

Durante la validación anual 2024:

- observaciones: 109800;
- valores negativos detectados: 1391;
- mínimo: `-2.231729e-08 m`.

La magnitud es extremadamente pequeña.

### Acción actual

Conservar los valores originales durante la extracción.

La transformación o corrección se decidirá en la etapa de
preprocesamiento físico.

### Estado

Pendiente.

---

## I006 - Comportamiento de potential_evaporation_sum

Durante 2024:

- observaciones: 109800;
- valores negativos: 108491;
- mínimo: aproximadamente `-0.049610 m`;
- máximo: aproximadamente `0.000567 m`.

### Problema

La variable requiere revisar cuidadosamente su definición y convención
de signo antes de interpretarla como evaporación potencial o utilizarla
como feature climática.

### Acción actual

Mantenerla en los datos brutos y QA.

No incorporarla todavía al conjunto definitivo de descriptores
climáticos.

### Estado

Pendiente de validación física.

---

## I007 - Primera ejecución del diagnóstico temporal previa al commit

La primera ejecución de `diagnose_missing.py` se realizó mientras el
archivo todavía no había sido incorporado al historial Git.

El log registró:

`25b147bcc26554dff2fa311b4e2acb0cb3f8e308`

Posteriormente el script fue incorporado mediante:

`a801a7f`

### Consecuencia

El resultado sigue registrado mediante el log, pero la primera corrida
no posee correspondencia perfecta entre el commit indicado y el
contenido aún no versionado del script.

### Acción correctiva

Desde este punto se adopta la secuencia:

`editar -> Ruff -> commit -> push -> ejecutar`

para las ejecuciones consideradas oficiales.

### Estado

Resuelta como mejora del procedimiento de reproducibilidad.