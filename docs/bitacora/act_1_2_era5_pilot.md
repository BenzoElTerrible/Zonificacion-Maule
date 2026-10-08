# Actividad 1.2: Piloto ERA5-Land

## Ejecución

- Fecha UTC: 2026-10-08T04:57:18.041638+00:00
- Periodo: 2024-01-01 a 2024-02-01 (fecha final exclusiva)
- Colección: `ECMWF/ERA5_LAND/DAILY_AGGR`
- Celdas de análisis: 302
- Imágenes diarias: 31
- Filas esperadas: 9362
- Filas obtenidas: 9362
- Duplicados date + pixel_id: 0

## Reproducibilidad

- Branch: `feat/oe1-era5-pilot-act1.2`
- Commit: `25b147bcc26554dff2fa311b4e2acb0cb3f8e308`
- Archivos versionados modificados: `False`

## Bandas

- `temperature_2m` (K)
- `temperature_2m_min` (K)
- `temperature_2m_max` (K)
- `dewpoint_temperature_2m` (K)
- `total_precipitation_sum` (m)
- `surface_net_solar_radiation_sum` (J/m2)
- `u_component_of_wind_10m` (m/s)
- `v_component_of_wind_10m` (m/s)
- `potential_evaporation_sum` (m)

## QA por banda

```text
                           band native_unit  n_values  n_missing  missing_pct  n_negative    native_min    native_p01  native_median    native_p99    native_max   qa_unit    qa_min    qa_max
                 temperature_2m           K      9362         62       0.6623           0  2.789977e+02  2.812725e+02   2.929346e+02  2.985733e+02  2.994608e+02      degC  5.847700 26.310752
             temperature_2m_min           K      9362         62       0.6623           0  2.734456e+02  2.755612e+02   2.860737e+02  2.913907e+02  2.927558e+02      degC  0.295648 19.605798
             temperature_2m_max           K      9362         62       0.6623           0  2.829137e+02  2.855009e+02   2.995858e+02  3.071611e+02  3.083465e+02      degC  9.763712 35.196481
        dewpoint_temperature_2m           K      9362         62       0.6623           0  2.651366e+02  2.705326e+02   2.825460e+02  2.887018e+02  2.899640e+02      degC -8.013371 16.813983
        total_precipitation_sum           m      9362         62       0.6623           0  0.000000e+00  0.000000e+00   8.583069e-07  2.192772e-03  9.085178e-03        mm  0.000000  9.085178
surface_net_solar_radiation_sum        J/m2      9362         62       0.6623           0  1.438294e+07  1.704241e+07   2.750322e+07  3.042328e+07  3.138839e+07 MJ/m2/day 14.382938 31.388388
        u_component_of_wind_10m         m/s      9362         62       0.6623         243 -1.688053e+00 -3.599289e-01   1.037711e+00  2.466087e+00  3.247876e+00       m/s -1.688053  3.247876
        v_component_of_wind_10m         m/s      9362         62       0.6623        3872 -2.291814e+00 -1.260732e+00   2.200150e-01  4.766436e+00  6.378305e+00       m/s -2.291814  6.378305
      potential_evaporation_sum           m      9362         62       0.6623        9300 -4.801012e-02 -3.703762e-02  -1.122478e-02 -1.053542e-03 -2.159178e-05         m -0.048010 -0.000022
```

## Interpretación pendiente

Revisar rangos físicos, valores faltantes, signos y unidades antes de escalar la extracción a un año completo.
