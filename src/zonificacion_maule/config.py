EE_PROJECT = "agile-binder-469503-m6"

# ============================================================
# ERA5-LAND
# ============================================================

ERA5_COLLECTION = "ECMWF/ERA5_LAND/DAILY_AGGR"

ERA5_REFERENCE_BAND = "temperature_2m"

ERA5_BANDS = [
    "temperature_2m",
    "temperature_2m_min",
    "temperature_2m_max",
    "dewpoint_temperature_2m",
    "total_precipitation_sum",
    "surface_net_solar_radiation_sum",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "potential_evaporation_sum",
]

ERA5_NATIVE_UNITS = {
    "temperature_2m": "K",
    "temperature_2m_min": "K",
    "temperature_2m_max": "K",
    "dewpoint_temperature_2m": "K",
    "total_precipitation_sum": "m",
    "surface_net_solar_radiation_sum": "J/m2",
    "u_component_of_wind_10m": "m/s",
    "v_component_of_wind_10m": "m/s",
    "potential_evaporation_sum": "m",
}

ERA5_PILOT_START = "2024-01-01"

# Earth Engine interpreta filterDate(start, end) con end exclusivo.
ERA5_PILOT_END = "2024-02-01"
ERA5_VALIDATION_YEAR = 2024


# ============================================================
# REGIÓN DE ESTUDIO
# ============================================================

REGION_NAME = "Maule"


# ============================================================
# SUBDERE DPA 2023
# ============================================================

SUBDERE_REGIONS_PATH = "data/reference/subdere_dpa_2023/REGIONES/REGIONES_v1.shp"

SUBDERE_REGION_CODE_FIELD = "CUT_REG"

SUBDERE_REGION_NAME_FIELD = "REGION"

SUBDERE_MAULE_CODE = "07"

SUBDERE_SOURCE_NAME = "SUBDERE DPA 2023"


# ============================================================
# ERA5-LAND - PERIODO CLIMATOLÓGICO
# ============================================================

ERA5_BASELINE_START_YEAR = 1991
ERA5_BASELINE_END_YEAR = 2020


# ============================================================
# CLUSTERING NO SUPERVISADO
# ============================================================

# Rango candidato común para HAC y SKATER.
# La selección definitiva de K se realiza posteriormente
# en la Actividad 2.5.
CLUSTER_K_MIN = 2
CLUSTER_K_MAX = 10

CLUSTER_K_VALUES = tuple(
    range(
        CLUSTER_K_MIN,
        CLUSTER_K_MAX + 1,
    )
)


# Mínimo de observaciones permitido por región SKATER.
# Se mantiene en 1; los singleton se registran explícitamente
# y pueden penalizarse en la selección multicriterio de K.
SKATER_FLOOR = 1
