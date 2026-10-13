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
# DOMINIO CLIMÁTICO ERA5-LAND
# ============================================================

# Celdas espacialmente válidas del Maule pero persistentemente
# enmascaradas en ERA5-Land durante el QA de la Actividad 1.2.
ERA5_UNAVAILABLE_PIXEL_IDS = [
    "ERA5_r1252_c1077",
    "ERA5_r1256_c1074",
]

# Año utilizado para la validación anual previa a 1991-2020.
ERA5_VALIDATION_YEAR = 2024

# ============================================================
# ERA5-LAND - PERIODO CLIMATOLÓGICO
# ============================================================

ERA5_BASELINE_START_YEAR = 1991
ERA5_BASELINE_END_YEAR = 2020


# ============================================================
# TOPOGRAFÍA - ACTIVIDAD 1.6
# ============================================================

# Fuente principal.
COPERNICUS_DEM_COLLECTION = "COPERNICUS/DEM/GLO30_2024_1"
COPERNICUS_DEM_BAND = "DEM"
COPERNICUS_WATER_BAND = "WBM"

# Fuente de contraste.
NASADEM_IMAGE = "NASA/NASADEM_HGT/001"
NASADEM_ELEVATION_BAND = "elevation"
NASADEM_WATER_BAND = "swb"

# Escala nominal de reducción.
TOPOGRAPHY_SCALE_M = 30

# Radio utilizado para Topographic Position Index.
TPI_RADIUS_M = 500

# Descriptores candidatos que posteriormente se incorporarán a M1.
TOPOGRAPHY_FEATURE_COLUMNS = [
    "elevation_mean_m",
    "elevation_sd_m",
    "relief_p90_p10_m",
    "slope_mean_deg",
    "tpi500_abs_mean_m",
]
