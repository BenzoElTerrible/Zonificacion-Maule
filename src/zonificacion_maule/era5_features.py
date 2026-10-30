import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from zonificacion_maule.config import (
    ERA5_BASELINE_END_YEAR,
    ERA5_BASELINE_START_YEAR,
)
from zonificacion_maule.era5 import get_git_info

# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

ACT14_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe1" / "act_1_4"
)


def resolve_source_run():
    metadata_files = list(
        ACT14_RUNS_ROOT.glob("*/metadata.json")
    )

    if not metadata_files:
        raise FileNotFoundError(
            "No existen runs de la Actividad 1.4"
        )

    metadata_path = max(
        metadata_files,
        key=lambda path: path.stat().st_mtime,
    )

    with open(metadata_path, encoding="utf-8") as file:
        metadata = json.load(file)

    source_run_id = metadata["run_id"]
    source_path = ROOT / metadata["processed_file"]

    if not source_path.exists():
        raise FileNotFoundError(
            f"No existe dataset procesado de Act. 1.4: {source_path}"
        )

    return source_run_id, source_path


SOURCE_RUN_ID, SOURCE_PATH = resolve_source_run()

CLIMATE_DOMAIN_PATH = (
    ROOT / "data" / "processed" / "era5_climate_domain.parquet"
)


def get_climate_pixel_count():
    if not CLIMATE_DOMAIN_PATH.exists():
        raise FileNotFoundError(CLIMATE_DOMAIN_PATH)

    domain = pd.read_parquet(
        CLIMATE_DOMAIN_PATH,
        columns=["era5_available"],
    )

    return int(domain["era5_available"].sum())


EXPECTED_PIXELS = get_climate_pixel_count()


GRID_PATH = ROOT / "data" / "processed" / "grid_era5.parquet"

PROCESSED_ROOT = ROOT / "data" / "processed" / "era5" / "act_1_5"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe1" / "act_1_5"


FEATURE_COLUMNS = [
    "temp_mean_annual_c",
    "temp_coldest_month_c",
    "temp_warmest_month_c",
    "temp_annual_range_c",
    "temp_seasonality_monthly_sd_c",
    "frost_days_mean_annual",
    "precip_annual_mm",
    "precip_summer_djf_mm",
    "precip_winter_jja_mm",
    "precip_wettest_month_mm",
    "precip_driest_month_mm",
    "precip_seasonality_cv_pct",
    "net_solar_radiation_mean_mj_m2_day",
    "vpd_mean_kpa",
    "wind_mean_vector_m_s",
]


# ============================================================
# UTILIDADES
# ============================================================


def write_json(path, data):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def relative_path(path):
    return str(path.relative_to(ROOT))


# ============================================================
# CARGA
# ============================================================


def load_daily_data():
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(
            f"No existe el dataset procesado de A1.4: {SOURCE_PATH}"
        )

    print()
    print("CARGANDO DATASET PROCESADO A1.4")
    print("===============================")

    print(SOURCE_PATH)

    data = pd.read_parquet(SOURCE_PATH)

    required = [
        "date",
        "pixel_id",
        "temperature_mean_c",
        "temperature_min_c",
        "temperature_max_c",
        "precipitation_mm_day",
        "net_solar_radiation_mj_m2_day",
        "wind_mean_vector_m_s",
        "vpd_from_daily_mean_kpa",
    ]

    missing = set(required) - set(data.columns)

    if missing:
        raise RuntimeError(f"Faltan columnas requeridas: {sorted(missing)}")

    data["date"] = pd.to_datetime(data["date"])

    return data


# ============================================================
# QA DE ENTRADA
# ============================================================


def validate_daily_data(data):
    expected_dates = pd.date_range(
        f"{ERA5_BASELINE_START_YEAR}-01-01",
        f"{ERA5_BASELINE_END_YEAR + 1}-01-01",
        inclusive="left",
    )

    expected_days = len(expected_dates)

    expected_pixels = EXPECTED_PIXELS

    expected_rows = expected_days * expected_pixels

    qa = {
        "rows": len(data),
        "expected_rows": int(expected_rows),
        "unique_dates": int(data["date"].nunique()),
        "expected_dates": int(expected_days),
        "unique_pixels": int(data["pixel_id"].nunique()),
        "expected_pixels": int(expected_pixels),
        "duplicates": int(
            data.duplicated(
                [
                    "date",
                    "pixel_id",
                ]
            ).sum()
        ),
        "missing_values": int(data.isna().sum().sum()),
    }

    if qa["rows"] != expected_rows:
        raise RuntimeError("Número de filas inesperado")

    if qa["unique_dates"] != expected_days:
        raise RuntimeError("Número de fechas inesperado")

    if qa["unique_pixels"] != expected_pixels:
        raise RuntimeError("Número de pixel_id inesperado")

    if qa["duplicates"] != 0:
        raise RuntimeError("Existen duplicados")

    if qa["missing_values"] != 0:
        raise RuntimeError("Existen valores faltantes")

    return qa


# ============================================================
# AGREGACIÓN MENSUAL
# ============================================================


def build_monthly_data(data):
    work = data.copy()

    work["year"] = work["date"].dt.year

    work["month"] = work["date"].dt.month

    monthly = work.groupby(
        [
            "pixel_id",
            "year",
            "month",
        ],
        as_index=False,
    ).agg(
        temperature_monthly_mean_c=(
            "temperature_mean_c",
            "mean",
        ),
        precipitation_monthly_total_mm=(
            "precipitation_mm_day",
            "sum",
        ),
        net_solar_radiation_monthly_mean_mj_m2_day=(
            "net_solar_radiation_mj_m2_day",
            "mean",
        ),
        vpd_monthly_mean_kpa=(
            "vpd_from_daily_mean_kpa",
            "mean",
        ),
        wind_monthly_mean_vector_m_s=(
            "wind_mean_vector_m_s",
            "mean",
        ),
    )

    expected_rows = EXPECTED_PIXELS * 30 * 12

    if len(monthly) != expected_rows:
        raise RuntimeError(
            "Número inesperado de "
            "registros mensuales. "
            f"Esperados={expected_rows}, "
            f"obtenidos={len(monthly)}"
        )

    years_per_pixel_month = monthly.groupby(
        [
            "pixel_id",
            "month",
        ]
    ).size()

    if not (years_per_pixel_month == 30).all():
        raise RuntimeError("No todos los pixel-mes poseen 30 años")

    return (
        work,
        monthly,
    )


# ============================================================
# CLIMATOLOGÍA MENSUAL
# ============================================================


def build_monthly_climatology(
    monthly,
):
    climatology = monthly.groupby(
        [
            "pixel_id",
            "month",
        ],
        as_index=False,
    ).agg(
        temperature_monthly_mean_c=(
            "temperature_monthly_mean_c",
            "mean",
        ),
        precipitation_monthly_mean_total_mm=(
            "precipitation_monthly_total_mm",
            "mean",
        ),
        net_solar_radiation_monthly_mean_mj_m2_day=(
            "net_solar_radiation_monthly_mean_mj_m2_day",
            "mean",
        ),
        vpd_monthly_mean_kpa=(
            "vpd_monthly_mean_kpa",
            "mean",
        ),
        wind_monthly_mean_vector_m_s=(
            "wind_monthly_mean_vector_m_s",
            "mean",
        ),
    )

    expected_rows = EXPECTED_PIXELS * 12

    if len(climatology) != expected_rows:
        raise RuntimeError("Climatología mensual incompleta")

    return climatology


# ============================================================
# FEATURES DE TEMPERATURA
# ============================================================


def build_temperature_features(
    daily,
    climatology,
):
    annual_mean = (
        daily.groupby("pixel_id")["temperature_mean_c"]
        .mean()
        .rename("temp_mean_annual_c")
    )

    monthly_temp = climatology.pivot(
        index="pixel_id",
        columns="month",
        values=("temperature_monthly_mean_c"),
    )

    coldest = monthly_temp.min(axis=1).rename("temp_coldest_month_c")

    warmest = monthly_temp.max(axis=1).rename("temp_warmest_month_c")

    annual_range = (warmest - coldest).rename("temp_annual_range_c")

    seasonality = monthly_temp.std(
        axis=1,
        ddof=0,
    ).rename("temp_seasonality_monthly_sd_c")

    frost = (
        daily.assign(frost_day=(daily["temperature_min_c"] < 0.0).astype(int))
        .groupby(
            [
                "pixel_id",
                "year",
            ]
        )["frost_day"]
        .sum()
        .groupby("pixel_id")
        .mean()
        .rename("frost_days_mean_annual")
    )

    return pd.concat(
        [
            annual_mean,
            coldest,
            warmest,
            annual_range,
            seasonality,
            frost,
        ],
        axis=1,
    )


# ============================================================
# FEATURES DE PRECIPITACIÓN
# ============================================================


def build_precipitation_features(
    climatology,
):
    monthly_precip = climatology.pivot(
        index="pixel_id",
        columns="month",
        values=("precipitation_monthly_mean_total_mm"),
    )

    annual = monthly_precip.sum(axis=1).rename("precip_annual_mm")

    summer = (
        monthly_precip[
            [
                12,
                1,
                2,
            ]
        ]
        .sum(axis=1)
        .rename("precip_summer_djf_mm")
    )

    winter = (
        monthly_precip[
            [
                6,
                7,
                8,
            ]
        ]
        .sum(axis=1)
        .rename("precip_winter_jja_mm")
    )

    wettest = monthly_precip.max(axis=1).rename("precip_wettest_month_mm")

    driest = monthly_precip.min(axis=1).rename("precip_driest_month_mm")

    monthly_mean = monthly_precip.mean(axis=1)

    monthly_sd = monthly_precip.std(
        axis=1,
        ddof=0,
    )

    seasonality_cv = ((monthly_sd / monthly_mean) * 100.0).rename(
        "precip_seasonality_cv_pct"
    )

    seasonality_cv = seasonality_cv.where(monthly_mean > 0)

    return pd.concat(
        [
            annual,
            summer,
            winter,
            wettest,
            driest,
            seasonality_cv,
        ],
        axis=1,
    )


# ============================================================
# OTRAS FEATURES CLIMÁTICAS
# ============================================================


def build_other_features(
    daily,
):
    return daily.groupby("pixel_id").agg(
        net_solar_radiation_mean_mj_m2_day=(
            "net_solar_radiation_mj_m2_day",
            "mean",
        ),
        vpd_mean_kpa=(
            "vpd_from_daily_mean_kpa",
            "mean",
        ),
        wind_mean_vector_m_s=(
            "wind_mean_vector_m_s",
            "mean",
        ),
    )


# ============================================================
# MATRIZ M0 PRELIMINAR
# ============================================================


def build_features(
    daily,
    climatology,
):
    temperature = build_temperature_features(
        daily=daily,
        climatology=climatology,
    )

    precipitation = build_precipitation_features(
        climatology=climatology,
    )

    other = build_other_features(daily=daily)

    features = pd.concat(
        [
            temperature,
            precipitation,
            other,
        ],
        axis=1,
    )

    features = features.reset_index()

    return features


# ============================================================
# COORDENADAS COMO METADATA
# ============================================================


def attach_spatial_metadata(
    features,
):
    grid = pd.read_parquet(
        GRID_PATH,
        columns=[
            "pixel_id",
            "longitude",
            "latitude",
        ],
    )

    grid = grid.drop_duplicates(
        subset=[
            "pixel_id",
        ]
    )

    result = features.merge(
        grid,
        on="pixel_id",
        how="left",
        validate="one_to_one",
    )

    ordered_columns = [
        "pixel_id",
        "longitude",
        "latitude",
        *FEATURE_COLUMNS,
    ]

    return result[ordered_columns]


# ============================================================
# QA DE FEATURES
# ============================================================


def validate_features(
    features,
):
    feature_values = features[FEATURE_COLUMNS]

    qa = {
        "rows": len(features),
        "unique_pixels": int(features["pixel_id"].nunique()),
        "feature_count": len(FEATURE_COLUMNS),
        "missing_values": int(feature_values.isna().sum().sum()),
        "infinite_values": int(np.isinf(feature_values.to_numpy()).sum()),
        "duplicated_pixels": int(features["pixel_id"].duplicated().sum()),
    }

    if qa["rows"] != EXPECTED_PIXELS:
        raise RuntimeError(f"La matriz M0 no contiene {EXPECTED_PIXELS} filas")

    if qa["unique_pixels"] != EXPECTED_PIXELS:
        raise RuntimeError(f"La matriz M0 no contiene {EXPECTED_PIXELS} pixel_id únicos")

    if qa["missing_values"] != 0:
        raise RuntimeError("La matriz M0 contiene valores faltantes")

    if qa["infinite_values"] != 0:
        raise RuntimeError("La matriz M0 contiene valores infinitos")

    if qa["duplicated_pixels"] != 0:
        raise RuntimeError("La matriz M0 contiene pixel_id duplicados")

    return qa


def build_feature_qa(
    features,
):
    rows = []

    for feature in FEATURE_COLUMNS:
        values = features[feature]

        rows.append(
            {
                "feature": feature,
                "min": float(values.min()),
                "p01": float(values.quantile(0.01)),
                "median": float(values.median()),
                "mean": float(values.mean()),
                "p99": float(values.quantile(0.99)),
                "max": float(values.max()),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# REPORTE
# ============================================================


def write_report(
    path,
    run_id,
    git_info,
    input_qa,
    feature_qa_summary,
    status,
):
    lines = [
        "# OE1 - Actividad 1.5",
        "",
        "# Características climatológicas M0",
        "",
        f"Run: `{run_id}`",
        "",
        "## Fuente",
        "",
        f"- Run A1.4: `{SOURCE_RUN_ID}`",
        (
            "- Periodo climatológico: "
            f"{ERA5_BASELINE_START_YEAR}-"
            f"{ERA5_BASELINE_END_YEAR}"
        ),
        "",
        "## Código",
        "",
        f"- Branch: `{git_info['branch']}`",
        f"- Commit: `{git_info['commit']}`",
        "",
        "## Dataset de entrada",
        "",
        (f"- Filas diarias: {input_qa['rows']}"),
        (f"- Fechas: {input_qa['unique_dates']}"),
        (f"- Celdas: {input_qa['unique_pixels']}"),
        "",
        "## Matriz M0 preliminar",
        "",
        (f"- Celdas: {feature_qa_summary['rows']}"),
        (f"- Features climáticas: {feature_qa_summary['feature_count']}"),
        (f"- Missing values: {feature_qa_summary['missing_values']}"),
        (f"- Infinite values: {feature_qa_summary['infinite_values']}"),
        "",
        "## Features",
        "",
    ]

    for feature in FEATURE_COLUMNS:
        lines.append(f"- `{feature}`")

    lines.extend(
        [
            "",
            "## Decisiones metodológicas",
            "",
            ("`potential_evaporation_sum` no participa en esta versión de M0."),
            "",
            (
                "Las estaciones se interpretan en el "
                "hemisferio sur: verano DJF e invierno JJA."
            ),
            "",
            (
                "La precipitación estacional se obtiene "
                "desde la climatología mensual, evitando "
                "problemas de borde temporal de las "
                "estaciones DJF."
            ),
            "",
            (
                "`frost_days_mean_annual` representa el "
                "número medio anual de días con Tmin ERA5-Land "
                "< 0 °C por celda. Debe interpretarse como un "
                "descriptor del reanálisis a escala de grilla, "
                "no como observación de estación."
            ),
            "",
            (
                "Esta matriz corresponde a M0 preliminar. "
                "La selección definitiva de variables se "
                "realizará posteriormente mediante diagnóstico "
                "de redundancia, estandarización y PCA."
            ),
            "",
            f"## Estado: **{status}**",
            "",
        ]
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# MAIN
# ============================================================


def main():
    print()
    print("OE1 - ACTIVIDAD 1.5")
    print("CARACTERÍSTICAS CLIMATOLÓGICAS")
    print("==============================")

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = (
        "m0_features_"
        f"{ERA5_BASELINE_START_YEAR}_"
        f"{ERA5_BASELINE_END_YEAR}_"
        f"{short_commit}"
    )

    processed_run_dir = PROCESSED_ROOT / run_id

    run_dir = RUNS_ROOT / run_id

    processed_run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(f"Run ID: {run_id}")

    print(f"Commit: {git_info['commit']}")

    print(f"Branch: {git_info['branch']}")

    daily = load_daily_data()

    print()
    print("QA ENTRADA")
    print("==========")

    input_qa = validate_daily_data(daily)

    for key, value in input_qa.items():
        print(f"{key}: {value}")

    print()
    print("AGREGACIÓN MENSUAL")
    print("==================")

    (
        daily,
        monthly,
    ) = build_monthly_data(daily)

    print(f"Filas mensuales: {len(monthly)}")

    climatology = build_monthly_climatology(monthly)

    print(f"Filas climatología mensual: {len(climatology)}")

    print()
    print("CONSTRUYENDO FEATURES")
    print("=====================")

    features = build_features(
        daily=daily,
        climatology=climatology,
    )

    features = attach_spatial_metadata(features)

    feature_qa_summary = validate_features(features)

    feature_qa = build_feature_qa(features)

    status = "PASS"

    print()
    print("QA MATRIZ M0")
    print("============")

    for key, value in feature_qa_summary.items():
        print(f"{key}: {value}")

    print()
    print("QA POR FEATURE")
    print("==============")

    print(feature_qa.to_string(index=False))

    # --------------------------------------------------------
    # Guardado
    # --------------------------------------------------------

    features_parquet = processed_run_dir / "m0_features_1991_2020.parquet"

    features_csv = processed_run_dir / "m0_features_1991_2020.csv"

    monthly_path = processed_run_dir / "monthly_climatology_1991_2020.parquet"

    feature_qa_path = run_dir / "feature_qa.csv"

    metadata_path = run_dir / "metadata.json"

    manifest_path = run_dir / "manifest.json"

    report_path = run_dir / "report.md"

    features.to_parquet(
        features_parquet,
        index=False,
    )

    features.to_csv(
        features_csv,
        index=False,
    )

    climatology.to_parquet(
        monthly_path,
        index=False,
    )

    feature_qa.to_csv(
        feature_qa_path,
        index=False,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE1",
        "activity": "1.5",
        "experiment": ("Climatological features for preliminary M0"),
        "created_utc": (datetime.now(UTC).isoformat()),
        "source_run": (SOURCE_RUN_ID),
        "period": {
            "start_year": (ERA5_BASELINE_START_YEAR),
            "end_year": (ERA5_BASELINE_END_YEAR),
        },
        "input_qa": (input_qa),
        "feature_qa": (feature_qa_summary),
        "feature_columns": (FEATURE_COLUMNS),
        "potential_evaporation_in_m0": (False),
        "status": status,
        "git": git_info,
        "features_parquet": (relative_path(features_parquet)),
        "features_csv": (relative_path(features_csv)),
        "monthly_climatology": (relative_path(monthly_path)),
    }

    write_json(
        metadata_path,
        metadata,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE1",
        "activity": "1.5",
        "title": ("Preliminary climate-only M0 features"),
        "status": status,
        "git_commit": (git_info["commit"]),
        "git_branch": (git_info["branch"]),
        "source_run": (SOURCE_RUN_ID),
        "artifacts": {
            "features_parquet": (relative_path(features_parquet)),
            "features_csv": (relative_path(features_csv)),
            "monthly_climatology": (relative_path(monthly_path)),
            "feature_qa": (relative_path(feature_qa_path)),
            "metadata": (relative_path(metadata_path)),
            "report": (relative_path(report_path)),
        },
    }

    write_json(
        manifest_path,
        manifest,
    )

    write_report(
        path=report_path,
        run_id=run_id,
        git_info=git_info,
        input_qa=input_qa,
        feature_qa_summary=(feature_qa_summary),
        status=status,
    )

    print()
    print("RESULTADO")
    print("=========")

    print(f"Estado: {status}")

    print(f"Dimensión M0 preliminar: {len(features)} x {len(FEATURE_COLUMNS)} features")

    print()
    print("RUN REGISTRADO")
    print("==============")

    print(f"Run ID: {run_id}")

    print(f"M0 Parquet: {features_parquet}")

    print(f"M0 CSV: {features_csv}")

    print(f"Climatología mensual: {monthly_path}")

    print(f"QA: {feature_qa_path}")

    print(f"Metadata: {metadata_path}")

    print(f"Manifest: {manifest_path}")

    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
