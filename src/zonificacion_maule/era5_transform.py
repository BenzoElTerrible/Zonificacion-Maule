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
from zonificacion_maule.era5_domain import build_climate_domain

# ============================================================
# RUTAS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

ACT13_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe1" / "act_1_3"
)


def resolve_source_run():
    metadata_files = list(
        ACT13_RUNS_ROOT.glob("*/metadata.json")
    )

    if not metadata_files:
        raise FileNotFoundError(
            "No existen runs de la Actividad 1.3"
        )

    metadata_path = max(
        metadata_files,
        key=lambda path: path.stat().st_mtime,
    )

    with open(metadata_path, encoding="utf-8") as file:
        metadata = json.load(file)

    source_run_id = metadata["run_id"]
    raw_path = ROOT / metadata["baseline_file"]

    if not raw_path.exists():
        raise FileNotFoundError(
            f"No existe baseline de Act. 1.3: {raw_path}"
        )

    return source_run_id, raw_path


SOURCE_RUN_ID, RAW_PATH = resolve_source_run()


PROCESSED_ROOT = ROOT / "data" / "processed" / "era5" / "act_1_4"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe1" / "act_1_4"


# ============================================================
# CONTRATO DE ENTRADA
# ============================================================

RAW_REQUIRED_COLUMNS = [
    "date",
    "pixel_id",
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
# CARGA Y QA ESTRUCTURAL
# ============================================================


def load_raw():
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"No existe el baseline ERA5-Land esperado: {RAW_PATH}")

    print()
    print("CARGANDO ERA5-LAND RAW")
    print("======================")

    print(RAW_PATH)

    data = pd.read_parquet(RAW_PATH)

    missing_columns = set(RAW_REQUIRED_COLUMNS) - set(data.columns)

    if missing_columns:
        raise RuntimeError(f"Faltan columnas requeridas: {sorted(missing_columns)}")

    data = data[RAW_REQUIRED_COLUMNS].copy()

    data["date"] = pd.to_datetime(data["date"])

    return data


def validate_raw_structure(
    data,
    expected_pixels,
):
    expected_dates = pd.date_range(
        f"{ERA5_BASELINE_START_YEAR}-01-01",
        f"{ERA5_BASELINE_END_YEAR + 1}-01-01",
        inclusive="left",
    )

    expected_days = len(expected_dates)

    expected_rows = expected_days * expected_pixels

    actual_rows = len(data)

    unique_dates = int(data["date"].nunique())

    unique_pixels = int(data["pixel_id"].nunique())

    duplicates = int(
        data.duplicated(
            subset=[
                "date",
                "pixel_id",
            ]
        ).sum()
    )

    missing_values = int(data[RAW_REQUIRED_COLUMNS[2:]].isna().sum().sum())

    if actual_rows != expected_rows:
        raise RuntimeError(
            "Cantidad incorrecta de filas. "
            f"Esperadas={expected_rows}, "
            f"obtenidas={actual_rows}"
        )

    if unique_dates != expected_days:
        raise RuntimeError(
            "Cantidad incorrecta de fechas. "
            f"Esperadas={expected_days}, "
            f"obtenidas={unique_dates}"
        )

    if unique_pixels != expected_pixels:
        raise RuntimeError(
            "Cantidad incorrecta de pixel_id. "
            f"Esperados={expected_pixels}, "
            f"obtenidos={unique_pixels}"
        )

    if duplicates != 0:
        raise RuntimeError(f"Se detectaron {duplicates} duplicados")

    if missing_values != 0:
        raise RuntimeError(
            f"El dataset RAW contiene valores faltantes: {missing_values}"
        )

    return {
        "expected_days": int(expected_days),
        "unique_dates": int(unique_dates),
        "expected_pixels": int(expected_pixels),
        "unique_pixels": int(unique_pixels),
        "expected_rows": int(expected_rows),
        "actual_rows": int(actual_rows),
        "duplicates": int(duplicates),
        "missing_values": int(missing_values),
    }


# ============================================================
# TRANSFORMACIONES FÍSICAS
# ============================================================


def saturation_vapor_pressure_kpa(
    temperature_c,
):
    """
    Presión de vapor de saturación aproximada en kPa.

    Se utiliza T diaria media para es(T) y Td diaria media
    para estimar la presión de vapor real.

    El VPD resultante es un descriptor derivado de los
    promedios diarios y no equivale necesariamente al promedio
    de VPD calculado a resolución horaria.
    """

    return 0.6108 * np.exp((17.27 * temperature_c) / (temperature_c + 237.3))


def transform_data(data):
    """
    Convierte unidades físicas y crea descriptores diarios.

    potential_evaporation_sum se convierte de m a mm/día.
    Se conserva el signo original ECMWF para no alterar
    artificialmente el significado físico del flujo.
    """

    processed = pd.DataFrame(
        {
            "date": data["date"],
            "pixel_id": data["pixel_id"],
        }
    )

    # --------------------------------------------------------
    # Temperatura: K -> °C
    # --------------------------------------------------------

    processed["temperature_mean_c"] = data["temperature_2m"] - 273.15

    processed["temperature_min_c"] = data["temperature_2m_min"] - 273.15

    processed["temperature_max_c"] = data["temperature_2m_max"] - 273.15

    processed["dewpoint_mean_c"] = data["dewpoint_temperature_2m"] - 273.15

    # --------------------------------------------------------
    # Precipitación: m -> mm/día
    # --------------------------------------------------------

    precip_mm_raw = data["total_precipitation_sum"] * 1000.0

    negative_precip = precip_mm_raw < 0

    precip_negative_count = int(negative_precip.sum())

    precip_negative_min_mm = (
        float(precip_mm_raw[negative_precip].min()) if precip_negative_count else 0.0
    )

    # La precipitación negativa no tiene significado físico.
    # Earth Engine documenta pequeños valores negativos en
    # bandas acumuladas producto del empaquetado GRIB.
    #
    # El RAW permanece intacto. Sólo la variable procesada
    # utilizada posteriormente se restringe a >= 0.
    processed["precipitation_mm_day"] = precip_mm_raw.clip(lower=0.0)

    # --------------------------------------------------------
    # Radiación: J/m² -> MJ/m²/día
    # --------------------------------------------------------

    processed["net_solar_radiation_mj_m2_day"] = (
        data["surface_net_solar_radiation_sum"] / 1_000_000.0
    )

    # --------------------------------------------------------
    # Evaporación potencial: m -> mm/día
    # Se conserva la convención de signo ECMWF.
    # --------------------------------------------------------

    processed["potential_evaporation_ecmwf_mm_day"] = (
        data["potential_evaporation_sum"] * 1000.0
    )

    # --------------------------------------------------------
    # Componentes de viento
    # --------------------------------------------------------

    processed["u10_mean_m_s"] = data["u_component_of_wind_10m"]

    processed["v10_mean_m_s"] = data["v_component_of_wind_10m"]

    # Magnitud del vector formado por los componentes diarios
    # medios. No equivale al promedio horario de la rapidez.
    processed["wind_mean_vector_m_s"] = np.sqrt(
        processed["u10_mean_m_s"] ** 2 + processed["v10_mean_m_s"] ** 2
    )

    # --------------------------------------------------------
    # Depresión del punto de rocío
    # --------------------------------------------------------

    processed["dewpoint_depression_c"] = (
        processed["temperature_mean_c"] - processed["dewpoint_mean_c"]
    )

    # --------------------------------------------------------
    # VPD aproximado desde T y Td diarios medios
    # --------------------------------------------------------

    es_kpa = saturation_vapor_pressure_kpa(processed["temperature_mean_c"])

    ea_kpa = saturation_vapor_pressure_kpa(processed["dewpoint_mean_c"])

    vpd_raw = es_kpa - ea_kpa

    vpd_negative_count = int((vpd_raw < 0).sum())

    vpd_raw_min = float(vpd_raw.min())

    processed["vpd_from_daily_mean_kpa"] = vpd_raw.clip(lower=0.0)

    correction_summary = {
        "precipitation": {
            "negative_values_raw": (precip_negative_count),
            "minimum_negative_mm": (precip_negative_min_mm),
            "processing": (
                "Negative precipitation values "
                "set to 0 only in processed data; "
                "RAW remains unchanged."
            ),
        },
        "vpd": {
            "negative_values_before_clip": (vpd_negative_count),
            "minimum_raw_kpa": (vpd_raw_min),
            "processing": ("Negative derived VPD values set to 0 in processed data."),
        },
        "potential_evaporation_sum": {
            "included_in_raw": True,
            "included_in_processed": True,
            "processed_column": (
                "potential_evaporation_ecmwf_mm_day"
            ),
            "unit_conversion": "m -> mm/day",
            "sign_convention": (
                "ECMWF sign preserved; evaporation toward "
                "the atmosphere is typically negative."
            ),
        },
    }

    return (
        processed,
        correction_summary,
    )


# ============================================================
# QA FÍSICO
# ============================================================


def build_physical_qa(
    processed,
):
    temp_min = processed["temperature_min_c"]

    temp_mean = processed["temperature_mean_c"]

    temp_max = processed["temperature_max_c"]

    dewpoint = processed["dewpoint_mean_c"]

    temp_order_violations = int(((temp_min > temp_mean) | (temp_mean > temp_max)).sum())

    dewpoint_above_temperature = int((dewpoint > temp_mean).sum())

    negative_radiation = int((processed["net_solar_radiation_mj_m2_day"] < 0).sum())

    negative_processed_precip = int((processed["precipitation_mm_day"] < 0).sum())

    negative_processed_vpd = int((processed["vpd_from_daily_mean_kpa"] < 0).sum())

    missing_values = int(processed.isna().sum().sum())

    duplicates = int(
        processed.duplicated(
            subset=[
                "date",
                "pixel_id",
            ]
        ).sum()
    )

    return {
        "rows": len(processed),
        "unique_dates": int(processed["date"].nunique()),
        "unique_pixels": int(processed["pixel_id"].nunique()),
        "duplicates": (duplicates),
        "missing_values": (missing_values),
        "temperature_order_violations": (temp_order_violations),
        "dewpoint_above_temperature_count": (dewpoint_above_temperature),
        "negative_radiation_count": (negative_radiation),
        "negative_processed_precip_count": (negative_processed_precip),
        "negative_processed_vpd_count": (negative_processed_vpd),
    }


def build_variable_qa(
    processed,
):
    numeric_columns = [
        column
        for column in processed.columns
        if column
        not in {
            "date",
            "pixel_id",
        }
    ]

    rows = []

    for column in numeric_columns:
        values = pd.to_numeric(
            processed[column],
            errors="coerce",
        )

        rows.append(
            {
                "variable": column,
                "n": int(values.notna().sum()),
                "missing": int(values.isna().sum()),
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
    structural_qa,
    physical_qa,
    correction_summary,
    status,
):
    lines = [
        "# OE1 - Actividad 1.4",
        "",
        "# Transformaciones físicas y QA ERA5-Land",
        "",
        f"Run: `{run_id}`",
        "",
        "## Fuente",
        "",
        f"- Run A1.3: `{SOURCE_RUN_ID}`",
        (f"- Periodo: {ERA5_BASELINE_START_YEAR}-{ERA5_BASELINE_END_YEAR}"),
        "",
        "## Código",
        "",
        f"- Branch: `{git_info['branch']}`",
        f"- Commit: `{git_info['commit']}`",
        "",
        "## QA estructural",
        "",
        (f"- Fechas: {structural_qa['unique_dates']}"),
        (f"- Celdas: {structural_qa['unique_pixels']}"),
        (f"- Filas: {structural_qa['actual_rows']}"),
        (f"- Duplicados: {structural_qa['duplicates']}"),
        (f"- Valores faltantes RAW: {structural_qa['missing_values']}"),
        "",
        "## Transformaciones",
        "",
        "- Temperaturas: K -> °C.",
        "- Precipitación: m -> mm/día.",
        ("- Radiación solar neta: J/m² -> MJ/m²/día."),
        (
            "- Viento: componentes u/v conservados "
            "y magnitud del vector diario medio derivada."
        ),
        (
            "- Humedad: depresión del punto de rocío "
            "y VPD aproximado desde T y Td diarios medios."
        ),
        "",
        "## Precipitación negativa",
        "",
        (
            "- Valores negativos detectados en RAW: "
            f"{correction_summary['precipitation']['negative_values_raw']}"
        ),
        (
            "- Mínimo negativo RAW en mm: "
            f"{correction_summary['precipitation']['minimum_negative_mm']}"
        ),
        "",
        (
            "Los valores negativos de precipitación se "
            "establecieron en cero únicamente en el dataset "
            "procesado. El dataset RAW permanece intacto."
        ),
        "",
        "## potential_evaporation_sum",
        "",
        (
            "`potential_evaporation_sum` se conserva "
            "en el dataset RAW pero se excluye del "
            "dataset procesado destinado al escenario M0."
        ),
        "",
        (
            "La variable permanece bajo revisión respecto "
            "de su definición física y convención de signo."
        ),
        "",
        "## QA físico",
        "",
        (
            "- Violaciones Tmin <= Tmedia <= Tmax: "
            f"{physical_qa['temperature_order_violations']}"
        ),
        (f"- Td > Tmedia: {physical_qa['dewpoint_above_temperature_count']}"),
        (f"- Radiación neta solar negativa: {physical_qa['negative_radiation_count']}"),
        (
            "- Precipitación procesada negativa: "
            f"{physical_qa['negative_processed_precip_count']}"
        ),
        (f"- VPD procesado negativo: {physical_qa['negative_processed_vpd_count']}"),
        (f"- Valores faltantes procesados: {physical_qa['missing_values']}"),
        "",
        f"## Estado: **{status}**",
        "",
        "## Nota metodológica",
        "",
        (
            "La magnitud de viento derivada corresponde a "
            "sqrt(u_bar² + v_bar²), es decir, la magnitud "
            "del vector construido a partir de los componentes "
            "diarios medios. No corresponde necesariamente al "
            "promedio diario de la rapidez horaria."
        ),
        "",
        (
            "El VPD se deriva a partir de T y Td diarios "
            "medios y debe interpretarse como un descriptor "
            "diario aproximado, no como un promedio del VPD "
            "calculado a resolución horaria."
        ),
        "",
    ]

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# MAIN
# ============================================================


def main():
    print()
    print("OE1 - ACTIVIDAD 1.4")
    print("TRANSFORMACIONES FÍSICAS + QA")
    print("==============================")

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = (
        "era5_transform_"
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

    (
        _canonical_grid,
        era5_grid,
        domain_summary,
    ) = build_climate_domain()

    raw = load_raw()

    print()
    print("QA ESTRUCTURAL RAW")
    print("==================")

    structural_qa = validate_raw_structure(
        data=raw,
        expected_pixels=len(era5_grid),
    )

    for key, value in structural_qa.items():
        print(f"{key}: {value}")

    print()
    print("TRANSFORMANDO")
    print("=============")

    (
        processed,
        correction_summary,
    ) = transform_data(raw)

    # Liberar referencia al DataFrame RAW antes de QA
    # para reducir uso de memoria.
    del raw

    print()
    print("QA FÍSICO")
    print("=========")

    physical_qa = build_physical_qa(processed)

    for key, value in physical_qa.items():
        print(f"{key}: {value}")

    print()
    print("CORRECCIONES / DECISIONES")
    print("========================")

    print(
        "Precipitación RAW negativa: "
        f"{correction_summary['precipitation']['negative_values_raw']}"
    )

    print(
        "Precipitación mínima RAW [mm]: "
        f"{correction_summary['precipitation']['minimum_negative_mm']}"
    )

    print(
        "VPD negativo previo a clip: "
        f"{correction_summary['vpd']['negative_values_before_clip']}"
    )

    print(
        "PEV incluida en dataset procesado: "
        f"{correction_summary['potential_evaporation_sum']['included_in_processed']}"
    )

    variable_qa = build_variable_qa(processed)

    # --------------------------------------------------------
    # Criterios de PASS
    # --------------------------------------------------------

    critical_failures = (
        physical_qa["duplicates"] > 0
        or physical_qa["missing_values"] > 0
        or physical_qa["temperature_order_violations"] > 0
        or physical_qa["negative_processed_precip_count"] > 0
        or physical_qa["negative_processed_vpd_count"] > 0
    )

    status = "REVIEW_REQUIRED" if critical_failures else "PASS"

    # --------------------------------------------------------
    # Guardar
    # --------------------------------------------------------

    processed_path = processed_run_dir / "era5_daily_1991_2020_processed.parquet"

    variable_qa_path = run_dir / "variable_qa.csv"

    metadata_path = run_dir / "metadata.json"

    manifest_path = run_dir / "manifest.json"

    report_path = run_dir / "report.md"

    print()
    print("GUARDANDO DATASET PROCESADO")
    print("===========================")

    processed.to_parquet(
        processed_path,
        index=False,
    )

    variable_qa.to_csv(
        variable_qa_path,
        index=False,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE1",
        "activity": "1.4",
        "experiment": ("ERA5-Land physical transformations and meteorological QA"),
        "created_utc": (datetime.now(UTC).isoformat()),
        "source_run": (SOURCE_RUN_ID),
        "source_file": (relative_path(RAW_PATH)),
        "period": {
            "start_year": (ERA5_BASELINE_START_YEAR),
            "end_year": (ERA5_BASELINE_END_YEAR),
        },
        "domain": (domain_summary),
        "structural_qa": (structural_qa),
        "physical_qa": (physical_qa),
        "corrections": (correction_summary),
        "excluded_from_processed": [],
        "status": (status),
        "git": (git_info),
        "processed_file": (relative_path(processed_path)),
    }

    write_json(
        metadata_path,
        metadata,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE1",
        "activity": "1.4",
        "title": ("ERA5-Land physical transformations 1991-2020"),
        "status": status,
        "git_commit": (git_info["commit"]),
        "git_branch": (git_info["branch"]),
        "source_run": (SOURCE_RUN_ID),
        "artifacts": {
            "processed_data": (relative_path(processed_path)),
            "variable_qa": (relative_path(variable_qa_path)),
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
        structural_qa=structural_qa,
        physical_qa=physical_qa,
        correction_summary=correction_summary,
        status=status,
    )

    print()
    print("QA POR VARIABLE")
    print("===============")

    print(variable_qa.to_string(index=False))

    print()
    print("RESULTADO")
    print("=========")

    print(f"Estado: {status}")

    print()
    print("RUN REGISTRADO")
    print("==============")

    print(f"Run ID: {run_id}")

    print(f"Datos procesados: {processed_path}")

    print(f"QA variables: {variable_qa_path}")

    print(f"Metadata: {metadata_path}")

    print(f"Manifest: {manifest_path}")

    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
