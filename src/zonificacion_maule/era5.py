import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd

from zonificacion_maule.config import (
    ERA5_BANDS,
    ERA5_COLLECTION,
    ERA5_NATIVE_UNITS,
    ERA5_PILOT_END,
    ERA5_PILOT_START,
)
from zonificacion_maule.grid import (
    get_era5_projection,
    initialize_ee,
)

# ============================================================
# RUTAS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

GRID_PATH = ROOT / "data" / "processed" / "grid_era5.parquet"

RAW_DIR = ROOT / "data" / "raw" / "era5" / "pilot"

REPORTS_DIR = ROOT / "outputs" / "reports"

BITACORA_DIR = ROOT / "docs" / "bitacora"


# ============================================================
# INFORMACIÓN DE GIT
# ============================================================


def get_git_info():
    """
    Registra qué versión del código produjo el resultado.

    Esto permite asociar posteriormente un dataset o QA
    con el commit exacto utilizado para generarlo.
    """

    try:
        commit = subprocess.run(
            [
                "git",
                "rev-parse",
                "HEAD",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        branch = subprocess.run(
            [
                "git",
                "branch",
                "--show-current",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        # Ignoramos archivos nuevos no versionados como logs/resultados.
        # Sólo interesa saber si existen cambios en archivos ya versionados.
        dirty_output = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        dirty = bool(dirty_output)

        return {
            "commit": commit,
            "branch": branch,
            "dirty_tracked_files": dirty,
        }

    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
    ):
        return {
            "commit": None,
            "branch": None,
            "dirty_tracked_files": None,
        }


# ============================================================
# CARGAR GRILLA CANÓNICA
# ============================================================


def load_analysis_grid():
    """
    Carga la grilla generada en la Actividad 1.1 y conserva
    solamente las celdas seleccionadas para análisis.

    Con SUBDERE 2023 esperamos actualmente 302 celdas.
    """

    if not GRID_PATH.exists():
        raise FileNotFoundError(f"No existe la grilla: {GRID_PATH}")

    grid = gpd.read_parquet(GRID_PATH)

    required_columns = {
        "pixel_id",
        "longitude",
        "latitude",
        "is_analysis_cell",
    }

    missing_columns = required_columns.difference(grid.columns)

    if missing_columns:
        raise RuntimeError(
            f"Faltan columnas necesarias en la grilla: {sorted(missing_columns)}"
        )

    analysis_grid = grid[grid["is_analysis_cell"]].copy()

    if analysis_grid.empty:
        raise RuntimeError("La grilla de análisis está vacía")

    if not analysis_grid["pixel_id"].is_unique:
        raise RuntimeError("Existen pixel_id duplicados")

    return analysis_grid


# ============================================================
# CONVERTIR CENTROS DE CELDA A EARTH ENGINE
# ============================================================


def build_point_collection(grid):
    """
    Construye una FeatureCollection de Earth Engine usando
    el centro de cada celda ERA5-Land seleccionada.

    Cada punto conserva su pixel_id.
    """

    features = []

    for row in grid.itertuples():
        point = ee.Geometry.Point(
            [
                float(row.longitude),
                float(row.latitude),
            ]
        )

        feature = ee.Feature(
            point,
            {
                "pixel_id": row.pixel_id,
            },
        )

        features.append(feature)

    return ee.FeatureCollection(features)


# ============================================================
# VALIDAR COLECCIÓN ERA5-LAND
# ============================================================


def validate_collection():
    """
    Comprueba antes de descargar datos que:

    1. existen todas las imágenes diarias esperadas;
    2. las nueve bandas candidatas existen realmente.
    """

    collection = ee.ImageCollection(ERA5_COLLECTION).filterDate(
        ERA5_PILOT_START,
        ERA5_PILOT_END,
    )

    n_images = collection.size().getInfo()

    expected_days = len(
        pd.date_range(
            ERA5_PILOT_START,
            ERA5_PILOT_END,
            inclusive="left",
        )
    )

    if n_images != expected_days:
        raise RuntimeError(
            "Número inesperado de imágenes ERA5-Land. "
            f"Esperadas={expected_days}, "
            f"encontradas={n_images}"
        )

    first_image = ee.Image(collection.first())

    available_bands = first_image.bandNames().getInfo()

    missing_bands = [band for band in ERA5_BANDS if band not in available_bands]

    if missing_bands:
        raise RuntimeError(f"Faltan bandas ERA5-Land esperadas: {missing_bands}")

    return {
        "n_images": n_images,
        "expected_days": expected_days,
        "available_bands": available_bands,
    }


# ============================================================
# EXTRAER UN DÍA
# ============================================================


def extract_day(
    date,
    points,
    projection,
    expected_cells,
):
    """
    Extrae las bandas ERA5-Land para las 302 celdas de análisis
    correspondientes a un día.

    Los valores se consultan en los centros canónicos de las
    celdas utilizando la proyección nativa ERA5-Land.
    """

    date_text = date.strftime("%Y-%m-%d")

    next_date = (date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    day_collection = ee.ImageCollection(ERA5_COLLECTION).filterDate(
        date_text,
        next_date,
    )

    n_images = day_collection.size().getInfo()

    if n_images != 1:
        raise RuntimeError(
            f"{date_text}: se esperaba exactamente 1 imagen y se encontraron {n_images}"
        )

    image = ee.Image(day_collection.first()).select(ERA5_BANDS)

    sampled = image.reduceRegions(
        collection=points,
        reducer=ee.Reducer.first(),
        crs=projection["crs"],
        crsTransform=projection["transform"],
    )

    result = sampled.getInfo()

    features = result["features"]

    if len(features) != expected_cells:
        raise RuntimeError(
            f"{date_text}: esperadas {expected_cells} celdas, recibidas {len(features)}"
        )

    rows = []

    for feature in features:
        properties = feature["properties"]

        row = {
            "date": date_text,
            "pixel_id": properties["pixel_id"],
        }

        for band in ERA5_BANDS:
            row[band] = properties.get(band)

        rows.append(row)

    return rows


# ============================================================
# EXTRAER PILOTO COMPLETO
# ============================================================


def extract_pilot(
    grid,
    projection,
):
    """
    Extrae enero de 2024 completo.

    Con 302 celdas y 31 días esperamos:

        302 x 31 = 9362 filas
    """

    points = build_point_collection(grid)

    dates = pd.date_range(
        ERA5_PILOT_START,
        ERA5_PILOT_END,
        inclusive="left",
    )

    all_rows = []

    print()
    print("EXTRACCIÓN PILOTO ERA5-LAND")
    print("===========================")

    print(f"Celdas análisis: {len(grid)}")

    print(f"Días: {len(dates)}")

    print(f"Filas esperadas: {len(grid) * len(dates)}")

    print()

    for i, date in enumerate(
        dates,
        start=1,
    ):
        date_text = date.strftime("%Y-%m-%d")

        print(f"[{i:02d}/{len(dates)}] {date_text}")

        rows = extract_day(
            date=date,
            points=points,
            projection=projection,
            expected_cells=len(grid),
        )

        all_rows.extend(rows)

    data = pd.DataFrame(all_rows)

    data["date"] = pd.to_datetime(data["date"])

    return data


# ============================================================
# CONVERSIONES PARA QA
# ============================================================


def convert_for_qa(
    band,
    series,
):
    """
    Convierte temporalmente algunas variables a unidades más
    interpretables para inspeccionar sus rangos.

    Estas conversiones se utilizan aquí para QA.

    La evaporación potencial se conserva en unidad nativa hasta
    verificar formalmente su definición y convención de signo.
    """

    temperature_bands = {
        "temperature_2m",
        "temperature_2m_min",
        "temperature_2m_max",
        "dewpoint_temperature_2m",
    }

    if band in temperature_bands:
        return (
            series - 273.15,
            "degC",
        )

    if band == "total_precipitation_sum":
        return (
            series * 1000,
            "mm",
        )

    if band == "surface_net_solar_radiation_sum":
        return (
            series / 1_000_000,
            "MJ/m2/day",
        )

    if band in {
        "u_component_of_wind_10m",
        "v_component_of_wind_10m",
    }:
        return (
            series,
            "m/s",
        )

    return (
        series,
        ERA5_NATIVE_UNITS[band],
    )


# ============================================================
# QA POR BANDA
# ============================================================


def build_qa_table(
    data,
):
    """
    Genera una tabla resumen para cada banda.

    Incluye:
        número de valores;
        valores faltantes;
        valores negativos;
        mínimo;
        percentil 1;
        mediana;
        percentil 99;
        máximo;
        rangos en unidades interpretables.
    """

    rows = []

    for band in ERA5_BANDS:
        series = pd.to_numeric(
            data[band],
            errors="coerce",
        )

        interpreted, qa_unit = convert_for_qa(
            band,
            series,
        )

        rows.append(
            {
                "band": band,
                "native_unit": (ERA5_NATIVE_UNITS[band]),
                "n_values": len(series),
                "n_missing": int(series.isna().sum()),
                "missing_pct": round(
                    series.isna().mean() * 100,
                    4,
                ),
                "n_negative": int((series < 0).sum()),
                "native_min": (series.min()),
                "native_p01": (series.quantile(0.01)),
                "native_median": (series.median()),
                "native_p99": (series.quantile(0.99)),
                "native_max": (series.max()),
                "qa_unit": (qa_unit),
                "qa_min": (interpreted.min()),
                "qa_max": (interpreted.max()),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# QA ESTRUCTURAL
# ============================================================


def validate_pilot(
    data,
    grid,
    collection_info,
):
    """
    Comprueba la estructura del dataset piloto.

    Cada combinación:

        date + pixel_id

    debe aparecer exactamente una vez.
    """

    n_days = collection_info["expected_days"]

    expected_rows = len(grid) * n_days

    duplicates = int(
        data.duplicated(
            subset=[
                "date",
                "pixel_id",
            ]
        ).sum()
    )

    unique_dates = int(data["date"].nunique())

    unique_pixels = int(data["pixel_id"].nunique())

    if len(data) != expected_rows:
        raise RuntimeError(
            "Cantidad de filas incorrecta. "
            f"Esperadas={expected_rows}, "
            f"obtenidas={len(data)}"
        )

    if duplicates != 0:
        raise RuntimeError(f"Existen {duplicates} filas duplicadas por date + pixel_id")

    if unique_dates != n_days:
        raise RuntimeError(
            "Cantidad de fechas incorrecta. "
            f"Esperadas={n_days}, "
            f"obtenidas={unique_dates}"
        )

    if unique_pixels != len(grid):
        raise RuntimeError(
            "Cantidad de pixel_id incorrecta. "
            f"Esperados={len(grid)}, "
            f"obtenidos={unique_pixels}"
        )

    return {
        "expected_rows": (expected_rows),
        "actual_rows": len(data),
        "unique_dates": (unique_dates),
        "unique_pixels": (unique_pixels),
        "duplicates": (duplicates),
    }


# ============================================================
# BITÁCORA AUTOMÁTICA
# ============================================================


def write_markdown_report(
    metadata,
    qa,
):
    """
    Genera un resumen humano legible de la ejecución.

    No reemplaza el JSON ni el CSV.
    Sirve como bitácora rápida de la actividad.
    """

    BITACORA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = BITACORA_DIR / "act_1_2_era5_pilot.md"

    validation = metadata["validation"]

    git_info = metadata["git"]

    lines = [
        "# Actividad 1.2: Piloto ERA5-Land",
        "",
        "## Ejecución",
        "",
        f"- Fecha UTC: {metadata['run_utc']}",
        (
            "- Periodo: "
            f"{metadata['start_date']} "
            "a "
            f"{metadata['end_date_exclusive']} "
            "(fecha final exclusiva)"
        ),
        (f"- Colección: `{metadata['collection']}`"),
        (f"- Celdas de análisis: {metadata['n_cells']}"),
        (f"- Imágenes diarias: {metadata['n_images']}"),
        (f"- Filas esperadas: {validation['expected_rows']}"),
        (f"- Filas obtenidas: {validation['actual_rows']}"),
        (f"- Duplicados date + pixel_id: {validation['duplicates']}"),
        "",
        "## Reproducibilidad",
        "",
        (f"- Branch: `{git_info['branch']}`"),
        (f"- Commit: `{git_info['commit']}`"),
        (f"- Archivos versionados modificados: `{git_info['dirty_tracked_files']}`"),
        "",
        "## Bandas",
        "",
    ]

    for band in ERA5_BANDS:
        lines.append(f"- `{band}` ({ERA5_NATIVE_UNITS[band]})")

    lines.extend(
        [
            "",
            "## QA por banda",
            "",
            "```text",
            qa.to_string(index=False),
            "```",
            "",
            "## Interpretación pendiente",
            "",
            (
                "Revisar rangos físicos, valores faltantes, "
                "signos y unidades antes de escalar la "
                "extracción a un año completo."
            ),
            "",
        ]
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return path


# ============================================================
# GUARDAR OUTPUTS
# ============================================================


def save_outputs(
    data,
    qa,
    metadata,
):
    """
    Guarda:

        datos crudos del piloto;
        tabla QA;
        metadata;
        bitácora Markdown.
    """

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_path = RAW_DIR / "era5_pilot_2024_01.parquet"

    qa_path = REPORTS_DIR / "act_1_2_era5_pilot_qa.csv"

    metadata_path = REPORTS_DIR / "act_1_2_era5_pilot_metadata.json"

    data.to_parquet(
        raw_path,
        index=False,
    )

    qa.to_csv(
        qa_path,
        index=False,
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    bitacora_path = write_markdown_report(
        metadata,
        qa,
    )

    return {
        "raw": raw_path,
        "qa": qa_path,
        "metadata": metadata_path,
        "bitacora": bitacora_path,
    }


# ============================================================
# MAIN
# ============================================================


def main():
    """
    Actividad 1.2.

    Piloto ERA5-Land para enero de 2024.
    """

    initialize_ee()

    print()
    print("ACTIVIDAD 1.2")
    print("Piloto ERA5-Land")
    print("================")

    # --------------------------------------------------------
    # Grilla
    # --------------------------------------------------------

    grid = load_analysis_grid()

    # --------------------------------------------------------
    # Proyección ERA5
    # --------------------------------------------------------

    projection = get_era5_projection()

    # --------------------------------------------------------
    # Contrato de colección
    # --------------------------------------------------------

    collection_info = validate_collection()

    print()
    print("CONTRATO DE DATOS")
    print("=================")

    print(f"Colección: {ERA5_COLLECTION}")

    print(f"Periodo: {ERA5_PILOT_START} a {ERA5_PILOT_END} (fin exclusivo)")

    print(f"Imágenes: {collection_info['n_images']}")

    print(f"Celdas: {len(grid)}")

    print()
    print("Bandas:")

    for band in ERA5_BANDS:
        print(f"  {band} [{ERA5_NATIVE_UNITS[band]}]")

    # --------------------------------------------------------
    # Extracción
    # --------------------------------------------------------

    data = extract_pilot(
        grid=grid,
        projection=projection,
    )

    # --------------------------------------------------------
    # QA estructural
    # --------------------------------------------------------

    validation = validate_pilot(
        data=data,
        grid=grid,
        collection_info=collection_info,
    )

    # --------------------------------------------------------
    # QA por banda
    # --------------------------------------------------------

    qa = build_qa_table(data)

    # --------------------------------------------------------
    # Git
    # --------------------------------------------------------

    git_info = get_git_info()

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = {
        "activity": "1.2",
        "experiment": ("ERA5-Land pilot January 2024"),
        "run_utc": (datetime.now(UTC).isoformat()),
        "collection": (ERA5_COLLECTION),
        "start_date": (ERA5_PILOT_START),
        "end_date_exclusive": (ERA5_PILOT_END),
        "bands": (ERA5_BANDS),
        "native_units": (ERA5_NATIVE_UNITS),
        "grid_file": str(GRID_PATH.relative_to(ROOT)),
        "n_cells": len(grid),
        "n_images": int(collection_info["n_images"]),
        "sampling_method": (
            "ERA5 values sampled at canonical "
            "ERA5 cell centers using native CRS "
            "and affine transform"
        ),
        "validation": (validation),
        "git": (git_info),
    }

    # --------------------------------------------------------
    # Guardar
    # --------------------------------------------------------

    paths = save_outputs(
        data=data,
        qa=qa,
        metadata=metadata,
    )

    # --------------------------------------------------------
    # Mostrar QA
    # --------------------------------------------------------

    print()
    print("QA ESTRUCTURAL")
    print("=============")

    for key, value in validation.items():
        print(f"{key}: {value}")

    print()
    print("QA POR BANDA")
    print("============")

    print(qa.to_string(index=False))

    print()
    print("ARCHIVOS GENERADOS")
    print("==================")

    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
