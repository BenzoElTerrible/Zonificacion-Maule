import json
from datetime import UTC, datetime
from pathlib import Path

import ee
import numpy as np
import pandas as pd

from zonificacion_maule.config import (
    COPERNICUS_DEM_BAND,
    COPERNICUS_DEM_COLLECTION,
    COPERNICUS_WATER_BAND,
    NASADEM_ELEVATION_BAND,
    NASADEM_IMAGE,
    NASADEM_WATER_BAND,
    TOPOGRAPHY_FEATURE_COLUMNS,
    TOPOGRAPHY_SCALE_M,
    TPI_RADIUS_M,
)
from zonificacion_maule.era5 import get_git_info
from zonificacion_maule.era5_year import build_era5_domain
from zonificacion_maule.grid import initialize_ee

# ============================================================
# RUTAS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PROCESSED_ROOT = ROOT / "data" / "processed" / "topography" / "act_1_6"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe1" / "act_1_6"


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
# DOMINIO ESPACIAL
# ============================================================


def load_topography_domain():
    """
    Reutiliza el dominio climático validado en la Actividad 1.2.

    El dominio debe contener exactamente las mismas 300 celdas
    utilizadas por M0.
    """

    (
        canonical_grid,
        era5_grid,
        domain_summary,
    ) = build_era5_domain()

    if len(era5_grid) != 300:
        raise RuntimeError(
            "Se esperaban exactamente 300 celdas del dominio climático, "
            f"pero se encontraron {len(era5_grid)}"
        )

    if not era5_grid["pixel_id"].is_unique:
        raise RuntimeError("El dominio topográfico contiene pixel_id duplicados")

    if era5_grid.crs is None:
        raise RuntimeError("La grilla ERA5-Land no posee CRS")

    era5_grid = era5_grid.to_crs("EPSG:4326")

    return (
        canonical_grid,
        era5_grid,
        domain_summary,
    )


def build_polygon_collection(grid):
    """
    Convierte las geometrías completas ERA5-Land a una
    FeatureCollection de Earth Engine.
    """

    features = []

    for row in grid.itertuples():
        geometry = ee.Geometry(row.geometry.__geo_interface__)

        feature = ee.Feature(
            geometry,
            {
                "pixel_id": str(row.pixel_id),
            },
        )

        features.append(feature)

    return ee.FeatureCollection(features)


# ============================================================
# DEM
# ============================================================


def load_copernicus_dem():
    """
    Carga Copernicus GLO-30 2024_1.

    La colección se mosaica y se restaura explícitamente una
    proyección nativa antes de calcular derivados del terreno.

    Se excluyen píxeles clasificados como agua mediante WBM.
    """

    collection = ee.ImageCollection(COPERNICUS_DEM_COLLECTION)

    first = ee.Image(collection.first())

    native_projection = first.select(COPERNICUS_DEM_BAND).projection()

    mosaic = (
        collection.select(
            [
                COPERNICUS_DEM_BAND,
                COPERNICUS_WATER_BAND,
            ]
        )
        .mosaic()
        .setDefaultProjection(native_projection)
    )

    land_mask = mosaic.select(COPERNICUS_WATER_BAND).eq(0)

    elevation = (
        mosaic.select(COPERNICUS_DEM_BAND).rename("elevation").updateMask(land_mask)
    )

    projection_info = native_projection.getInfo()

    return (
        elevation,
        projection_info,
    )


def load_nasadem():
    """
    Carga NASADEM y conserva únicamente píxeles clasificados
    como tierra mediante la banda swb.
    """

    dataset = ee.Image(NASADEM_IMAGE)

    land_mask = dataset.select(NASADEM_WATER_BAND).eq(0)

    elevation = (
        dataset.select(NASADEM_ELEVATION_BAND).rename("elevation").updateMask(land_mask)
    )

    projection_info = elevation.projection().getInfo()

    return (
        elevation,
        projection_info,
    )


# ============================================================
# DERIVADOS TOPOGRÁFICOS
# ============================================================


def build_topographic_stack(elevation):
    """
    Construye las capas necesarias para los cinco descriptores
    topográficos candidatos.

    elevation:
        elevación en metros.

    slope:
        pendiente en grados.

    tpi_abs:
        valor absoluto de TPI calculado como diferencia entre
        elevación local y elevación media en un radio de 500 m.
    """

    elevation = elevation.rename("elevation")

    slope = ee.Terrain.slope(elevation).rename("slope")

    neighborhood_mean = elevation.focalMean(
        radius=TPI_RADIUS_M,
        kernelType="circle",
        units="meters",
    )

    tpi_abs = elevation.subtract(neighborhood_mean).abs().rename("tpi_abs")

    return elevation.addBands(slope).addBands(tpi_abs)


# ============================================================
# REDUCCIÓN ZONAL
# ============================================================


def build_reducer():
    """
    Calcula en una única reducción:
    media, desviación estándar, percentiles 10 y 90 y número
    de píxeles válidos para cada banda.
    """

    reducer = (
        ee.Reducer.mean()
        .combine(
            reducer2=ee.Reducer.stdDev(),
            sharedInputs=True,
        )
        .combine(
            reducer2=ee.Reducer.percentile([10, 90]),
            sharedInputs=True,
        )
        .combine(
            reducer2=ee.Reducer.count(),
            sharedInputs=True,
        )
    )

    return reducer


def reduce_topography(
    stack,
    polygons,
):
    """
    Resume las capas topográficas sobre cada celda ERA5-Land.

    Se especifica explícitamente la escala de 30 m.
    """

    reduced = stack.reduceRegions(
        collection=polygons,
        reducer=build_reducer(),
        scale=TOPOGRAPHY_SCALE_M,
        tileScale=4,
    )

    data = ee.data.computeFeatures(
        {
            "expression": reduced,
            "fileFormat": "PANDAS_DATAFRAME",
        }
    )

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    return data


# ============================================================
# NORMALIZACIÓN DE RESULTADOS
# ============================================================


def normalize_topography(
    raw,
    grid,
    source_name,
):
    """
    Convierte los nombres producidos por Earth Engine a los
    nombres científicos utilizados por M1.
    """

    required = {
        "pixel_id",
        "elevation_mean",
        "elevation_stdDev",
        "elevation_p10",
        "elevation_p90",
        "elevation_count",
        "slope_mean",
        "tpi_abs_mean",
    }

    missing = required.difference(raw.columns)

    if missing:
        raise RuntimeError(
            f"{source_name}: faltan columnas de reducción: {sorted(missing)}"
        )

    result = raw[
        [
            "pixel_id",
            "elevation_mean",
            "elevation_stdDev",
            "elevation_p10",
            "elevation_p90",
            "elevation_count",
            "slope_mean",
            "tpi_abs_mean",
        ]
    ].copy()

    result = result.rename(
        columns={
            "elevation_mean": "elevation_mean_m",
            "elevation_stdDev": "elevation_sd_m",
            "elevation_p10": "elevation_p10_m",
            "elevation_p90": "elevation_p90_m",
            "elevation_count": "valid_elevation_pixel_count",
            "slope_mean": "slope_mean_deg",
            "tpi_abs_mean": "tpi500_abs_mean_m",
        }
    )

    result["relief_p90_p10_m"] = result["elevation_p90_m"] - result["elevation_p10_m"]

    spatial_columns = [
        "pixel_id",
        "longitude",
        "latitude",
        "coverage_fraction",
        "is_boundary",
    ]

    available_spatial_columns = [
        column for column in spatial_columns if column in grid.columns
    ]

    spatial = grid[available_spatial_columns].copy()

    result = spatial.merge(
        result,
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    result["dem_source"] = source_name

    return result


# ============================================================
# QA
# ============================================================


def validate_topography(
    data,
    expected_ids,
    source_name,
):
    expected_ids = set(expected_ids)
    actual_ids = set(data["pixel_id"])

    if len(data) != 300:
        raise RuntimeError(
            f"{source_name}: se esperaban 300 filas y se obtuvieron {len(data)}"
        )

    if not data["pixel_id"].is_unique:
        raise RuntimeError(f"{source_name}: existen pixel_id duplicados")

    if actual_ids != expected_ids:
        missing_ids = sorted(expected_ids - actual_ids)

        unexpected_ids = sorted(actual_ids - expected_ids)

        raise RuntimeError(
            f"{source_name}: dominio espacial inconsistente. "
            f"Faltantes={missing_ids}; "
            f"inesperados={unexpected_ids}"
        )

    numeric_columns = [
        "elevation_mean_m",
        "elevation_sd_m",
        "elevation_p10_m",
        "elevation_p90_m",
        "relief_p90_p10_m",
        "slope_mean_deg",
        "tpi500_abs_mean_m",
        "valid_elevation_pixel_count",
    ]

    missing_values = int(data[numeric_columns].isna().sum().sum())

    if missing_values != 0:
        raise RuntimeError(
            f"{source_name}: se detectaron {missing_values} valores faltantes"
        )

    infinite_values = int(np.isinf(data[numeric_columns].to_numpy(dtype=float)).sum())

    if infinite_values != 0:
        raise RuntimeError(
            f"{source_name}: se detectaron {infinite_values} valores infinitos"
        )

    if (data["elevation_sd_m"] < 0).any():
        raise RuntimeError(f"{source_name}: desviación estándar negativa")

    if (data["elevation_p90_m"] < data["elevation_p10_m"]).any():
        raise RuntimeError(f"{source_name}: existen celdas con P90 < P10")

    if (data["relief_p90_p10_m"] < 0).any():
        raise RuntimeError(f"{source_name}: relieve P90-P10 negativo")

    if ((data["slope_mean_deg"] < 0) | (data["slope_mean_deg"] >= 90)).any():
        raise RuntimeError(f"{source_name}: pendiente media fuera de rango")

    if (data["tpi500_abs_mean_m"] < 0).any():
        raise RuntimeError(f"{source_name}: TPI absoluto medio negativo")

    if (data["valid_elevation_pixel_count"] <= 0).any():
        raise RuntimeError(f"{source_name}: celdas sin píxeles DEM válidos")

    qa = {
        "source": source_name,
        "rows": len(data),
        "unique_pixel_ids": int(data["pixel_id"].nunique()),
        "missing_values": missing_values,
        "infinite_values": infinite_values,
        "min_valid_pixel_count": int(data["valid_elevation_pixel_count"].min()),
        "max_valid_pixel_count": int(data["valid_elevation_pixel_count"].max()),
        "elevation_min_mean_m": float(data["elevation_mean_m"].min()),
        "elevation_max_mean_m": float(data["elevation_mean_m"].max()),
        "slope_min_mean_deg": float(data["slope_mean_deg"].min()),
        "slope_max_mean_deg": float(data["slope_mean_deg"].max()),
        "status": "PASS",
    }

    return qa


# ============================================================
# COMPARACIÓN DE FUENTES
# ============================================================


def compare_sources(
    copernicus,
    nasadem,
):
    columns = list(TOPOGRAPHY_FEATURE_COLUMNS)

    left = copernicus[["pixel_id", *columns]].copy()

    right = nasadem[["pixel_id", *columns]].copy()

    paired = left.merge(
        right,
        on="pixel_id",
        how="inner",
        suffixes=(
            "_copernicus",
            "_nasadem",
        ),
        validate="one_to_one",
    )

    if len(paired) != 300:
        raise RuntimeError("La comparación DEM no contiene las 300 celdas")

    rows = []

    for feature in columns:
        cop = paired[f"{feature}_copernicus"].astype(float)

        nasa = paired[f"{feature}_nasadem"].astype(float)

        difference = cop - nasa

        pearson = cop.corr(
            nasa,
            method="pearson",
        )

        spearman = cop.corr(
            nasa,
            method="spearman",
        )

        mae = np.mean(np.abs(difference))

        rmse = np.sqrt(np.mean(np.square(difference)))

        rows.append(
            {
                "feature": feature,
                "pearson_r": float(pearson),
                "spearman_rho": float(spearman),
                "mean_difference_copernicus_minus_nasadem": float(difference.mean()),
                "mae": float(mae),
                "rmse": float(rmse),
            }
        )

    return (
        pd.DataFrame(rows),
        paired,
    )


# ============================================================
# REPORTE
# ============================================================


def write_report(
    path,
    run_id,
    git_info,
    domain_summary,
    copernicus_qa,
    nasadem_qa,
    comparison,
):
    lines = [
        "# OE1 - Actividad 1.6",
        "",
        "## Caracterización topográfica y evaluación de fuente DEM",
        "",
        f"- Run ID: `{run_id}`",
        f"- Commit: `{git_info['commit']}`",
        f"- Branch: `{git_info['branch']}`",
        "",
        "## Dominio",
        "",
        f"- Celdas climáticas: {domain_summary['era5_cells']}",
        f"- Componentes Rook: {domain_summary['rook_components']}",
        f"- Islas Rook: {domain_summary['rook_islands']}",
        "",
        (
            "Se utilizaron las mismas celdas ERA5-Land completas del dominio "
            "climático M0. Dentro de cada celda se resumieron únicamente "
            "píxeles terrestres válidos de cada producto DEM."
        ),
        "",
        "## Fuente principal",
        "",
        f"- `{COPERNICUS_DEM_COLLECTION}`",
        "",
        "## Fuente de contraste",
        "",
        f"- `{NASADEM_IMAGE}`",
        "",
        (
            "NASADEM se utiliza como contraste de sensibilidad y no como "
            "verdad de terreno."
        ),
        "",
        "## Features candidatas",
        "",
    ]

    for feature in TOPOGRAPHY_FEATURE_COLUMNS:
        lines.append(f"- `{feature}`")

    lines.extend(
        [
            "",
            "## Parámetros",
            "",
            f"- Escala DEM: {TOPOGRAPHY_SCALE_M} m",
            f"- Radio TPI: {TPI_RADIUS_M} m",
            "",
            "## QA Copernicus",
            "",
        ]
    )

    for key, value in copernicus_qa.items():
        lines.append(f"- {key}: {value}")

    lines.extend(
        [
            "",
            "## QA NASADEM",
            "",
        ]
    )

    for key, value in nasadem_qa.items():
        lines.append(f"- {key}: {value}")

    lines.extend(
        [
            "",
            "## Comparación entre fuentes",
            "",
            comparison.to_string(index=False),
            "",
            (
                "Las diferencias absolutas entre Copernicus y NASADEM no se "
                "interpretan como error respecto de una fuente verdadera. "
                "La comparación evalúa la sensibilidad de los descriptores "
                "agregados a la fuente DEM utilizada."
            ),
            "",
            "## Estado: **PASS**",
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
    print("OE1 - ACTIVIDAD 1.6")
    print("CARACTERIZACIÓN TOPOGRÁFICA")
    print("===========================")

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"topography_{short_commit}"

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

    print()
    print("INICIALIZANDO EARTH ENGINE")
    print("==========================")

    initialize_ee()

    print("Earth Engine inicializado")

    print()
    print("CARGANDO DOMINIO")
    print("================")

    (
        _canonical_grid,
        era5_grid,
        domain_summary,
    ) = load_topography_domain()

    print(f"Celdas: {len(era5_grid)}")
    print(f"Componentes Rook: {domain_summary['rook_components']}")
    print(f"Islas Rook: {domain_summary['rook_islands']}")

    expected_ids = set(era5_grid["pixel_id"])

    polygons = build_polygon_collection(era5_grid)

    print()
    print("COPERNICUS GLO-30")
    print("=================")

    (
        copernicus_elevation,
        copernicus_projection,
    ) = load_copernicus_dem()

    copernicus_stack = build_topographic_stack(copernicus_elevation)

    print("Reduciendo DEM sobre 300 celdas ERA5-Land...")

    copernicus_raw = reduce_topography(
        copernicus_stack,
        polygons,
    )

    copernicus = normalize_topography(
        copernicus_raw,
        era5_grid,
        "copernicus_glo30_2024_1",
    )

    copernicus_qa = validate_topography(
        copernicus,
        expected_ids,
        "Copernicus",
    )

    print("QA Copernicus: PASS")

    print()
    print("NASADEM")
    print("=======")

    (
        nasadem_elevation,
        nasadem_projection,
    ) = load_nasadem()

    nasadem_stack = build_topographic_stack(nasadem_elevation)

    print("Reduciendo DEM sobre 300 celdas ERA5-Land...")

    nasadem_raw = reduce_topography(
        nasadem_stack,
        polygons,
    )

    nasadem = normalize_topography(
        nasadem_raw,
        era5_grid,
        "nasadem",
    )

    nasadem_qa = validate_topography(
        nasadem,
        expected_ids,
        "NASADEM",
    )

    print("QA NASADEM: PASS")

    print()
    print("COMPARANDO FUENTES")
    print("==================")

    (
        comparison,
        paired,
    ) = compare_sources(
        copernicus,
        nasadem,
    )

    print(comparison.to_string(index=False))

    # --------------------------------------------------------
    # ARCHIVOS
    # --------------------------------------------------------

    copernicus_path = processed_run_dir / "topography_copernicus.parquet"

    nasadem_path = processed_run_dir / "topography_nasadem.parquet"

    selected_path = processed_run_dir / "topography_m1_features.parquet"

    comparison_path = run_dir / "dem_comparison.csv"

    paired_path = run_dir / "dem_paired_features.csv"

    qa_path = run_dir / "qa.json"

    metadata_path = run_dir / "metadata.json"

    report_path = run_dir / "report.md"

    copernicus.to_parquet(
        copernicus_path,
        index=False,
    )

    nasadem.to_parquet(
        nasadem_path,
        index=False,
    )

    # Copernicus es la fuente principal definida metodológicamente.
    selected_columns = [
        "pixel_id",
        *TOPOGRAPHY_FEATURE_COLUMNS,
    ]

    copernicus[selected_columns].to_parquet(
        selected_path,
        index=False,
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    paired.to_csv(
        paired_path,
        index=False,
    )

    qa = {
        "copernicus": copernicus_qa,
        "nasadem": nasadem_qa,
    }

    write_json(
        qa_path,
        qa,
    )

    metadata = {
        "activity": "1.6",
        "title": ("Caracterización topográfica y evaluación de fuente DEM"),
        "run_id": run_id,
        "created_at_utc": (datetime.now(UTC).isoformat()),
        "git": git_info,
        "domain": domain_summary,
        "primary_source": {
            "name": "Copernicus DEM GLO-30 2024_1",
            "earth_engine_asset": (COPERNICUS_DEM_COLLECTION),
            "band": COPERNICUS_DEM_BAND,
            "water_band": COPERNICUS_WATER_BAND,
            "projection": copernicus_projection,
        },
        "contrast_source": {
            "name": "NASADEM",
            "earth_engine_asset": NASADEM_IMAGE,
            "band": NASADEM_ELEVATION_BAND,
            "water_band": NASADEM_WATER_BAND,
            "projection": nasadem_projection,
        },
        "scale_m": TOPOGRAPHY_SCALE_M,
        "tpi_radius_m": TPI_RADIUS_M,
        "features": TOPOGRAPHY_FEATURE_COLUMNS,
        "selected_source_for_m1": ("copernicus_glo30_2024_1"),
        "outputs": {
            "copernicus": relative_path(copernicus_path),
            "nasadem": relative_path(nasadem_path),
            "m1_features": relative_path(selected_path),
            "comparison": relative_path(comparison_path),
            "qa": relative_path(qa_path),
        },
    }

    write_json(
        metadata_path,
        metadata,
    )

    write_report(
        path=report_path,
        run_id=run_id,
        git_info=git_info,
        domain_summary=domain_summary,
        copernicus_qa=copernicus_qa,
        nasadem_qa=nasadem_qa,
        comparison=comparison,
    )

    print()
    print("SALIDAS")
    print("=======")

    print(f"Copernicus: {copernicus_path}")

    print(f"NASADEM: {nasadem_path}")

    print(f"M1 topografía: {selected_path}")

    print(f"Comparación: {comparison_path}")

    print(f"Reporte: {report_path}")

    print()
    print("ACTIVIDAD 1.6: PASS")


if __name__ == "__main__":
    main()
