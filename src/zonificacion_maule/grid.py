import json
import math
from pathlib import Path

import ee
import folium
import geopandas as gpd
import matplotlib.pyplot as plt
from libpysal.weights import Rook
from shapely.geometry import box

from zonificacion_maule.config import (
    EE_PROJECT,
    ERA5_COLLECTION,
    ERA5_REFERENCE_BAND,
    REGION_NAME,
    SUBDERE_MAULE_CODE,
    SUBDERE_REGION_CODE_FIELD,
    SUBDERE_REGION_NAME_FIELD,
    SUBDERE_REGIONS_PATH,
    SUBDERE_SOURCE_NAME,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
MAPS_DIR = ROOT / "outputs" / "maps"
FIGURES_DIR = ROOT / "outputs" / "figures"

EXPECTED_CELLS = 353


def initialize_ee():
    """Inicializa Google Earth Engine."""
    ee.Initialize(project=EE_PROJECT)


def get_era5_projection():
    """Obtiene CRS, transformación afín y escala de ERA5-Land."""
    image = ee.Image(ee.ImageCollection(ERA5_COLLECTION).first())
    projection = image.select(ERA5_REFERENCE_BAND).projection()
    info = projection.getInfo()

    return {
        "crs": info["crs"],
        "transform": info["transform"],
        "nominal_scale_m": projection.nominalScale().getInfo(),
    }


def get_maule_boundary():
    """Carga el límite SUBDERE de la Región del Maule."""
    path = ROOT / SUBDERE_REGIONS_PATH

    if not path.exists():
        raise FileNotFoundError(f"No se encontró el límite SUBDERE: {path}")

    regions = gpd.read_file(path)

    if regions.crs is None:
        raise RuntimeError("El shapefile SUBDERE no tiene CRS")

    required = {
        SUBDERE_REGION_CODE_FIELD,
        SUBDERE_REGION_NAME_FIELD,
        "geometry",
    }
    missing = required.difference(regions.columns)

    if missing:
        raise RuntimeError(f"Faltan columnas SUBDERE: {sorted(missing)}")

    codes = (
        regions[SUBDERE_REGION_CODE_FIELD]
        .astype(str)
        .str.strip()
        .str.zfill(2)
    )
    maule = regions[codes == SUBDERE_MAULE_CODE].copy()

    if len(maule) != 1:
        raise RuntimeError(
            f"Se esperaba una Región del Maule; se encontraron {len(maule)}"
        )

    name = str(maule.iloc[0][SUBDERE_REGION_NAME_FIELD]).strip()

    if name != REGION_NAME:
        raise RuntimeError(
            f"CUT {SUBDERE_MAULE_CODE} corresponde a '{name}', "
            f"no a '{REGION_NAME}'"
        )

    if maule.geometry.isna().any() or not maule.geometry.is_valid.all():
        raise RuntimeError("La geometría SUBDERE del Maule no es válida")

    return maule.to_crs("EPSG:4326")


def build_native_grid(maule, transform):
    """Reconstruye las celdas ERA5-Land que intersectan o tocan Maule."""
    (
        x_scale,
        x_shear,
        x_origin,
        y_shear,
        y_scale,
        y_origin,
    ) = transform

    if x_shear != 0 or y_shear != 0:
        raise RuntimeError("La grilla ERA5-Land presenta rotación o shear")

    minx, miny, maxx, maxy = maule.total_bounds

    col_min = math.floor((minx - x_origin) / x_scale) - 1
    col_max = math.floor((maxx - x_origin) / x_scale) + 1
    row_min = math.floor((y_origin - maxy) / abs(y_scale)) - 1
    row_max = math.floor((y_origin - miny) / abs(y_scale)) + 1

    records = []

    for row in range(row_min, row_max + 1):
        top = y_origin + row * y_scale
        bottom = y_origin + (row + 1) * y_scale

        for col in range(col_min, col_max + 1):
            left = x_origin + col * x_scale
            right = x_origin + (col + 1) * x_scale

            records.append(
                {
                    "pixel_id": f"ERA5_r{row:04d}_c{col:04d}",
                    "row": row,
                    "col": col,
                    "longitude": (left + right) / 2,
                    "latitude": (top + bottom) / 2,
                    "geometry": box(
                        min(left, right),
                        min(bottom, top),
                        max(left, right),
                        max(bottom, top),
                    ),
                }
            )

    candidates = gpd.GeoDataFrame(records, crs="EPSG:4326")
    region = maule.geometry.union_all()

    # Todo píxel que intersecta o toca Maule forma parte del dominio.
    grid = candidates[candidates.geometry.intersects(region)].copy()

    # La cobertura se conserva sólo como información descriptiva.
    metric_crs = maule.estimate_utm_crs()

    if metric_crs is None:
        raise RuntimeError("No fue posible determinar un CRS métrico")

    grid_metric = grid.to_crs(metric_crs)
    maule_metric = maule.to_crs(metric_crs).geometry.union_all()

    cell_area = grid_metric.geometry.area
    inside_area = grid_metric.geometry.intersection(maule_metric).area

    grid["coverage_fraction"] = (inside_area / cell_area).values
    grid["coverage_pct"] = (grid["coverage_fraction"] * 100).round(2)
    grid["is_boundary"] = grid["coverage_fraction"] < 0.999999

    return grid.reset_index(drop=True), metric_crs


def add_rook_neighbors(grid):
    """Construye la vecindad Rook de la grilla completa."""
    rook = Rook.from_dataframe(
        grid,
        ids="pixel_id",
        use_index=False,
        silence_warnings=True,
    )

    grid = grid.copy()
    grid["n_rook_neighbors"] = grid["pixel_id"].map(
        lambda pixel_id: len(rook.neighbors[pixel_id])
    )

    components = dict(zip(rook.id_order, rook.component_labels))
    grid["rook_component"] = grid["pixel_id"].map(components)

    return grid, rook


def validate_grid(grid, rook):
    """Valida tamaño, IDs, geometrías, cobertura y topología."""
    if len(grid) != EXPECTED_CELLS:
        raise RuntimeError(
            f"Se esperaban {EXPECTED_CELLS} celdas y se obtuvieron {len(grid)}"
        )

    if grid["pixel_id"].isna().any():
        raise RuntimeError("Existen pixel_id nulos")

    if not grid["pixel_id"].is_unique:
        raise RuntimeError("Existen pixel_id duplicados")

    if not grid.geometry.is_valid.all():
        raise RuntimeError("Existen geometrías inválidas")

    invalid_coverage = grid[
        (grid["coverage_fraction"] < -1e-9)
        | (grid["coverage_fraction"] > 1 + 1e-9)
    ]

    if not invalid_coverage.empty:
        raise RuntimeError("coverage_fraction fuera de [0, 1]")

    if rook.n_components != 1:
        raise RuntimeError(
            f"La grilla Rook tiene {rook.n_components} componentes"
        )

    if rook.islands:
        raise RuntimeError(f"Existen islas Rook: {rook.islands}")

    print("\nQA GRILLA ERA5-LAND")
    print("--------------------")
    print(f"Celdas: {len(grid)}")
    print(f"Pixel ID únicos: {grid['pixel_id'].nunique()}")
    print(f"Geometrías válidas: {grid.geometry.is_valid.all()}")
    print(f"Celdas interiores: {(~grid['is_boundary']).sum()}")
    print(f"Celdas frontera: {grid['is_boundary'].sum()}")
    print(f"Coverage mínimo: {grid['coverage_fraction'].min():.6f}")
    print(f"Coverage máximo: {grid['coverage_fraction'].max():.6f}")
    print(f"Componentes Rook: {rook.n_components}")
    print(f"Islas Rook: {len(rook.islands)}")
    print(f"Vecinos mínimos: {grid['n_rook_neighbors'].min()}")
    print(f"Vecinos máximos: {grid['n_rook_neighbors'].max()}")
    print(f"Vecinos promedio: {grid['n_rook_neighbors'].mean():.2f}")


def save_outputs(grid, maule, projection_info, metric_crs):
    """Guarda grilla, metadata y visualizaciones."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    grid.to_parquet(DATA_DIR / "grid_era5.parquet")
    grid.to_file(
        DATA_DIR / "grid_era5.gpkg",
        layer="grid_era5",
        driver="GPKG",
    )
    maule.to_file(
        DATA_DIR / "maule_subdere2023.gpkg",
        layer="maule",
        driver="GPKG",
    )

    metadata = {
        "era5_collection": ERA5_COLLECTION,
        "reference_band": ERA5_REFERENCE_BAND,
        "boundary_source": SUBDERE_SOURCE_NAME,
        "boundary_file": SUBDERE_REGIONS_PATH,
        "boundary_region": REGION_NAME,
        "boundary_region_code": SUBDERE_MAULE_CODE,
        "crs": projection_info["crs"],
        "transform": projection_info["transform"],
        "nominal_scale_m": projection_info["nominal_scale_m"],
        "area_crs": str(metric_crs),
        "selection_criterion": (
            "ERA5-Land cells intersecting or touching Maule; "
            "no centroid or coverage threshold"
        ),
        "n_cells": len(grid),
        "n_boundary_cells": int(grid["is_boundary"].sum()),
        "n_interior_cells": int((~grid["is_boundary"]).sum()),
    }

    with open(
        DATA_DIR / "grid_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    ax = grid.plot(
        edgecolor="black",
        linewidth=0.4,
        alpha=0.35,
        figsize=(8, 10),
    )
    maule.boundary.plot(ax=ax, color="black", linewidth=1.5)

    ax.set_title(f"Grilla ERA5-Land - Región del Maule ({len(grid)} celdas)")
    ax.set_xlabel("Longitud")
    ax.set_ylabel("Latitud")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "grid_era5.png", dpi=200)
    plt.close()

    minx, miny, maxx, maxy = maule.total_bounds

    interactive = folium.Map(
        location=[(miny + maxy) / 2, (minx + maxx) / 2],
        tiles="OpenStreetMap",
        zoom_start=8,
    )

    tooltip_fields = [
        "pixel_id",
        "coverage_pct",
        "is_boundary",
        "n_rook_neighbors",
    ]
    tooltip_aliases = [
        "Pixel:",
        "Cobertura Maule (%):",
        "Celda frontera:",
        "Vecinos Rook:",
    ]

    popup_fields = [
        "pixel_id",
        "row",
        "col",
        "longitude",
        "latitude",
        "coverage_pct",
        "is_boundary",
        "n_rook_neighbors",
        "rook_component",
    ]
    popup_aliases = [
        "Pixel ID:",
        "Fila ERA5:",
        "Columna ERA5:",
        "Longitud centro:",
        "Latitud centro:",
        "Cobertura Maule (%):",
        "Celda frontera:",
        "Vecinos Rook:",
        "Componente Rook:",
    ]

    folium.GeoJson(
        grid,
        name=f"Grilla ERA5-Land ({len(grid)} celdas)",
        style_function=lambda _: {
            "fillColor": "#3182bd",
            "color": "#08519c",
            "weight": 1,
            "fillOpacity": 0.28,
        },
        highlight_function=lambda _: {
            "weight": 3,
            "fillOpacity": 0.55,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=tooltip_fields,
            aliases=tooltip_aliases,
            sticky=True,
        ),
        popup=folium.GeoJsonPopup(
            fields=popup_fields,
            aliases=popup_aliases,
        ),
    ).add_to(interactive)

    folium.GeoJson(
        maule,
        name="Límite Región del Maule (SUBDERE 2023)",
        interactive=False,
        style_function=lambda _: {
            "fillOpacity": 0,
            "color": "black",
            "weight": 3,
        },
    ).add_to(interactive)

    legend = f"""
    <div style="
        position: fixed;
        bottom: 30px;
        left: 30px;
        z-index: 9999;
        background: white;
        border: 2px solid grey;
        border-radius: 6px;
        padding: 12px;
        font-size: 14px;">
        <b>Grilla ERA5-Land - Maule</b><br>
        Límite: SUBDERE 2023<br>
        Celdas: {len(grid)}<br><br>
        <b>Criterio:</b><br>
        toda celda que intersecta o toca Maule
    </div>
    """

    interactive.get_root().html.add_child(folium.Element(legend))
    interactive.fit_bounds([[miny, minx], [maxy, maxx]])
    folium.LayerControl(collapsed=False).add_to(interactive)
    interactive.save(MAPS_DIR / "grid_era5_interactivo.html")


def main():
    initialize_ee()
    projection = get_era5_projection()
    maule = get_maule_boundary()

    print("\nPROYECCIÓN ERA5-LAND")
    print("--------------------")
    print(f"CRS: {projection['crs']}")
    print(f"Transform: {projection['transform']}")
    print(f"Escala nominal: {projection['nominal_scale_m']:.3f} m")

    grid, metric_crs = build_native_grid(maule, projection["transform"])
    grid, rook = add_rook_neighbors(grid)

    validate_grid(grid, rook)
    save_outputs(grid, maule, projection, metric_crs)

    print("\nARCHIVOS GENERADOS")
    print("------------------")
    print(DATA_DIR / "grid_era5.parquet")
    print(DATA_DIR / "grid_era5.gpkg")
    print(DATA_DIR / "maule_subdere2023.gpkg")
    print(DATA_DIR / "grid_metadata.json")
    print(FIGURES_DIR / "grid_era5.png")
    print(MAPS_DIR / "grid_era5_interactivo.html")


if __name__ == "__main__":
    main()