import json
import math
from pathlib import Path

import ee
import folium
import geopandas as gpd
import matplotlib.pyplot as plt
from libpysal.weights import Rook
from shapely.geometry import Point, box, shape

from zonificacion_maule.config import (
    COUNTRY_NAME,
    EE_PROJECT,
    ERA5_COLLECTION,
    ERA5_REFERENCE_BAND,
    GAUL_COLLECTION,
    REGION_NAME,
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MAPS_DIR = ROOT / "outputs" / "maps"
FIGURES_DIR = ROOT / "outputs" / "figures"


def initialize_ee():
    ee.Initialize(project=EE_PROJECT)


def get_era5_projection():
    image = ee.Image(ee.ImageCollection(ERA5_COLLECTION).first())

    projection = image.select(ERA5_REFERENCE_BAND).projection()

    info = projection.getInfo()

    return {
        "crs": info["crs"],
        "transform": info["transform"],
        "nominal_scale_m": (projection.nominalScale().getInfo()),
    }


def get_maule_boundary():
    regions = (
        ee.FeatureCollection(GAUL_COLLECTION)
        .filter(
            ee.Filter.eq(
                "ADM0_NAME",
                COUNTRY_NAME,
            )
        )
        .filter(
            ee.Filter.eq(
                "ADM1_NAME",
                REGION_NAME,
            )
        )
    )

    count = regions.size().getInfo()

    if count != 1:
        raise RuntimeError(f"Se esperaba 1 región Maule y se encontraron {count}")

    geometry = ee.Feature(regions.first()).geometry().getInfo()

    return gpd.GeoDataFrame(
        {"name": [REGION_NAME]},
        geometry=[shape(geometry)],
        crs="EPSG:4326",
    )


def build_native_grid(
    maule,
    transform,
):
    (
        x_scale,
        x_shear,
        x_origin,
        y_shear,
        y_scale,
        y_origin,
    ) = transform

    if x_shear != 0 or y_shear != 0:
        raise RuntimeError(
            "La grilla presenta shear y este script asume una grilla regular"
        )

    minx, miny, maxx, maxy = maule.total_bounds

    col_min = math.floor((minx - x_origin) / x_scale) - 1

    col_max = math.floor((maxx - x_origin) / x_scale) + 1

    row_min = math.floor((y_origin - maxy) / abs(y_scale)) - 1

    row_max = math.floor((y_origin - miny) / abs(y_scale)) + 1

    records = []

    for row in range(
        row_min,
        row_max + 1,
    ):
        top = y_origin + row * y_scale

        bottom = y_origin + (row + 1) * y_scale

        for col in range(
            col_min,
            col_max + 1,
        ):
            left = x_origin + col * x_scale

            right = x_origin + (col + 1) * x_scale

            geometry = box(
                min(left, right),
                min(bottom, top),
                max(left, right),
                max(bottom, top),
            )

            records.append(
                {
                    "pixel_id": (f"ERA5_r{row:04d}_c{col:04d}"),
                    "row": row,
                    "col": col,
                    "longitude": (left + right) / 2,
                    "latitude": (top + bottom) / 2,
                    "geometry": geometry,
                }
            )

    candidates = gpd.GeoDataFrame(
        records,
        crs="EPSG:4326",
    )

    metric_crs = maule.estimate_utm_crs()

    candidates_metric = candidates.to_crs(metric_crs)

    maule_metric = maule.to_crs(metric_crs).geometry.iloc[0]

    cell_area = candidates_metric.geometry.area

    inside_area = candidates_metric.geometry.intersection(maule_metric).area

    coverage = inside_area / cell_area

    candidates["coverage_fraction"] = coverage.values

    grid = candidates[candidates["coverage_fraction"] > 0].copy()

    grid["is_boundary"] = grid["coverage_fraction"] < 0.999999

    grid["coverage_pct"] = (grid["coverage_fraction"] * 100).round(2)

    region = maule.geometry.union_all()

    grid["center_in_maule"] = [
        region.covers(
            Point(
                lon,
                lat,
            )
        )
        for lon, lat in zip(
            grid["longitude"],
            grid["latitude"],
        )
    ]

    grid["is_analysis_cell"] = grid["center_in_maule"]

    return (
        grid.reset_index(drop=True),
        metric_crs,
    )


def add_rook_neighbors(
    grid,
):
    rook = Rook.from_dataframe(
        grid,
        ids="pixel_id",
        use_index=False,
    )

    grid = grid.copy()

    grid["n_rook_neighbors"] = grid["pixel_id"].map(
        lambda pixel_id: len(rook.neighbors[pixel_id])
    )

    components = dict(
        zip(
            rook.id_order,
            rook.component_labels,
        )
    )

    grid["rook_component"] = grid["pixel_id"].map(components)

    return (
        grid,
        rook,
    )


def validate_grid(
    grid,
    rook,
):
    if grid["pixel_id"].isna().any():
        raise RuntimeError("Existen pixel_id nulos")

    if not grid["pixel_id"].is_unique:
        raise RuntimeError("Existen pixel_id duplicados")

    if not (grid.geometry.is_valid.all()):
        raise RuntimeError("Existen geometrías inválidas")

    coverage_min = grid["coverage_fraction"].min()

    coverage_max = grid["coverage_fraction"].max()

    print(f"Coverage mínimo: {coverage_min:.15f}")

    print(f"Coverage máximo: {coverage_max:.15f}")

    invalid_coverage = grid[
        (grid["coverage_fraction"] < -1e-9) | (grid["coverage_fraction"] > 1 + 1e-9)
    ]

    if not (invalid_coverage.empty):
        print()

        print("Celdas con coverage realmente inválido:")

        print(
            invalid_coverage[
                [
                    "pixel_id",
                    "coverage_fraction",
                    "longitude",
                    "latitude",
                ]
            ].to_string(index=False)
        )

        raise RuntimeError("coverage_fraction fuera del rango esperado")

    analysis_grid = grid[grid["is_analysis_cell"]].copy()

    analysis_rook = Rook.from_dataframe(
        analysis_grid,
        ids="pixel_id",
        use_index=False,
        silence_warnings=True,
    )

    print()
    print("QA GRILLA ERA5-LAND")
    print("--------------------")

    print(f"Celdas totales: {len(grid)}")

    print(f"Celdas interiores: {(~grid['is_boundary']).sum()}")

    print(f"Celdas frontera: {grid['is_boundary'].sum()}")

    print(f"Celdas de análisis: {grid['is_analysis_cell'].sum()}")

    print(f"Celdas excluidas del análisis: {(~grid['is_analysis_cell']).sum()}")

    print(f"Pixel ID únicos: {grid['pixel_id'].is_unique}")

    print(f"Geometrías válidas: {grid.geometry.is_valid.all()}")

    print()
    print("TOPOLOGÍA GRILLA SOPORTE")
    print("------------------------")

    print(f"Componentes Rook: {rook.n_components}")

    print(f"Islas Rook: {len(rook.islands)}")

    print(f"Vecinos mínimos: {grid['n_rook_neighbors'].min()}")

    print(f"Vecinos máximos: {grid['n_rook_neighbors'].max()}")

    print(f"Vecinos promedio: {grid['n_rook_neighbors'].mean():.2f}")

    print()
    print("TOPOLOGÍA GRILLA DE ANÁLISIS")
    print("----------------------------")

    print(f"Componentes Rook: {analysis_rook.n_components}")

    print(f"Islas Rook: {len(analysis_rook.islands)}")

    if rook.islands:
        print(f"Islas soporte: {rook.islands}")

    if analysis_rook.islands:
        print(f"Islas análisis: {analysis_rook.islands}")


def save_outputs(
    grid,
    maule,
    projection_info,
    metric_crs,
):
    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MAPS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    grid.to_parquet(DATA_DIR / "grid_era5.parquet")

    grid.to_file(
        DATA_DIR / "grid_era5.gpkg",
        layer="grid_era5",
        driver="GPKG",
    )

    maule.to_file(
        DATA_DIR / "maule_gaul2015.gpkg",
        layer="maule",
        driver="GPKG",
    )

    metadata = {
        "era5_collection": (ERA5_COLLECTION),
        "reference_band": (ERA5_REFERENCE_BAND),
        "boundary_source": (GAUL_COLLECTION),
        "boundary_region": (REGION_NAME),
        "crs": (projection_info["crs"]),
        "transform": (projection_info["transform"]),
        "nominal_scale_m": (projection_info["nominal_scale_m"]),
        "area_crs": str(metric_crs),
        "analysis_criterion": ("ERA5 cell center inside Maule boundary"),
        "n_cells": len(grid),
        "n_boundary_cells": int(grid["is_boundary"].sum()),
        "n_analysis_cells": int(grid["is_analysis_cell"].sum()),
        "n_excluded_cells": int((~grid["is_analysis_cell"]).sum()),
    }

    with open(
        DATA_DIR / "grid_metadata.json",
        "w",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
        )

    ax = grid.plot(
        column="is_analysis_cell",
        categorical=True,
        edgecolor="black",
        linewidth=0.4,
        figsize=(8, 10),
        legend=True,
    )

    maule.boundary.plot(
        ax=ax,
        color="black",
        linewidth=1.5,
    )

    ax.set_title("Grilla nativa ERA5-Land — Región del Maule")

    ax.set_xlabel("Longitud")

    ax.set_ylabel("Latitud")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "grid_era5.png",
        dpi=200,
    )

    plt.close()

    map_grid = grid.copy()

    map_grid["analysis_status"] = map_grid["is_analysis_cell"].map(
        {
            True: ("INCLUIDA EN ANALISIS"),
            False: ("EXCLUIDA DEL ANALISIS"),
        }
    )

    analysis_cells = map_grid[map_grid["is_analysis_cell"]].copy()

    excluded_cells = map_grid[~map_grid["is_analysis_cell"]].copy()

    minx, miny, maxx, maxy = maule.total_bounds

    interactive = folium.Map(
        location=[
            (miny + maxy) / 2,
            (minx + maxx) / 2,
        ],
        tiles="OpenStreetMap",
        zoom_start=8,
    )

    tooltip_fields = [
        "pixel_id",
        "analysis_status",
        "coverage_pct",
        "center_in_maule",
        "n_rook_neighbors",
    ]

    tooltip_aliases = [
        "Pixel:",
        "Estado:",
        "Cobertura Maule (%):",
        "Centro dentro de Maule:",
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
        "center_in_maule",
        "analysis_status",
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
        "Celda fronteriza:",
        "Centro dentro de Maule:",
        "Estado análisis:",
        "Vecinos Rook:",
        "Componente Rook:",
    ]

    folium.GeoJson(
        analysis_cells,
        name=(f"Celdas de análisis ({len(analysis_cells)})"),
        show=True,
        style_function=(
            lambda feature: {
                "fillColor": ("#3182bd"),
                "color": ("#08519c"),
                "weight": 1,
                "fillOpacity": 0.28,
            }
        ),
        highlight_function=(
            lambda feature: {
                "weight": 3,
                "fillOpacity": 0.55,
            }
        ),
        tooltip=(
            folium.GeoJsonTooltip(
                fields=(tooltip_fields),
                aliases=(tooltip_aliases),
                sticky=True,
            )
        ),
        popup=(
            folium.GeoJsonPopup(
                fields=(popup_fields),
                aliases=(popup_aliases),
            )
        ),
    ).add_to(interactive)

    folium.GeoJson(
        excluded_cells,
        name=(f"Celdas excluidas ({len(excluded_cells)})"),
        show=True,
        style_function=(
            lambda feature: {
                "fillColor": ("#fd8d3c"),
                "color": ("#d94801"),
                "weight": 1,
                "fillOpacity": 0.30,
            }
        ),
        highlight_function=(
            lambda feature: {
                "weight": 3,
                "fillOpacity": 0.60,
            }
        ),
        tooltip=(
            folium.GeoJsonTooltip(
                fields=(tooltip_fields),
                aliases=(tooltip_aliases),
                sticky=True,
            )
        ),
        popup=(
            folium.GeoJsonPopup(
                fields=(popup_fields),
                aliases=(popup_aliases),
            )
        ),
    ).add_to(interactive)

    folium.GeoJson(
        maule,
        name=("Límite Región del Maule"),
        show=True,
        interactive=False,
        style_function=(
            lambda feature: {
                "fillOpacity": 0,
                "color": "black",
                "weight": 3,
                "interactive": False,
            }
        ),
    ).add_to(interactive)

    legend_html = f"""
    <div style="
        position: fixed;
        bottom: 30px;
        left: 30px;
        z-index: 9999;
        background-color: white;
        border: 2px solid grey;
        border-radius: 6px;
        padding: 12px;
        font-size: 14px;
    ">
        <b>
            Grilla ERA5-Land — Maule
        </b>
        <br><br>

        <span style="
            display:inline-block;
            width:14px;
            height:14px;
            background:#3182bd;
            margin-right:6px;
        "></span>

        Incluida en análisis:
        {len(analysis_cells)}

        <br>

        <span style="
            display:inline-block;
            width:14px;
            height:14px;
            background:#fd8d3c;
            margin-right:6px;
        "></span>

        Excluida del análisis:
        {len(excluded_cells)}

        <br><br>

        <b>Criterio:</b>
        <br>

        centro de celda
        dentro del Maule
    </div>
    """

    interactive.get_root().html.add_child(folium.Element(legend_html))

    interactive.fit_bounds(
        [
            [
                miny,
                minx,
            ],
            [
                maxy,
                maxx,
            ],
        ]
    )

    folium.LayerControl(
        collapsed=False,
    ).add_to(interactive)

    interactive.save(MAPS_DIR / "grid_era5_interactivo.html")


def main():
    initialize_ee()

    projection_info = get_era5_projection()

    print("PROYECCIÓN ERA5-LAND")
    print("--------------------")

    print(f"CRS: {projection_info['crs']}")

    print(f"Transform: {projection_info['transform']}")

    print(f"Escala nominal: {projection_info['nominal_scale_m']:.3f} m")

    maule = get_maule_boundary()

    grid, metric_crs = build_native_grid(
        maule,
        projection_info["transform"],
    )

    grid, rook = add_rook_neighbors(grid)

    validate_grid(
        grid,
        rook,
    )

    save_outputs(
        grid,
        maule,
        projection_info,
        metric_crs,
    )

    print()
    print("ARCHIVOS GENERADOS")
    print("------------------")

    print(DATA_DIR / "grid_era5.parquet")

    print(DATA_DIR / "grid_era5.gpkg")

    print(DATA_DIR / "grid_metadata.json")

    print(FIGURES_DIR / "grid_era5.png")

    print(MAPS_DIR / "grid_era5_interactivo.html")


if __name__ == "__main__":
    main()
