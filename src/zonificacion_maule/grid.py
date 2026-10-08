import json
import math
from pathlib import Path

import ee
import folium
import geopandas as gpd
import matplotlib.pyplot as plt
from libpysal.weights import Rook
from shapely.geometry import Point, box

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

# ============================================================
# RUTAS DEL PROYECTO
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MAPS_DIR = ROOT / "outputs" / "maps"
FIGURES_DIR = ROOT / "outputs" / "figures"


# ============================================================
# EARTH ENGINE
# ============================================================


def initialize_ee():
    """
    Inicializa Google Earth Engine usando el proyecto configurado.

    La autenticación ya debe haber sido realizada previamente.
    """
    ee.Initialize(project=EE_PROJECT)


def get_era5_projection():
    """
    Consulta directamente desde ERA5-Land la proyección de su grilla.

    Retorna:
        crs:
            Sistema de referencia espacial.

        transform:
            Transformación afín utilizada para reconstruir la grilla
            nativa ERA5-Land.

        nominal_scale_m:
            Escala nominal informada por Earth Engine.
    """

    image = ee.Image(ee.ImageCollection(ERA5_COLLECTION).first())

    projection = image.select(ERA5_REFERENCE_BAND).projection()

    info = projection.getInfo()

    return {
        "crs": info["crs"],
        "transform": info["transform"],
        "nominal_scale_m": projection.nominalScale().getInfo(),
    }


# ============================================================
# LÍMITE REGIONAL SUBDERE
# ============================================================


def get_maule_boundary():
    """
    Lee el límite regional oficial desde SUBDERE DPA 2023.

    El shapefile original se encuentra en EPSG:5360.

    Se selecciona Maule mediante su código CUT regional 07 y
    posteriormente se transforma a EPSG:4326 para trabajar en
    el mismo CRS que la grilla nativa ERA5-Land.
    """

    path = ROOT / SUBDERE_REGIONS_PATH

    if not path.exists():
        raise FileNotFoundError(f"No se encontró el límite SUBDERE:\n{path}")

    regions = gpd.read_file(path)

    if regions.crs is None:
        raise RuntimeError("El shapefile SUBDERE no tiene CRS definido")

    original_crs = regions.crs

    required_columns = {
        SUBDERE_REGION_CODE_FIELD,
        SUBDERE_REGION_NAME_FIELD,
        "geometry",
    }

    missing_columns = required_columns.difference(regions.columns)

    if missing_columns:
        raise RuntimeError(
            f"Faltan columnas esperadas en SUBDERE: {sorted(missing_columns)}"
        )

    region_codes = (
        regions[SUBDERE_REGION_CODE_FIELD].astype(str).str.strip().str.zfill(2)
    )

    maule = regions[region_codes == SUBDERE_MAULE_CODE].copy()

    if len(maule) != 1:
        raise RuntimeError(
            "Se esperaba exactamente una Región del Maule "
            f"con CUT_REG={SUBDERE_MAULE_CODE}, "
            f"pero se encontraron {len(maule)}"
        )

    region_name = str(maule.iloc[0][SUBDERE_REGION_NAME_FIELD]).strip()

    if region_name != REGION_NAME:
        raise RuntimeError(
            f"El código {SUBDERE_MAULE_CODE} corresponde a "
            f"'{region_name}' y no a '{REGION_NAME}'"
        )

    if maule.geometry.isna().any():
        raise RuntimeError("La Región del Maule contiene geometría nula")

    if not maule.geometry.is_valid.all():
        raise RuntimeError("La geometría SUBDERE de Maule no es válida")

    print()
    print("LÍMITE REGIONAL")
    print("---------------")
    print(f"Fuente: {SUBDERE_SOURCE_NAME}")
    print(f"Región: {region_name}")
    print(f"Código CUT: {SUBDERE_MAULE_CODE}")
    print(f"CRS original: {original_crs}")

    maule = maule.to_crs("EPSG:4326")

    print("CRS de trabajo: EPSG:4326")

    return maule


# ============================================================
# CONSTRUCCIÓN DE LA GRILLA NATIVA ERA5-LAND
# ============================================================


def build_native_grid(
    maule,
    transform,
):
    """
    Reconstruye las celdas nativas ERA5-Land que intersectan
    la Región del Maule.

    La grilla se reconstruye directamente desde la transformación
    afín informada por ERA5-Land.

    También calcula:
        - porcentaje de cobertura regional;
        - identificación de celdas frontera;
        - centro de cada celda;
        - criterio definitivo de inclusión para análisis.

    Criterio actual:
        una celda se incluye en el análisis cuando su centro
        ERA5-Land se encuentra dentro del límite del Maule.
    """

    (
        x_scale,
        x_shear,
        x_origin,
        y_shear,
        y_scale,
        y_origin,
    ) = transform

    # Este script asume una grilla regular sin rotación.
    if x_shear != 0 or y_shear != 0:
        raise RuntimeError(
            "La grilla presenta shear y este script asume una grilla regular"
        )

    # Bounding box del Maule en EPSG:4326.
    minx, miny, maxx, maxy = maule.total_bounds

    # --------------------------------------------------------
    # Identificar aproximadamente qué filas y columnas ERA5
    # podrían intersectar el Maule.
    #
    # Se agrega una celda adicional de margen para evitar
    # problemas numéricos en los bordes.
    # --------------------------------------------------------

    col_min = math.floor((minx - x_origin) / x_scale) - 1

    col_max = math.floor((maxx - x_origin) / x_scale) + 1

    row_min = math.floor((y_origin - maxy) / abs(y_scale)) - 1

    row_max = math.floor((y_origin - miny) / abs(y_scale)) + 1

    records = []

    # --------------------------------------------------------
    # Reconstrucción de cada celda ERA5
    # --------------------------------------------------------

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

    # ========================================================
    # CÁLCULO DE COBERTURA
    # ========================================================
    #
    # No calculamos áreas directamente en EPSG:4326 porque
    # sus coordenadas están expresadas en grados.
    #
    # Se utiliza temporalmente un CRS UTM adecuado para Maule.
    # ========================================================

    metric_crs = maule.estimate_utm_crs()

    if metric_crs is None:
        raise RuntimeError(
            "No fue posible estimar un CRS métrico para la Región del Maule"
        )

    candidates_metric = candidates.to_crs(metric_crs)

    maule_metric = maule.to_crs(metric_crs).geometry.union_all()

    cell_area = candidates_metric.geometry.area

    inside_area = candidates_metric.geometry.intersection(maule_metric).area

    coverage = inside_area / cell_area

    candidates["coverage_fraction"] = coverage.values

    # Sólo conservamos celdas con alguna intersección.
    grid = candidates[candidates["coverage_fraction"] > 0].copy()

    # Una celda es fronteriza cuando no está prácticamente
    # 100 % dentro del Maule.
    grid["is_boundary"] = grid["coverage_fraction"] < 0.999999

    grid["coverage_pct"] = (grid["coverage_fraction"] * 100).round(2)

    # ========================================================
    # CRITERIO DE CELDA DE ANÁLISIS
    # ========================================================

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

    # El criterio oficial actualmente adoptado:
    # centro nativo ERA5 dentro del Maule.
    grid["is_analysis_cell"] = grid["center_in_maule"]

    return (
        grid.reset_index(drop=True),
        metric_crs,
    )


# ============================================================
# TOPOLOGÍA ROOK
# ============================================================


def add_rook_neighbors(
    grid,
):
    """
    Construye la matriz de vecindad Rook.

    Dos celdas son vecinas Rook cuando comparten un borde.

    Añade:
        n_rook_neighbors
        rook_component
    """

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


# ============================================================
# VALIDACIÓN / QA
# ============================================================


def validate_grid(
    grid,
    rook,
):
    """
    Ejecuta controles de calidad sobre:

        - pixel_id;
        - geometrías;
        - cobertura regional;
        - topología Rook de la grilla soporte;
        - topología Rook de la grilla de análisis.
    """

    # --------------------------------------------------------
    # IDs
    # --------------------------------------------------------

    if grid["pixel_id"].isna().any():
        raise RuntimeError("Existen pixel_id nulos")

    if not grid["pixel_id"].is_unique:
        raise RuntimeError("Existen pixel_id duplicados")

    # --------------------------------------------------------
    # Geometrías
    # --------------------------------------------------------

    if not grid.geometry.is_valid.all():
        raise RuntimeError("Existen geometrías inválidas")

    # --------------------------------------------------------
    # Cobertura
    # --------------------------------------------------------

    coverage_min = grid["coverage_fraction"].min()

    coverage_max = grid["coverage_fraction"].max()

    print()
    print(f"Coverage mínimo: {coverage_min:.15f}")

    print(f"Coverage máximo: {coverage_max:.15f}")

    invalid_coverage = grid[
        (grid["coverage_fraction"] < -1e-9) | (grid["coverage_fraction"] > 1 + 1e-9)
    ]

    if not invalid_coverage.empty:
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

    # --------------------------------------------------------
    # Grilla utilizada realmente en clustering
    # --------------------------------------------------------

    analysis_grid = grid[grid["is_analysis_cell"]].copy()

    if analysis_grid.empty:
        raise RuntimeError("La grilla de análisis quedó vacía")

    analysis_rook = Rook.from_dataframe(
        analysis_grid,
        ids="pixel_id",
        use_index=False,
        silence_warnings=True,
    )

    # ========================================================
    # RESUMEN QA
    # ========================================================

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

    # --------------------------------------------------------
    # Rook soporte
    # --------------------------------------------------------

    print()
    print("TOPOLOGÍA GRILLA SOPORTE")
    print("------------------------")

    print(f"Componentes Rook: {rook.n_components}")

    print(f"Islas Rook: {len(rook.islands)}")

    print(f"Vecinos mínimos: {grid['n_rook_neighbors'].min()}")

    print(f"Vecinos máximos: {grid['n_rook_neighbors'].max()}")

    print(f"Vecinos promedio: {grid['n_rook_neighbors'].mean():.2f}")

    # --------------------------------------------------------
    # Rook análisis
    # --------------------------------------------------------

    print()
    print("TOPOLOGÍA GRILLA DE ANÁLISIS")
    print("----------------------------")

    print(f"Componentes Rook: {analysis_rook.n_components}")

    print(f"Islas Rook: {len(analysis_rook.islands)}")

    if rook.islands:
        print(f"Islas soporte: {rook.islands}")

    if analysis_rook.islands:
        print(f"Islas análisis: {analysis_rook.islands}")


# ============================================================
# GUARDADO Y VISUALIZACIÓN
# ============================================================


def save_outputs(
    grid,
    maule,
    projection_info,
    metric_crs,
):
    """
    Guarda los productos derivados de la grilla:

        - GeoParquet;
        - GeoPackage;
        - límite Maule SUBDERE;
        - metadata JSON;
        - figura PNG;
        - mapa HTML interactivo.
    """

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

    # ========================================================
    # DATOS
    # ========================================================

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

    # ========================================================
    # METADATA
    # ========================================================

    metadata = {
        "era5_collection": (ERA5_COLLECTION),
        "reference_band": (ERA5_REFERENCE_BAND),
        "boundary_source": (SUBDERE_SOURCE_NAME),
        "boundary_file": (SUBDERE_REGIONS_PATH),
        "boundary_region": (REGION_NAME),
        "boundary_region_code": (SUBDERE_MAULE_CODE),
        "crs": (projection_info["crs"]),
        "transform": (projection_info["transform"]),
        "nominal_scale_m": (projection_info["nominal_scale_m"]),
        "area_crs": (str(metric_crs)),
        "analysis_criterion": ("ERA5 cell center inside Maule boundary"),
        "n_cells": (len(grid)),
        "n_boundary_cells": int(grid["is_boundary"].sum()),
        "n_analysis_cells": int(grid["is_analysis_cell"].sum()),
        "n_excluded_cells": int((~grid["is_analysis_cell"]).sum()),
    }

    with open(
        DATA_DIR / "grid_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # ========================================================
    # MAPA ESTÁTICO
    # ========================================================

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

    ax.set_title("Grilla nativa ERA5-Land - Región del Maule")

    ax.set_xlabel("Longitud")

    ax.set_ylabel("Latitud")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "grid_era5.png",
        dpi=200,
    )

    plt.close()

    # ========================================================
    # MAPA INTERACTIVO
    # ========================================================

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

    # --------------------------------------------------------
    # Campos mostrados al pasar el mouse
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Campos mostrados al hacer clic
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Celdas incluidas en análisis
    # --------------------------------------------------------

    folium.GeoJson(
        analysis_cells,
        name=(f"Celdas de análisis ({len(analysis_cells)})"),
        show=True,
        style_function=(
            lambda feature: {
                "fillColor": "#3182bd",
                "color": "#08519c",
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
                fields=tooltip_fields,
                aliases=tooltip_aliases,
                sticky=True,
            )
        ),
        popup=(
            folium.GeoJsonPopup(
                fields=popup_fields,
                aliases=popup_aliases,
            )
        ),
    ).add_to(interactive)

    # --------------------------------------------------------
    # Celdas excluidas
    # --------------------------------------------------------

    folium.GeoJson(
        excluded_cells,
        name=(f"Celdas excluidas ({len(excluded_cells)})"),
        show=True,
        style_function=(
            lambda feature: {
                "fillColor": "#fd8d3c",
                "color": "#d94801",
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
                fields=tooltip_fields,
                aliases=tooltip_aliases,
                sticky=True,
            )
        ),
        popup=(
            folium.GeoJsonPopup(
                fields=popup_fields,
                aliases=popup_aliases,
            )
        ),
    ).add_to(interactive)

    # --------------------------------------------------------
    # Límite SUBDERE
    # --------------------------------------------------------

    folium.GeoJson(
        maule,
        name=("Límite Región del Maule (SUBDERE 2023)"),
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

    # ========================================================
    # LEYENDA
    # ========================================================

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
            Grilla ERA5-Land - Maule
        </b>

        <br>

        <b>
            Límite: SUBDERE 2023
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

    # Ajustar mapa a Maule.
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


# ============================================================
# MAIN
# ============================================================


def main():
    """
    Pipeline completo de la Actividad 1.1.
    """

    # --------------------------------------------------------
    # 1. Earth Engine
    # --------------------------------------------------------

    initialize_ee()

    # --------------------------------------------------------
    # 2. Proyección ERA5-Land
    # --------------------------------------------------------

    projection_info = get_era5_projection()

    print()
    print("PROYECCIÓN ERA5-LAND")
    print("--------------------")

    print(f"CRS: {projection_info['crs']}")

    print(f"Transform: {projection_info['transform']}")

    print(f"Escala nominal: {projection_info['nominal_scale_m']:.3f} m")

    # --------------------------------------------------------
    # 3. Límite Maule SUBDERE
    # --------------------------------------------------------

    maule = get_maule_boundary()

    # --------------------------------------------------------
    # 4. Construcción de grilla ERA5
    # --------------------------------------------------------

    (
        grid,
        metric_crs,
    ) = build_native_grid(
        maule,
        projection_info["transform"],
    )

    # --------------------------------------------------------
    # 5. Vecindad Rook
    # --------------------------------------------------------

    (
        grid,
        rook,
    ) = add_rook_neighbors(grid)

    # --------------------------------------------------------
    # 6. QA
    # --------------------------------------------------------

    validate_grid(
        grid,
        rook,
    )

    # --------------------------------------------------------
    # 7. Outputs
    # --------------------------------------------------------

    save_outputs(
        grid,
        maule,
        projection_info,
        metric_crs,
    )

    # --------------------------------------------------------
    # 8. Resumen de archivos
    # --------------------------------------------------------

    print()
    print("ARCHIVOS GENERADOS")
    print("------------------")

    print(DATA_DIR / "grid_era5.parquet")

    print(DATA_DIR / "grid_era5.gpkg")

    print(DATA_DIR / "maule_subdere2023.gpkg")

    print(DATA_DIR / "grid_metadata.json")

    print(FIGURES_DIR / "grid_era5.png")

    print(MAPS_DIR / "grid_era5_interactivo.html")


if __name__ == "__main__":
    main()
