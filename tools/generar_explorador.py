import html
import json
from datetime import datetime
from pathlib import Path

import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]

GRID_PATH = ROOT / "data" / "processed" / "grid_era5.parquet"
METADATA_PATH = ROOT / "data" / "processed" / "grid_metadata.json"
GRID_GPKG_PATH = ROOT / "data" / "processed" / "grid_era5.gpkg"
MAULE_PATH = ROOT / "data" / "processed" / "maule_subdere2023.gpkg"

FIGURE_PATH = ROOT / "outputs" / "figures" / "grid_era5.png"
MAP_PATH = ROOT / "outputs" / "maps" / "grid_era5_interactivo.html"

OUTPUT_DIR = ROOT / "outputs" / "explorer"
OUTPUT_PATH = OUTPUT_DIR / "index.html"


def human_size(path):
    size = path.stat().st_size

    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024

    return f"{size:.1f} TB"


def require_files(paths):
    missing = [path for path in paths if not path.exists()]

    if missing:
        text = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Faltan archivos requeridos:\n{text}")


def main():
    require_files(
        [
            GRID_PATH,
            METADATA_PATH,
            GRID_GPKG_PATH,
            MAULE_PATH,
            FIGURE_PATH,
            MAP_PATH,
        ]
    )

    grid = gpd.read_parquet(GRID_PATH)

    with open(METADATA_PATH, encoding="utf-8") as file:
        metadata = json.load(file)

    required_columns = {
        "pixel_id",
        "row",
        "col",
        "longitude",
        "latitude",
        "coverage_fraction",
        "coverage_pct",
        "is_boundary",
        "n_rook_neighbors",
        "rook_component",
        "geometry",
    }

    missing_columns = required_columns.difference(grid.columns)

    if missing_columns:
        raise RuntimeError(
            f"Faltan columnas en grid_era5.parquet: {sorted(missing_columns)}"
        )

    n_cells = len(grid)
    n_unique = grid["pixel_id"].nunique()
    valid_geometry = bool(grid.geometry.is_valid.all())

    n_boundary = int(grid["is_boundary"].sum())
    n_interior = int((~grid["is_boundary"]).sum())

    coverage_min = float(grid["coverage_fraction"].min())
    coverage_max = float(grid["coverage_fraction"].max())

    rook_components = int(grid["rook_component"].nunique())
    rook_islands = int((grid["n_rook_neighbors"] == 0).sum())

    neighbors_min = int(grid["n_rook_neighbors"].min())
    neighbors_max = int(grid["n_rook_neighbors"].max())
    neighbors_mean = float(grid["n_rook_neighbors"].mean())

    table = grid[
        [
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
    ].copy()

    table["longitude"] = table["longitude"].round(5)
    table["latitude"] = table["latitude"].round(5)
    table["coverage_pct"] = table["coverage_pct"].round(3)

    table = table.sort_values(["row", "col"])

    table_html = table.to_html(
        index=False,
        border=0,
        classes="data-table",
        justify="center",
        escape=True,
    )

    files = [
        GRID_PATH,
        GRID_GPKG_PATH,
        METADATA_PATH,
        MAULE_PATH,
        FIGURE_PATH,
        MAP_PATH,
    ]

    file_rows = "\n".join(
        f"""
        <tr>
            <td><code>{html.escape(str(path.relative_to(ROOT)))}</code></td>
            <td>{human_size(path)}</td>
        </tr>
        """
        for path in files
    )

    criterion = html.escape(str(metadata.get("selection_criterion", "-")))
    collection = html.escape(str(metadata.get("era5_collection", "-")))
    reference_band = html.escape(str(metadata.get("reference_band", "-")))
    boundary_source = html.escape(str(metadata.get("boundary_source", "-")))
    crs = html.escape(str(metadata.get("crs", "-")))
    transform = html.escape(
        json.dumps(metadata.get("transform", []), ensure_ascii=False)
    )

    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    document = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Explorador metodológico - Zonificación climática Maule</title>

<style>
* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    background: #f4f6f8;
    color: #17202a;
    font-family: Arial, Helvetica, sans-serif;
}}

.layout {{
    display: grid;
    grid-template-columns: 250px minmax(0, 1fr);
    min-height: 100vh;
}}

.sidebar {{
    background: #17202a;
    color: white;
    padding: 28px 20px;
}}

.sidebar h1 {{
    margin: 0 0 8px;
    font-size: 20px;
}}

.sidebar p {{
    margin: 0 0 28px;
    color: #bdc3c7;
    line-height: 1.4;
    font-size: 13px;
}}

.nav-item {{
    display: block;
    padding: 12px;
    margin-bottom: 8px;
    color: white;
    text-decoration: none;
    border-radius: 7px;
    background: #273746;
}}

.nav-item:hover {{
    background: #34495e;
}}

.content {{
    width: 100%;
    max-width: 1450px;
    padding: 34px;
}}

header {{
    margin-bottom: 28px;
}}

header h2 {{
    margin: 0 0 8px;
    font-size: 30px;
}}

header p {{
    color: #566573;
    margin: 0;
}}

.card-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px;
    margin: 20px 0 28px;
}}

.card {{
    background: white;
    border: 1px solid #dfe3e6;
    border-radius: 9px;
    padding: 18px;
}}

.card .value {{
    font-size: 28px;
    font-weight: bold;
    margin-bottom: 5px;
}}

.card .label {{
    color: #626f7a;
    font-size: 13px;
}}

section {{
    background: white;
    border: 1px solid #dfe3e6;
    border-radius: 9px;
    padding: 22px;
    margin-bottom: 22px;
}}

section h3 {{
    margin-top: 0;
}}

.note {{
    padding: 14px;
    border-left: 4px solid #34495e;
    background: #f7f9f9;
    line-height: 1.55;
}}

.meta-table,
.files-table {{
    border-collapse: collapse;
    width: 100%;
}}

.meta-table td,
.files-table td,
.files-table th {{
    padding: 9px 10px;
    border-bottom: 1px solid #e5e7e9;
    text-align: left;
}}

.figure {{
    display: block;
    max-width: 900px;
    width: 100%;
    margin: 20px auto;
}}

.map-frame {{
    width: 100%;
    height: 720px;
    border: 1px solid #ccd1d1;
    border-radius: 7px;
}}

.table-wrapper {{
    overflow: auto;
    max-height: 680px;
    border: 1px solid #d5d8dc;
}}

.data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}}

.data-table th {{
    position: sticky;
    top: 0;
    background: #273746;
    color: white;
    padding: 8px;
}}

.data-table td {{
    padding: 7px 9px;
    border-bottom: 1px solid #eceff1;
    text-align: right;
    white-space: nowrap;
}}

.data-table td:first-child {{
    text-align: left;
    font-family: monospace;
}}

code {{
    font-family: monospace;
}}

footer {{
    color: #77838c;
    font-size: 12px;
    padding: 10px 0 30px;
}}

@media (max-width: 850px) {{
    .layout {{
        display: block;
    }}

    .sidebar {{
        position: static;
    }}

    .content {{
        padding: 20px;
    }}
}}
</style>
</head>

<body>
<div class="layout">

<aside class="sidebar">
    <h1>Zonificación Maule</h1>
    <p>
        Explorador de datos y resultados generados directamente
        por el pipeline metodológico.
    </p>

    <a class="nav-item" href="#act-1-1">
        Actividad 1.1<br>
        Unidad espacial
    </a>
</aside>

<main class="content">

<header>
    <h2>Explorador metodológico</h2>
    <p>
        Los valores mostrados se obtienen directamente de los
        archivos generados por el pipeline.
    </p>
</header>

<section id="act-1-1">
    <h3>Actividad 1.1 — Unidad espacial ERA5-Land</h3>

    <div class="note">
        El dominio está formado por todas las celdas nativas ERA5-Land
        que intersectan o tocan la Región del Maule.
        La cobertura regional se conserva únicamente como atributo
        descriptivo y no se utiliza para excluir celdas.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{n_cells}</div>
            <div class="label">Celdas del dominio</div>
        </div>

        <div class="card">
            <div class="value">{n_unique}</div>
            <div class="label">Pixel ID únicos</div>
        </div>

        <div class="card">
            <div class="value">{n_interior}</div>
            <div class="label">Celdas interiores</div>
        </div>

        <div class="card">
            <div class="value">{n_boundary}</div>
            <div class="label">Celdas frontera</div>
        </div>

        <div class="card">
            <div class="value">{rook_components}</div>
            <div class="label">Componentes Rook</div>
        </div>

        <div class="card">
            <div class="value">{rook_islands}</div>
            <div class="label">Islas Rook</div>
        </div>
    </div>
</section>

<section>
    <h3>Control de calidad</h3>

    <table class="meta-table">
        <tr>
            <td>Geometrías válidas</td>
            <td><strong>{valid_geometry}</strong></td>
        </tr>
        <tr>
            <td>Coverage mínimo</td>
            <td>{coverage_min:.6f}</td>
        </tr>
        <tr>
            <td>Coverage máximo</td>
            <td>{coverage_max:.6f}</td>
        </tr>
        <tr>
            <td>Vecinos Rook mínimos</td>
            <td>{neighbors_min}</td>
        </tr>
        <tr>
            <td>Vecinos Rook máximos</td>
            <td>{neighbors_max}</td>
        </tr>
        <tr>
            <td>Vecinos Rook promedio</td>
            <td>{neighbors_mean:.2f}</td>
        </tr>
    </table>
</section>

<section>
    <h3>Fuente y construcción</h3>

    <table class="meta-table">
        <tr>
            <td>Colección ERA5-Land</td>
            <td><code>{collection}</code></td>
        </tr>
        <tr>
            <td>Banda de referencia</td>
            <td><code>{reference_band}</code></td>
        </tr>
        <tr>
            <td>Límite regional</td>
            <td>{boundary_source}</td>
        </tr>
        <tr>
            <td>CRS</td>
            <td><code>{crs}</code></td>
        </tr>
        <tr>
            <td>Transformación ERA5</td>
            <td><code>{transform}</code></td>
        </tr>
        <tr>
            <td>Criterio de selección</td>
            <td>{criterion}</td>
        </tr>
    </table>
</section>

<section>
    <h3>Grilla ERA5-Land</h3>

    <img
        class="figure"
        src="../figures/grid_era5.png"
        alt="Grilla ERA5-Land Región del Maule"
    >
</section>

<section>
    <h3>Mapa interactivo de celdas</h3>

    <p>
        Cada celda corresponde a un <code>pixel_id</code> real del
        GeoParquet generado en la Actividad 1.1.
    </p>

    <iframe
        class="map-frame"
        src="../maps/grid_era5_interactivo.html"
        title="Mapa interactivo ERA5-Land">
    </iframe>
</section>

<section>
    <h3>Archivos generados</h3>

    <table class="files-table">
        <thead>
            <tr>
                <th>Archivo</th>
                <th>Tamaño</th>
            </tr>
        </thead>
        <tbody>
            {file_rows}
        </tbody>
    </table>
</section>

<section>
    <h3>Tabla completa de las {n_cells} celdas</h3>

    <p>
        Esta tabla se construye directamente desde
        <code>grid_era5.parquet</code>.
    </p>

    <div class="table-wrapper">
        {table_html}
    </div>
</section>

<footer>
    Explorador regenerado desde los datos reales del proyecto:
    {generated}
</footer>

</main>
</div>
</body>
</html>
"""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(document, encoding="utf-8")

    print("EXPLORADOR GENERADO")
    print("-------------------")
    print(f"Celdas leídas: {n_cells}")
    print(f"Pixel ID únicos: {n_unique}")
    print(f"Fuente: {GRID_PATH}")
    print(f"Salida: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
