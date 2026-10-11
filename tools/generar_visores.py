from __future__ import annotations

import html
import json
import os
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from folium.plugins import DualMap, Fullscreen
from libpysal.weights import Rook
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point

# ============================================================
# CONFIGURACION GENERAL
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "outputs" / "previews"
OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# PAGINAS
# ============================================================

PAGE_INDEX = "00_indice.html"

PAGE_GRID = "01_(act.1.1)_grid.html"
PAGE_RAW = "02_(act.1.2-1.3)_era5_raw.html"
PAGE_PROCESSED = "03_(act.1.4)_era5_procesado.html"
PAGE_FEATURES = "04_(act.1.5)_m0_features.html"

PAGE_REDUNDANCY = "05_(act.2.1)_redundancia.html"
PAGE_SELECTED = "06_(act.2.1)_m0_7_variables.html"
PAGE_ZSCORE = "07_(act.2.1)_m0_zscore.html"

PAGE_PCA = "08_(act.2.2)_pca.html"
PAGE_HAC = "09_(act.2.3)_hac.html"
PAGE_SKATER = "10_(act.2.4)_skater.html"

PAGE_MAP = "11_(act.2.3-2.4)_mapa_clustering.html"

MAP_DUAL = "mapa_comparador_hac_skater.html"
MAP_DIFFERENCES = "mapa_diferencias_hac_skater.html"
MAP_BOUNDARIES = "mapa_subdere_gaul.html"


# ============================================================
# NAVEGACION
# ============================================================

NAV_ITEMS = [
    (
        PAGE_INDEX,
        "Inicio",
        "Resumen del pipeline",
    ),
    (
        PAGE_GRID,
        "Act. 1.1",
        "Grilla espacial",
    ),
    (
        PAGE_RAW,
        "Act. 1.2 y 1.3",
        "ERA5 RAW",
    ),
    (
        PAGE_PROCESSED,
        "Act. 1.4",
        "Preprocesamiento",
    ),
    (
        PAGE_FEATURES,
        "Act. 1.5",
        "Features M0",
    ),
    (
        PAGE_REDUNDANCY,
        "Act. 2.1",
        "Redundancia",
    ),
    (
        PAGE_SELECTED,
        "Act. 2.1",
        "7 variables",
    ),
    (
        PAGE_ZSCORE,
        "Act. 2.1",
        "Z-score",
    ),
    (
        PAGE_PCA,
        "Act. 2.2",
        "PCA",
    ),
    (
        PAGE_HAC,
        "Act. 2.3",
        "HAC-Ward",
    ),
    (
        PAGE_SKATER,
        "Act. 2.4",
        "SKATER",
    ),
    (
        PAGE_MAP,
        "Comparacion",
        "HAC vs SKATER",
    ),
]


# ============================================================
# RUTAS
# ============================================================


def first_existing(*paths: str) -> Path:
    candidates = [ROOT / path for path in paths]

    for path in candidates:
        if path.exists():
            return path

    return candidates[0]


GRID = first_existing(
    "data/processed/grid_era5.parquet",
)

RAW_ERA5 = first_existing(
    "data/raw/era5/1991-2020/era5_1991_2020_88831fd/era5_1991_2020.parquet",
)

PROCESSED_ERA5 = first_existing(
    "data/processed/era5/act_1_4/"
    "era5_transform_1991_2020_5638682/"
    "era5_daily_1991_2020_processed.parquet",
)

M0_FEATURES = first_existing(
    "data/processed/era5/act_1_5/"
    "m0_features_1991_2020_0832ec9/"
    "m0_features_1991_2020.parquet",
    "data/processed/era5/act_1_5/"
    "m0_features_1991_2020_0832ec9/"
    "m0_features_1991_2020.csv",
)

M0_SELECTED = first_existing(
    "data/processed/m0/act_2_1/m0_standardized_cb217fb/m0_selected_raw.parquet",
)

M0_STANDARDIZED = first_existing(
    "data/processed/m0/act_2_1/m0_standardized_cb217fb/m0_standardized.parquet",
)

PCA_SCORES = first_existing(
    "data/processed/m0/act_2_2/m0_pca_948f2de/m0_pca_scores.parquet",
)

HAC_TABLE = first_existing(
    "data/processed/m0/act_2_3/m0_hac_36a471c/hac_labels.parquet",
    "data/processed/m0/act_2_3/m0_hac_36a471c/hac_labels.csv",
)

SKATER_TABLE = first_existing(
    "data/processed/m0/act_2_4/m0_skater_88370c6/skater_labels.parquet",
    "data/processed/m0/act_2_4/m0_skater_88370c6/skater_labels.csv",
)

HAC_GPKG = first_existing(
    "data/processed/m0/act_2_3/m0_hac_36a471c/hac_labels.gpkg",
)

SKATER_GPKG = first_existing(
    "data/processed/m0/act_2_4/m0_skater_88370c6/skater_labels.gpkg",
)


# ============================================================
# RUNS
# ============================================================

A11_RUN = ROOT / "outputs/runs/oe1/act_1_1/" / "grid_era5_15d0718"

A12_RUN = ROOT / "outputs/runs/oe1/act_1_2/" / "era5_2024_2ea6d1b"

A13_RUN = ROOT / "outputs/runs/oe1/act_1_3/" / "era5_1991_2020_88831fd"

A14_RUN = ROOT / "outputs/runs/oe1/act_1_4/" / "era5_transform_1991_2020_5638682"

A15_RUN = ROOT / "outputs/runs/oe1/act_1_5/" / "m0_features_1991_2020_0832ec9"

REDUNDANCY_RUN = ROOT / "outputs/runs/oe2/act_2_1/" / "m0_redundancy_b7607b3"

STANDARD_RUN = ROOT / "outputs/runs/oe2/act_2_1/" / "m0_standardized_cb217fb"

PCA_RUN = ROOT / "outputs/runs/oe2/act_2_2/" / "m0_pca_948f2de"

HAC_RUN = ROOT / "outputs/runs/oe2/act_2_3/" / "m0_hac_36a471c"

SKATER_RUN = ROOT / "outputs/runs/oe2/act_2_4/" / "m0_skater_88370c6"


# ============================================================
# LOGS REALES
# ============================================================

LOGS_A12 = [
    ROOT / "outputs/logs/" / "act_1_2_era5_pilot.log",
    ROOT / "outputs/logs/" / "act_1_2_missing_cells_diagnostic.log",
    ROOT / "outputs/logs/" / "act_1_2_missing_cells_temporal.log",
    ROOT / "outputs/logs/" / "act_1_2_era5_domain_rook.log",
    ROOT / "outputs/logs/" / "act_1_2_era5_2024_2ea6d1b.log",
]

LOGS_A13 = [
    ROOT / "outputs/logs/" / "act_1_3_era5_baseline_validation_6ab60b8.log",
    ROOT / "outputs/logs/" / "act_1_3_era5_1991_2020_88831fd.log",
]

LOGS_A14 = [
    ROOT / "outputs/logs/" / "act_1_4_era5_transform_5638682.log",
]

LOGS_A15 = [
    ROOT / "outputs/logs/" / "act_1_5_m0_features_0832ec9.log",
]


# ============================================================
# CSS
# ============================================================

CSS = """
* {
    box-sizing: border-box;
}

html {
    scroll-behavior: smooth;
}

body {
    margin: 0;
    background: #0d1117;
    color: #e6edf3;
    font-family:
        system-ui,
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        sans-serif;
}

.sidebar {
    position: fixed;
    left: 0;
    top: 0;

    width: 270px;
    height: 100vh;

    overflow-y: auto;

    padding: 18px 12px;

    background: #161b22;

    border-right:
        1px solid #30363d;

    z-index: 100;
}

.sidebar-title {
    padding: 0 10px 16px;

    font-size: 17px;
    font-weight: 700;

    color: #f0f6fc;
}

.sidebar-subtitle {
    display: block;

    margin-top: 4px;

    color: #8b949e;

    font-size: 12px;
    font-weight: 400;
}

.nav-item {
    display: block;

    padding: 10px 11px;

    margin-bottom: 4px;

    border-radius: 6px;

    color: #c9d1d9;

    text-decoration: none;

    border:
        1px solid transparent;
}

.nav-item:hover {
    background: #21262d;
}

.nav-item.active {
    background: #1f6feb22;

    border-color: #388bfd;

    color: #f0f6fc;
}

.nav-item strong {
    display: block;

    font-size: 13px;
}

.nav-item span {
    display: block;

    margin-top: 2px;

    color: #8b949e;

    font-size: 12px;
}

.main-shell {
    margin-left: 270px;
}

header {
    padding: 16px 26px;

    background: #0d1117;

    border-bottom:
        1px solid #21262d;

    position: sticky;
    top: 0;

    z-index: 60;
}

header span {
    color: #8b949e;
    font-size: 13px;
}

main {
    padding: 26px;

    max-width: 1900px;
    margin: auto;
}

h1 {
    margin-top: 0;
    margin-bottom: 8px;
}

h2 {
    margin-top: 36px;

    border-bottom:
        1px solid #30363d;

    padding-bottom: 8px;
}

h3 {
    margin-top: 25px;
}

a {
    color: #58a6ff;
}

code,
pre,
table {
    font-family:
        "DejaVu Sans Mono",
        "Liberation Mono",
        Consolas,
        monospace;
}

.note {
    padding: 14px 16px;

    background: #161b22;

    border-left:
        4px solid #58a6ff;

    border-radius: 6px;

    margin: 14px 0;
}

.warning {
    border-left-color: #d29922;
}

.success {
    border-left-color: #3fb950;
}

.danger {
    border-left-color: #f85149;
}

.metrics {
    display: flex;
    flex-wrap: wrap;

    gap: 10px;

    margin: 15px 0;
}

.metric {
    min-width: 130px;

    padding: 11px 15px;

    background: #161b22;

    border:
        1px solid #30363d;

    border-radius: 8px;
}

.metric strong {
    display: block;

    font-size: 20px;
}

.metric small {
    color: #8b949e;
}

.table-wrap {
    width: 100%;

    overflow-x: auto;
    overflow-y: auto;

    max-height: 72vh;

    border:
        1px solid #30363d;

    border-radius: 7px;

    background: #0d1117;
}

table.df {
    width: max-content;
    min-width: 100%;

    border-collapse: separate;
    border-spacing: 0;

    white-space: nowrap;

    font-size: 12px;
}

table.df th {
    position: sticky;
    top: 0;

    z-index: 5;

    background: #21262d;

    color: #f0f6fc;

    padding: 8px 10px;

    border-right:
        1px solid #444c56;

    border-bottom:
        2px solid #586069;

    text-align: left;
}

table.df td {
    padding: 7px 10px;

    border-right:
        1px solid #30363d;

    border-bottom:
        1px solid #30363d;

    text-align: right;
}

table.df td:first-child {
    text-align: left;
}

table.df tbody tr:nth-child(odd) td {
    background: #0d1117;
}

table.df tbody tr:nth-child(even) td {
    background: #161b22;
}

table.df tbody tr:hover td {
    background: #263241;
}

.search {
    width: min(
        720px,
        100%
    );

    padding: 10px 12px;

    margin: 8px 0 12px;

    background: #0d1117;

    color: #e6edf3;

    border:
        1px solid #30363d;

    border-radius: 6px;
}

.columns {
    columns: 2;
}

.columns li {
    margin-bottom: 5px;
}

.document {
    white-space: pre-wrap;

    overflow: auto;

    max-height: 620px;

    background: #090c10;

    padding: 15px;

    border:
        1px solid #30363d;

    border-radius: 7px;

    line-height: 1.45;
}

.gallery {
    display: grid;

    grid-template-columns:
        repeat(
            auto-fit,
            minmax(
                330px,
                1fr
            )
        );

    gap: 16px;
}

.gallery figure {
    margin: 0;

    background: #161b22;

    border:
        1px solid #30363d;

    border-radius: 8px;

    overflow: hidden;
}

.gallery img {
    width: 100%;
    max-height: 560px;

    object-fit: contain;

    background: white;

    display: block;
}

.gallery figcaption {
    padding: 9px 11px;

    color: #8b949e;

    font-size: 12px;
}

.cards {
    display: grid;

    grid-template-columns:
        repeat(
            auto-fit,
            minmax(
                260px,
                1fr
            )
        );

    gap: 13px;
}

.card {
    display: block;

    padding: 16px;

    background: #161b22;

    border:
        1px solid #30363d;

    border-radius: 8px;

    color: #e6edf3;

    text-decoration: none;
}

.card:hover {
    border-color: #58a6ff;
}

.card span {
    display: block;

    margin-top: 4px;

    color: #8b949e;

    font-size: 13px;
}

.flow {
    display: flex;
    flex-direction: column;

    align-items: center;

    gap: 8px;

    margin: 24px auto;

    max-width: 980px;
}

.flow-node {
    width: min(
        680px,
        100%
    );

    padding: 15px 18px;

    background: #161b22;

    border:
        1px solid #30363d;

    border-radius: 8px;

    text-align: center;
}

.flow-node strong {
    display: block;

    font-size: 16px;

    color: #f0f6fc;
}

.flow-node span {
    display: block;

    margin-top: 4px;

    color: #8b949e;

    font-size: 13px;
}

.flow-arrow {
    font-size: 22px;

    color: #8b949e;
}

.flow-branch {
    display: grid;

    grid-template-columns:
        repeat(
            2,
            minmax(
                250px,
                1fr
            )
        );

    gap: 18px;

    width: 100%;
}

.domain-flow {
    display: grid;

    grid-template-columns:
        1fr auto 1fr auto 1fr;

    gap: 12px;

    align-items: center;

    margin: 20px 0;
}

.domain-box {
    padding: 18px;

    background: #161b22;

    border:
        1px solid #30363d;

    border-radius: 8px;

    text-align: center;
}

.domain-box strong {
    display: block;

    font-size: 30px;
}

.domain-box span {
    display: block;

    margin-top: 5px;

    color: #8b949e;
}

.domain-arrow {
    font-size: 28px;

    color: #8b949e;
}

.map-frame {
    width: 100%;

    height: 820px;

    border:
        1px solid #30363d;

    border-radius: 8px;

    background: white;
}

.map-frame.dual {
    height: 760px;
}

.log-header {
    display: flex;

    flex-wrap: wrap;

    gap: 8px;

    align-items: center;

    justify-content: space-between;
}

details.log {
    margin: 12px 0;

    background: #161b22;

    border:
        1px solid #30363d;

    border-radius: 7px;

    overflow: hidden;
}

details.log summary {
    padding: 12px 14px;

    cursor: pointer;

    font-weight: 600;
}

details.log pre {
    margin: 0;

    border: 0;
    border-top:
        1px solid #30363d;

    border-radius: 0;
}

.pill {
    display: inline-block;

    padding: 3px 8px;

    margin-right: 5px;

    border:
        1px solid #30363d;

    border-radius: 999px;

    color: #8b949e;

    font-size: 11px;
}

.comparison-grid {
    display: grid;

    grid-template-columns:
        repeat(
            2,
            minmax(
                0,
                1fr
            )
        );

    gap: 16px;
}

@media (
    max-width: 950px
) {
    .sidebar {
        position: relative;

        width: auto;
        height: auto;

        border-right: 0;

        border-bottom:
            1px solid #30363d;
    }

    .main-shell {
        margin-left: 0;
    }

    .flow-branch {
        grid-template-columns:
            1fr;
    }

    .domain-flow {
        grid-template-columns:
            1fr;
    }

    .domain-arrow {
        transform:
            rotate(
                90deg
            );
    }

    .comparison-grid {
        grid-template-columns:
            1fr;
    }

    .map-frame {
        height: 620px;
    }

    .columns {
        columns: 1;
    }

    main {
        padding: 14px;
    }
}


.sidebar {
    transition:
        transform 0.20s ease;
}

.main-shell {
    transition:
        margin-left 0.20s ease;
}

.sidebar-toggle {
    position: fixed;

    top: 12px;
    left: 282px;

    width: 38px;
    height: 38px;

    z-index: 500;

    border:
        1px solid #30363d;

    border-radius: 7px;

    background: #161b22;
    color: #e6edf3;

    cursor: pointer;

    font-size: 19px;

    transition:
        left 0.20s ease,
        background 0.20s ease;
}

.sidebar-toggle:hover {
    background: #21262d;
}

body.sidebar-collapsed .sidebar {
    transform:
        translateX(-100%);
}

body.sidebar-collapsed .main-shell {
    margin-left: 0;
}

body.sidebar-collapsed .sidebar-toggle {
    left: 12px;
}

@media (max-width: 950px) {

    .sidebar {
        position: fixed;

        width: 270px;
        height: 100vh;

        border-right:
            1px solid #30363d;

        border-bottom: 0;
    }

    .main-shell {
        margin-left: 0;
    }

    .sidebar-toggle {
        left: 282px;
    }

    body.sidebar-collapsed .sidebar-toggle {
        left: 12px;
    }
}


/* ==========================================================
   AJUSTE FINAL DEL SIDEBAR
   ========================================================== */

.sidebar {
    width: 240px;

    overflow-y: auto;
    overflow-x: hidden;

    scrollbar-width: none;

    padding-top: 18px;

    transition:
        transform 0.20s ease;
}

.sidebar::-webkit-scrollbar {
    display: none;
}

.sidebar-title {
    padding-right: 46px;
}

.main-shell {
    margin-left: 240px;

    transition:
        margin-left 0.20s ease;
}

.sidebar-toggle {
    position: fixed;

    top: 16px;
    left: 194px;

    width: 34px;
    height: 34px;

    z-index: 500;

    display: flex;
    align-items: center;
    justify-content: center;

    padding: 0;

    border:
        1px solid #30363d;

    border-radius: 7px;

    background: #21262d;
    color: #e6edf3;

    cursor: pointer;

    font-size: 19px;
    line-height: 1;

    box-shadow:
        0 2px 8px
        rgba(0, 0, 0, 0.25);

    transition:
        left 0.20s ease,
        background 0.20s ease;
}

.sidebar-toggle:hover {
    background: #30363d;
}

body.sidebar-collapsed .sidebar {
    transform:
        translateX(-100%);
}

body.sidebar-collapsed .main-shell {
    margin-left: 0;
}

body.sidebar-collapsed .sidebar-toggle {
    left: 14px;
}

@media (max-width: 950px) {

    .sidebar {
        position: fixed;

        width: 240px;
        height: 100vh;

        border-right:
            1px solid #30363d;

        border-bottom: 0;
    }

    .main-shell {
        margin-left: 0;
    }

    .sidebar-toggle {
        left: 194px;
    }

    body.sidebar-collapsed .sidebar-toggle {
        left: 14px;
    }
}

"""


# ============================================================
# JAVASCRIPT
# ============================================================

JS = """
<script>

document
    .querySelectorAll(
        "[data-filter]"
    )
    .forEach(
        (input) => {

            const table =
                document.getElementById(
                    input.dataset.filter
                );

            if (!table) {
                return;
            }

            input.addEventListener(
                "input",
                () => {

                    const query =
                        input.value
                            .toLowerCase();

                    table
                        .querySelectorAll(
                            "tbody tr"
                        )
                        .forEach(
                            (row) => {

                                const visible =
                                    row.innerText
                                        .toLowerCase()
                                        .includes(
                                            query
                                        );

                                row.style.display =
                                    visible
                                        ? ""
                                        : "none";
                            }
                        );
                }
            );
        }
    );


const sidebarButton =
    document.getElementById(
        "sidebar-toggle"
    );

const savedSidebarState =
    localStorage.getItem(
        "zonificacion-sidebar-collapsed"
    );

if (
    savedSidebarState
    === "true"
) {
    document.body.classList.add(
        "sidebar-collapsed"
    );
}

if (sidebarButton) {

    sidebarButton.addEventListener(
        "click",
        () => {

            document.body.classList.toggle(
                "sidebar-collapsed"
            );

            const collapsed =
                document.body
                    .classList
                    .contains(
                        "sidebar-collapsed"
                    );

            localStorage.setItem(
                "zonificacion-sidebar-collapsed",
                collapsed
            );
        }
    );
}

</script>
"""


# ============================================================
# HTML BASE
# ============================================================


def escape(
    value: object,
) -> str:
    return html.escape(str(value))


def relative_url(
    path: Path,
) -> str:
    return os.path.relpath(
        path,
        OUT,
    ).replace(
        os.sep,
        "/",
    )


def sidebar(
    active_page: str,
) -> str:
    links = []

    for (
        filename,
        activity,
        label,
    ) in NAV_ITEMS:
        active_class = " active" if filename == active_page else ""

        links.append(
            f"""
<a
    class="nav-item{active_class}"
    href="{escape(filename)}"
>
<strong>
{escape(activity)}
</strong>

<span>
{escape(label)}
</span>
</a>
"""
        )

    return f"""
<aside class="sidebar">

<div class="sidebar-title">

Zonificacion Maule

<span class="sidebar-subtitle">
Explorador del pipeline
</span>

</div>

{"".join(links)}

</aside>
"""


def page(
    title: str,
    body: str,
    active_page: str,
    subtitle: str = "",
) -> str:
    return f"""
<!doctype html>

<html lang="es">

<head>

<meta charset="utf-8">

<meta
    name="viewport"
    content="width=device-width,initial-scale=1"
>

<title>
{escape(title)}
</title>

<style>
{CSS}
</style>

</head>

<body>


<button
    id="sidebar-toggle"
    class="sidebar-toggle"
    type="button"
    title="Mostrar u ocultar menu"
    aria-label="Mostrar u ocultar menu"
>
&#9776;
</button>

{sidebar(active_page)}

<div class="main-shell">

<header>

<strong>
{escape(title)}
</strong>

<br>

<span>
{escape(subtitle)}
</span>

</header>

<main>

{body}

</main>

</div>

{JS}

</body>

</html>
"""


def write_page(
    filename: str,
    title: str,
    body: str,
    subtitle: str = "",
) -> None:
    path = OUT / filename

    path.write_text(
        page(
            title,
            body,
            filename,
            subtitle,
        ),
        encoding="utf-8",
    )

    print(
        "OK:",
        path.relative_to(ROOT),
    )


def missing_block(
    path: Path,
) -> str:
    try:
        shown_path = path.relative_to(ROOT)

    except ValueError:
        shown_path = path

    return f"""
<div class="note warning">

<strong>
Archivo no encontrado
</strong>

<p>
<code>
{escape(shown_path)}
</code>
</p>

<p>
La pagina continua generandose
para no interrumpir el resto
del explorador.
</p>

</div>
"""


# ============================================================
# TABLAS
# ============================================================


def remove_geometry_for_display(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    bool,
]:
    geometry_present = "geometry" in df.columns

    if geometry_present:
        df = df.drop(columns=["geometry"])

    return (
        df,
        geometry_present,
    )


def dataframe_block(
    df: pd.DataFrame,
    table_id: str,
    path: Path,
    total_rows: int | None,
    total_cols: int,
    description: str,
) -> str:
    (
        display_df,
        geometry_hidden,
    ) = remove_geometry_for_display(df.copy())

    table = display_df.to_html(
        index=False,
        border=0,
        classes="df",
        table_id=table_id,
        float_format=lambda value: f"{value:.7g}",
    )

    columns = "".join(
        (f"<li><code>{escape(column)}</code>: {escape(dtype)}</li>")
        for column, dtype in df.dtypes.items()
    )

    row_text = f"{total_rows:,}" if total_rows is not None else "N/D"

    geometry_note = ""

    if geometry_hidden:
        geometry_note = """
<p>
La columna <code>geometry</code>
existe en el dataset pero se oculta
de esta tabla porque su representacion
binaria no es util para lectura humana.
La geometria se utiliza en los mapas.
</p>
"""

    return f"""
<div class="metrics">

<div class="metric">
<strong>
{row_text}
</strong>
<small>
filas reales
</small>
</div>

<div class="metric">
<strong>
{total_cols}
</strong>
<small>
columnas reales
</small>
</div>

<div class="metric">
<strong>
{len(display_df)}
</strong>
<small>
filas mostradas
</small>
</div>

</div>

<div class="note">

<strong>
Archivo original:
</strong>

<code>
{escape(path.relative_to(ROOT))}
</code>

<p>
{escape(description)}
</p>

{geometry_note}

<details>

<summary>
<strong>
Ver columnas y tipos
</strong>
</summary>

<ul class="columns">
{columns}
</ul>

</details>

</div>

<input
    class="search"
    type="search"
    data-filter="{escape(table_id)}"
    placeholder="Filtrar filas visibles..."
>

<div class="table-wrap">

{table}

</div>
"""


# ============================================================
# PARQUET
# ============================================================


def parquet_preview(
    path: Path,
    table_id: str,
    limit: int = 200,
) -> str:
    if not path.exists():
        return missing_block(path)

    parquet = pq.ParquetFile(path)

    total_rows = parquet.metadata.num_rows

    total_cols = parquet.metadata.num_columns

    if total_rows == 0:
        return f"""
<div class="note success">

<strong>
Parquet valido sin filas.
</strong>

<p>
<code>
{escape(path.relative_to(ROOT))}
</code>
</p>

</div>
"""

    batch = next(parquet.iter_batches(batch_size=limit))

    df = batch.to_pandas()

    return dataframe_block(
        df=df,
        table_id=table_id,
        path=path,
        total_rows=total_rows,
        total_cols=total_cols,
        description=(
            "Vista HTML generada "
            "a partir del Parquet. "
            "Solo se leen las primeras "
            f"{len(df)} filas para "
            "visualizacion. "
            "El archivo original "
            "no se modifica."
        ),
    )


# ============================================================
# CSV
# ============================================================


def count_csv_rows(
    path: Path,
) -> int | None:
    try:
        with path.open(
            "r",
            encoding="utf-8",
            errors="replace",
        ) as file:
            line_count = sum(1 for _ in file)

    except OSError:
        return None

    if line_count == 0:
        return 0

    return max(
        line_count - 1,
        0,
    )


def csv_preview(
    path: Path,
    table_id: str,
    limit: int = 300,
) -> str:
    if not path.exists():
        return missing_block(path)

    try:
        df = pd.read_csv(
            path,
            nrows=limit,
        )

    except pd.errors.EmptyDataError:
        return f"""
<div class="note success">

<strong>
CSV existente sin registros
</strong>

<p>
<code>
{escape(path.relative_to(ROOT))}
</code>
</p>

<p>
No existen filas tabulares
para mostrar. En archivos de
missing, errores o incidencias,
esto puede representar cero casos.
</p>

</div>
"""

    return dataframe_block(
        df=df,
        table_id=table_id,
        path=path,
        total_rows=(count_csv_rows(path)),
        total_cols=len(df.columns),
        description=("Vista previa del CSV."),
    )


def dataset_preview(
    path: Path,
    table_id: str,
    limit: int = 200,
) -> str:
    suffix = path.suffix.lower()

    if suffix == ".parquet":
        return parquet_preview(
            path,
            table_id,
            limit,
        )

    if suffix == ".csv":
        return csv_preview(
            path,
            table_id,
            limit,
        )

    return missing_block(path)


# ============================================================
# JSON Y TEXTO
# ============================================================


def render_json(
    path: Path,
) -> str:
    if not path.exists():
        return ""

    raw = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    try:
        data = json.loads(raw)

        text = json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        )

    except json.JSONDecodeError:
        text = raw

    return f"""
<details class="log">

<summary>
JSON: {escape(path.name)}
</summary>

<pre class="document">
{escape(text)}
</pre>

</details>
"""


def render_text(
    path: Path,
) -> str:
    if not path.exists():
        return ""

    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    return f"""
<details class="log">

<summary>
{escape(path.name)}
</summary>

<pre class="document">
{escape(text)}
</pre>

</details>
"""


# ============================================================
# LOGS
# ============================================================


def tail_lines(
    path: Path,
    limit: int = 350,
) -> str:
    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines()

    if len(lines) <= limit:
        return text

    tail = "\n".join(lines[-limit:])

    return f"[Se muestran las ultimas {limit} lineas de {len(lines)}]\n\n{tail}"


def render_logs(
    log_paths: list[Path],
) -> str:
    existing = [path for path in log_paths if path.exists()]

    if not existing:
        return """
<div class="note warning">

<strong>
Log de terminal persistido:
no disponible.
</strong>

<p>
No se fabrican logs retroactivamente.
La evidencia disponible para esta actividad
corresponde a CSV, JSON, reportes,
metadata y figuras del run.
</p>

</div>
"""

    parts = []

    for path in existing:
        text = tail_lines(path)

        url = relative_url(path)

        parts.append(
            f"""
<details class="log">

<summary>

<div class="log-header">

<span>
{escape(path.name)}
</span>

<a
    href="{escape(url)}"
    target="_blank"
>
Abrir log completo
</a>

</div>

</summary>

<pre class="document">
{escape(text)}
</pre>

</details>
"""
        )

    return "\n".join(parts)


# ============================================================
# RUN FILES
# ============================================================


def render_run_files(
    run_dir: Path,
    prefix: str,
) -> str:
    if not run_dir.exists():
        return missing_block(run_dir)

    parts: list[str] = []

    for index, path in enumerate(sorted(run_dir.glob("*.csv"))):
        parts.append(
            f"""
<h3>
{escape(path.name)}
</h3>
"""
        )

        parts.append(
            csv_preview(
                path,
                (f"{prefix}_csv_{index}"),
            )
        )

    for path in sorted(run_dir.glob("*.json")):
        parts.append(render_json(path))

    for path in sorted(run_dir.glob("*.md")):
        parts.append(render_text(path))

    if not parts:
        return """
<div class="note">
No se encontraron CSV, JSON
o reportes en la raiz del run.
</div>
"""

    return "\n".join(parts)


# ============================================================
# MESES A1.2
# ============================================================


def render_month_links(
    months_dir: Path,
) -> str:
    if not months_dir.exists():
        return ""

    cards = []

    for month_dir in sorted(path for path in months_dir.iterdir() if path.is_dir()):
        qa = month_dir / "qa.csv"

        metadata = month_dir / "metadata.json"

        links = []

        if qa.exists():
            links.append(
                f"""
<a
href="{escape(relative_url(qa))}"
target="_blank"
>
qa.csv
</a>
"""
            )

        if metadata.exists():
            links.append(
                f"""
<a
href="{escape(relative_url(metadata))}"
target="_blank"
>
metadata.json
</a>
"""
            )

        cards.append(
            f"""
<div class="card">

<strong>
{escape(month_dir.name)}
</strong>

<span>
{" | ".join(links)}
</span>

</div>
"""
        )

    return f"""
<div class="cards">
{"".join(cards)}
</div>
"""


# ============================================================
# GALERIA
# ============================================================


def gallery(
    directory: Path,
) -> str:
    if not directory.exists():
        return missing_block(directory)

    images: list[Path] = []

    for pattern in (
        "*.png",
        "*.jpg",
        "*.jpeg",
        "*.webp",
    ):
        images.extend(directory.rglob(pattern))

    images = sorted(set(images))

    if not images:
        return """
<div class="note">
No existen imagenes en esta etapa.
</div>
"""

    cards = []

    for image_path in images:
        url = relative_url(image_path)

        cards.append(
            f"""
<figure>

<a
href="{escape(url)}"
target="_blank"
>

<img
src="{escape(url)}"
loading="lazy"
alt="{escape(image_path.name)}"
>

</a>

<figcaption>
{escape(image_path.relative_to(ROOT))}
</figcaption>

</figure>
"""
        )

    return '<div class="gallery">' + "".join(cards) + "</div>"


# ============================================================
# DOMINIO ESPACIAL
# ============================================================


def spatial_grid_block() -> str:
    return """
<div class="domain-flow">

<div class="domain-box">
<strong>353</strong>
<span>
celdas nativas ERA5-Land de soporte
que intersectan la Region del Maule
</span>
</div>

<div class="domain-arrow">
->
</div>

<div class="domain-box">
<strong>302</strong>
<span>
celdas de analisis espacial cuyo centro
nativo ERA5-Land se encuentra dentro
del limite SUBDERE
</span>
</div>

</div>

<div class="metrics">

<div class="metric">
<strong>51</strong>
<small>
celdas de borde excluidas al aplicar
el criterio del centro de la celda
</small>
</div>

</div>

<div class="note">

<strong>
Resultado de Act. 1.1:
</strong>

<p>
La grilla de soporte contiene 353 celdas
ERA5-Land que intersectan Maule.
</p>

<p>
Al exigir que el centro nativo de la celda
se encuentre dentro del limite SUBDERE,
el dominio espacial queda en 302 celdas.
</p>

<p>
En esta actividad todavia no se evalua
la disponibilidad de las variables climaticas.
</p>

</div>
"""


def climate_domain_block() -> str:
    return """
<div class="domain-flow">

<div class="domain-box">
<strong>302</strong>
<span>
celdas espaciales recibidas
desde Act. 1.1
</span>
</div>

<div class="domain-arrow">
->
</div>

<div class="domain-box">
<strong>2</strong>
<span>
celdas con ausencia persistente
de datos ERA5-Land
</span>
</div>

<div class="domain-arrow">
->
</div>

<div class="domain-box">
<strong>300</strong>
<span>
celdas del dominio climatico final
</span>
</div>

</div>

<div class="note">

<strong>
Celdas excluidas durante el QA de Act. 1.2:
</strong>

<p>
<code>ERA5_r1252_c1077</code>
</p>

<p>
<code>ERA5_r1256_c1074</code>
</p>

<p>
No se imputaron valores.
Estas dos celdas se excluyen del dominio
climatico utilizado posteriormente.
</p>

</div>
"""


def spatial_overview_block() -> str:
    return """
<div class="domain-flow">

<div class="domain-box">
<strong>353</strong>
<span>
soporte espacial inicial
</span>
</div>

<div class="domain-arrow">
->
</div>

<div class="domain-box">
<strong>302</strong>
<span>
dominio espacial, Act. 1.1
</span>
</div>

<div class="domain-arrow">
->
</div>

<div class="domain-box">
<strong>300</strong>
<span>
dominio climatico, Act. 1.2
</span>
</div>

</div>

<div class="note">

<strong>
Secuencia:
</strong>

<p>
Act. 1.1 define el dominio espacial:
353 celdas de soporte pasan a 302 celdas
segun el criterio del centro nativo ERA5-Land.
</p>

<p>
Act. 1.2 evalua disponibilidad climatica:
de las 302 celdas, dos presentan ausencia
persistente y el dominio climatico queda en 300.
</p>

<p>
Act. 1.3 utiliza esas 300 celdas para
la extraccion completa 1991-2020.
</p>

</div>
"""


# ============================================================
# DESCUBRIMIENTO DE LIMITES
# ============================================================


def find_vector_file(
    keywords: tuple[str, ...],
) -> Path | None:
    valid_suffixes = {
        ".shp",
        ".gpkg",
        ".geojson",
    }

    matches = []

    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in valid_suffixes:
            continue

        path_text = str(path).lower()

        if all(keyword.lower() in path_text for keyword in keywords):
            matches.append(path)

    if not matches:
        return None

    return min(matches)


def select_maule(
    gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    if len(gdf) == 1:
        return gdf.copy()

    for column in gdf.columns:
        if column == "geometry":
            continue

        series = gdf[column]

        if not (
            pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
        ):
            continue

        mask = series.astype(str).str.contains(
            "maule",
            case=False,
            na=False,
        )

        if mask.any():
            return gdf[mask].copy()

    return gdf.copy()


def discover_subdere() -> Path | None:
    explicit_candidates = [
        (ROOT / "74_limites_dpa_2022/" / "REGIONES/" / "REGIONES_v1.shp"),
        (
            ROOT
            / "data/reference/"
            / "subdere_dpa_2023/"
            / "REGIONES/"
            / "REGIONES_v1.shp"
        ),
    ]

    for path in explicit_candidates:
        if path.exists():
            return path

    found = find_vector_file(("subdere",))

    return found


def discover_gaul() -> Path | None:
    for keywords in (
        ("gaul",),
        (
            "fao",
            "gaul",
        ),
    ):
        found = find_vector_file(keywords)

        if found is not None:
            return found

    return None


# ============================================================
# MAPA SUBDERE VS GAUL
# ============================================================


def generate_boundary_map() -> tuple[
    Path | None,
    dict[str, object],
]:
    info: dict[
        str,
        object,
    ] = {
        "subdere": None,
        "gaul": None,
        "difference_cells": None,
    }

    subdere_path = discover_subdere()

    gaul_path = discover_gaul()

    if subdere_path is None:
        return (
            None,
            info,
        )

    info["subdere"] = str(subdere_path.relative_to(ROOT))

    subdere = select_maule(gpd.read_file(subdere_path))

    subdere = subdere.to_crs("EPSG:4326")

    if GRID.exists():
        grid = gpd.read_parquet(GRID)

        if grid.crs is None:
            grid = grid.set_crs("EPSG:4326")

        grid = grid.to_crs("EPSG:4326")

    else:
        grid = None

    bounds = subdere.total_bounds

    minx, miny, maxx, maxy = bounds

    fmap = folium.Map(
        location=[
            (miny + maxy) / 2,
            (minx + maxx) / 2,
        ],
        zoom_start=7,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    fmap.fit_bounds(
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

    Fullscreen().add_to(fmap)

    folium.GeoJson(
        subdere,
        name=("SUBDERE: limite final"),
        show=True,
        style_function=lambda _feature: {
            "fillColor": "#377eb8",
            "fillOpacity": 0.08,
            "color": "#377eb8",
            "weight": 3,
        },
    ).add_to(fmap)

    if grid is not None:
        folium.GeoJson(
            grid[
                [
                    "pixel_id",
                    "geometry",
                ]
            ],
            name=("Grilla ERA5: 302 celdas"),
            show=True,
            style_function=lambda _feature: {
                "fillColor": "#ffffff",
                "fillOpacity": 0.02,
                "color": "#555555",
                "weight": 0.8,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["pixel_id"],
                aliases=["Pixel"],
            ),
        ).add_to(fmap)

    if gaul_path is not None:
        info["gaul"] = str(gaul_path.relative_to(ROOT))

        gaul = select_maule(gpd.read_file(gaul_path))

        gaul = gaul.to_crs("EPSG:4326")

        folium.GeoJson(
            gaul,
            name=("FAO GAUL: prototipo"),
            show=True,
            style_function=lambda _feature: {
                "fillColor": "#ff7f00",
                "fillOpacity": 0.05,
                "color": "#ff7f00",
                "weight": 3,
            },
        ).add_to(fmap)

        if (
            grid is not None
            and "longitude" in grid.columns
            and "latitude" in grid.columns
        ):
            points = gpd.GeoSeries(
                [
                    Point(
                        longitude,
                        latitude,
                    )
                    for longitude, latitude in zip(
                        grid["longitude"],
                        grid["latitude"],
                        strict=True,
                    )
                ],
                crs="EPSG:4326",
            )

            subdere_geom = subdere.geometry.union_all()

            gaul_geom = gaul.geometry.union_all()

            inside_subdere = points.within(subdere_geom)

            inside_gaul = points.within(gaul_geom)

            difference_mask = inside_subdere != inside_gaul

            difference = grid[difference_mask].copy()

            info["difference_cells"] = len(difference)

            if not difference.empty:
                folium.GeoJson(
                    difference[
                        [
                            "pixel_id",
                            "geometry",
                        ]
                    ],
                    name=("Celdas con clasificacion de limite diferente"),
                    show=True,
                    style_function=lambda _feature: {
                        "fillColor": "#f85149",
                        "fillOpacity": 0.8,
                        "color": "#8b0000",
                        "weight": 2,
                    },
                    tooltip=folium.GeoJsonTooltip(
                        fields=["pixel_id"],
                        aliases=["Pixel afectado"],
                    ),
                ).add_to(fmap)

    folium.LayerControl(
        collapsed=False,
    ).add_to(fmap)

    output = OUT / MAP_BOUNDARIES

    fmap.save(output)

    return (
        output,
        info,
    )


# ============================================================
# CLUSTER LABEL HELPERS
# ============================================================


def find_cluster_column(
    columns: list[str],
    method: str,
    k: int,
) -> str | None:
    lookup = {str(column).lower(): str(column) for column in columns}

    candidates = [
        f"{method}_k{k}",
        f"{method}{k}",
        f"{method}_{k}",
        f"cluster_k{k}",
        f"cluster_{k}",
        f"k{k}",
    ]

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def align_labels(
    reference: np.ndarray,
    other: np.ndarray,
) -> tuple[
    np.ndarray,
    dict[int, int],
]:
    reference_labels = np.unique(reference)

    other_labels = np.unique(other)

    matrix = np.zeros(
        (
            len(reference_labels),
            len(other_labels),
        ),
        dtype=int,
    )

    for i, reference_label in enumerate(reference_labels):
        for j, other_label in enumerate(other_labels):
            matrix[
                i,
                j,
            ] = np.sum((reference == reference_label) & (other == other_label))

    row_ind, col_ind = linear_sum_assignment(-matrix)

    mapping = {
        int(other_labels[col]): int(reference_labels[row])
        for row, col in zip(
            row_ind,
            col_ind,
            strict=True,
        )
    }

    aligned = np.array(
        [
            mapping.get(
                int(value),
                int(value),
            )
            for value in other
        ]
    )

    return (
        aligned,
        mapping,
    )


PALETTE = [
    "#e41a1c",
    "#377eb8",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#ffff33",
    "#a65628",
    "#f781bf",
    "#999999",
    "#00bcd4",
]


def cluster_color(
    label: object,
) -> str:
    try:
        index = int(label) - 1

    except (
        TypeError,
        ValueError,
    ):
        index = 0

    index = max(
        index,
        0,
    )

    return PALETTE[index % len(PALETTE)]


# ============================================================
# ROOK
# ============================================================


def add_rook_layer(
    target_map: folium.Map,
    base: gpd.GeoDataFrame,
    name: str,
) -> None:
    rook_gdf = base.set_index(
        "pixel_id",
        drop=False,
    )

    weights = Rook.from_dataframe(
        rook_gdf,
        use_index=True,
        silence_warnings=True,
    )

    layer = folium.FeatureGroup(
        name=name,
        show=False,
    )

    points = {
        row.pixel_id: row.geometry.representative_point() for row in base.itertuples()
    }

    drawn: set[tuple[str, str]] = set()

    for (
        pixel_id,
        neighbors,
    ) in weights.neighbors.items():
        for neighbor in neighbors:
            edge = tuple(
                sorted(
                    (
                        str(pixel_id),
                        str(neighbor),
                    )
                )
            )

            if edge in drawn:
                continue

            drawn.add(edge)

            p1 = points[pixel_id]

            p2 = points[neighbor]

            folium.PolyLine(
                locations=[
                    [
                        p1.y,
                        p1.x,
                    ],
                    [
                        p2.y,
                        p2.x,
                    ],
                ],
                color="#111111",
                weight=1,
                opacity=0.48,
            ).add_to(layer)

    layer.add_to(target_map)


# ============================================================
# BASE M0
# ============================================================


def prepare_cluster_data() -> tuple[
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
]:
    hac = gpd.read_file(HAC_GPKG)

    skater = gpd.read_file(SKATER_GPKG)

    if hac.crs is None:
        hac = hac.set_crs("EPSG:4326")

    if skater.crs is None:
        skater = skater.set_crs(hac.crs)

    hac = hac.to_crs("EPSG:4326").sort_values("pixel_id").reset_index(drop=True)

    skater = skater.to_crs("EPSG:4326").sort_values("pixel_id").reset_index(drop=True)

    if not np.array_equal(
        hac["pixel_id"].to_numpy(),
        skater["pixel_id"].to_numpy(),
    ):
        raise RuntimeError("HAC y SKATER no contienen los mismos pixel_id.")

    return (
        hac,
        skater,
    )


# ============================================================
# DOMINIO EN MAPA
# ============================================================


def add_domain_layer(
    target_map: folium.Map,
    base: gpd.GeoDataFrame,
) -> None:
    folium.GeoJson(
        base[
            [
                "pixel_id",
                "geometry",
            ]
        ],
        name=("Dominio M0: 300 celdas"),
        show=True,
        style_function=lambda _feature: {
            "fillColor": "#ffffff",
            "fillOpacity": 0.01,
            "color": "#555555",
            "weight": 0.7,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["pixel_id"],
            aliases=["Pixel"],
        ),
    ).add_to(target_map)


# ============================================================
# COMPARADOR DUAL HAC / SKATER
# ============================================================


def generate_dual_cluster_map() -> tuple[
    Path | None,
    pd.DataFrame,
]:
    if not HAC_GPKG.exists() or not SKATER_GPKG.exists():
        return (
            None,
            pd.DataFrame(),
        )

    print("Generando comparador HAC / SKATER...")

    hac, skater = prepare_cluster_data()

    base = hac[
        [
            "pixel_id",
            "geometry",
        ]
    ].copy()

    (
        minx,
        miny,
        maxx,
        maxy,
    ) = hac.total_bounds

    center = [
        (miny + maxy) / 2,
        (minx + maxx) / 2,
    ]

    dual = DualMap(
        location=center,
        zoom_start=7,
        tiles="OpenStreetMap",
    )

    dual.m1.fit_bounds(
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

    dual.m2.fit_bounds(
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

    add_domain_layer(
        dual.m1,
        base,
    )

    add_domain_layer(
        dual.m2,
        base,
    )

    add_rook_layer(
        dual.m1,
        base,
        "Vecindad Rook",
    )

    add_rook_layer(
        dual.m2,
        base,
        "Vecindad Rook",
    )

    hac_columns = [str(column) for column in hac.columns]

    skater_columns = [str(column) for column in skater.columns]

    comparison_rows = []

    for k in range(
        2,
        11,
    ):
        hac_column = find_cluster_column(
            hac_columns,
            "hac",
            k,
        )

        skater_column = find_cluster_column(
            skater_columns,
            "skater",
            k,
        )

        if hac_column is None or skater_column is None:
            continue

        hac_labels = hac[hac_column].astype(int).to_numpy()

        skater_labels = skater[skater_column].astype(int).to_numpy()

        aligned, mapping = align_labels(
            hac_labels,
            skater_labels,
        )

        agreement = hac_labels == aligned

        n_agree = int(agreement.sum())

        n_disagree = int(len(agreement) - n_agree)

        pct_agree = 100 * n_agree / len(agreement)

        comparison_rows.append(
            {
                "k": k,
                "coinciden": n_agree,
                "difieren": n_disagree,
                "coincidencia_pct": (
                    round(
                        pct_agree,
                        2,
                    )
                ),
                "relabel_skater_a_hac": (str(mapping)),
            }
        )

        hac_data = (
            hac[
                [
                    "pixel_id",
                    hac_column,
                    "geometry",
                ]
            ]
            .copy()
            .rename(columns={hac_column: "cluster"})
        )

        folium.GeoJson(
            hac_data,
            name=f"HAC: K={k}",
            show=(k == 2),
            style_function=lambda feature: {
                "fillColor": cluster_color(feature["properties"]["cluster"]),
                "fillOpacity": 0.72,
                "color": "#202020",
                "weight": 0.8,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "pixel_id",
                    "cluster",
                ],
                aliases=[
                    "Pixel",
                    "Cluster HAC",
                ],
            ),
        ).add_to(dual.m1)

        skater_data = skater[
            [
                "pixel_id",
                skater_column,
                "geometry",
            ]
        ].copy()

        skater_data["cluster_original"] = skater_labels

        skater_data["cluster_alineado"] = aligned

        folium.GeoJson(
            skater_data,
            name=(f"SKATER: K={k}"),
            show=(k == 2),
            style_function=lambda feature: {
                "fillColor": cluster_color(feature["properties"]["cluster_alineado"]),
                "fillOpacity": 0.72,
                "color": "#202020",
                "weight": 0.8,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "pixel_id",
                    "cluster_original",
                    "cluster_alineado",
                ],
                aliases=[
                    "Pixel",
                    "Cluster SKATER original",
                    "Cluster SKATER alineado",
                ],
            ),
        ).add_to(dual.m2)

        print(f"K={k}: {n_agree} coinciden, {n_disagree} difieren.")

    folium.LayerControl(
        collapsed=False,
    ).add_to(dual.m1)

    folium.LayerControl(
        collapsed=False,
    ).add_to(dual.m2)

    output = OUT / MAP_DUAL

    dual.save(output)

    comparison = pd.DataFrame(comparison_rows)

    comparison.to_csv(
        OUT / "comparacion_visual_hac_skater.csv",
        index=False,
    )

    return (
        output,
        comparison,
    )


# ============================================================
# MAPA DE DIFERENCIAS
# ============================================================


def generate_difference_map() -> Path | None:
    if not HAC_GPKG.exists() or not SKATER_GPKG.exists():
        return None

    hac, skater = prepare_cluster_data()

    (
        minx,
        miny,
        maxx,
        maxy,
    ) = hac.total_bounds

    fmap = folium.Map(
        location=[
            (miny + maxy) / 2,
            (minx + maxx) / 2,
        ],
        zoom_start=7,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    fmap.fit_bounds(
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

    Fullscreen().add_to(fmap)

    base = hac[
        [
            "pixel_id",
            "geometry",
        ]
    ].copy()

    add_domain_layer(
        fmap,
        base,
    )

    add_rook_layer(
        fmap,
        base,
        "Vecindad Rook",
    )

    hac_columns = [str(column) for column in hac.columns]

    skater_columns = [str(column) for column in skater.columns]

    for k in range(
        2,
        11,
    ):
        hac_column = find_cluster_column(
            hac_columns,
            "hac",
            k,
        )

        skater_column = find_cluster_column(
            skater_columns,
            "skater",
            k,
        )

        if hac_column is None or skater_column is None:
            continue

        hac_labels = hac[hac_column].astype(int).to_numpy()

        skater_labels = skater[skater_column].astype(int).to_numpy()

        aligned, _mapping = align_labels(
            hac_labels,
            skater_labels,
        )

        difference = hac[
            [
                "pixel_id",
                "geometry",
            ]
        ].copy()

        difference["hac_cluster"] = hac_labels

        difference["skater_original"] = skater_labels

        difference["skater_alineado"] = aligned

        difference["resultado"] = np.where(
            hac_labels == aligned,
            "Coincide",
            "Difiere",
        )

        n_disagree = int(np.sum(hac_labels != aligned))

        folium.GeoJson(
            difference,
            name=(f"K={k}: {n_disagree} diferencias"),
            show=(k == 2),
            style_function=lambda feature: {
                "fillColor": (
                    "#f85149"
                    if (feature["properties"]["resultado"] == "Difiere")
                    else "#d0d7de"
                ),
                "fillOpacity": (
                    0.82 if (feature["properties"]["resultado"] == "Difiere") else 0.18
                ),
                "color": "#444444",
                "weight": 0.7,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "pixel_id",
                    "hac_cluster",
                    "skater_original",
                    "skater_alineado",
                    "resultado",
                ],
                aliases=[
                    "Pixel",
                    "HAC",
                    "SKATER original",
                    "SKATER alineado",
                    "Comparacion",
                ],
            ),
        ).add_to(fmap)

    folium.LayerControl(
        collapsed=False,
    ).add_to(fmap)

    output = OUT / MAP_DIFFERENCES

    fmap.save(output)

    return output


# ============================================================
# INDICE
# ============================================================


def build_index_page() -> None:
    body = f"""
<h1>
Explorador del pipeline
</h1>

<div class="note">

Esta interfaz permite seguir
la transformacion real de los datos
desde la grilla espacial hasta
HAC-Ward y SKATER.

Los Parquet, CSV, JSON, GeoPackage,
logs y figuras originales no se modifican.

</div>

<h2>
Flujo de trabajo
</h2>

<div class="flow">

<a
class="flow-node"
href="{PAGE_GRID}"
>

<strong>
Act. 1.1: Grilla espacial
</strong>

<span>
353 celdas de soporte,
302 celdas de analisis
</span>

</a>

<div class="flow-arrow">
↓
</div>

<a
class="flow-node"
href="{PAGE_RAW}"
>

<strong>
Act. 1.2 y 1.3: ERA5-Land
</strong>

<span>
302 celdas espaciales,
300 celdas climaticas,
3.287.400 observaciones diarias
</span>

</a>

<div class="flow-arrow">
↓
</div>

<a
class="flow-node"
href="{PAGE_PROCESSED}"
>

<strong>
Act. 1.4: Preprocesamiento
</strong>

<span>
conversiones fisicas,
variables derivadas y QA
</span>

</a>

<div class="flow-arrow">
↓
</div>

<a
class="flow-node"
href="{PAGE_FEATURES}"
>

<strong>
Act. 1.5: Matriz climatologica M0
</strong>

<span>
300 celdas,
15 descriptores climaticos
</span>

</a>

<div class="flow-arrow">
↓
</div>

<a
class="flow-node"
href="{PAGE_REDUNDANCY}"
>

<strong>
Act. 2.1: Redundancia
</strong>

<span>
diagnostico de correlaciones
y seleccion de variables
</span>

</a>

<div class="flow-arrow">
↓
</div>

<a
class="flow-node"
href="{PAGE_SELECTED}"
>

<strong>
Act. 2.1: 7 variables
</strong>

<span>
matriz climatica seleccionada
en unidades fisicas
</span>

</a>

<div class="flow-arrow">
↓
</div>

<a
class="flow-node"
href="{PAGE_ZSCORE}"
>

<strong>
Act. 2.1: Estandarizacion
</strong>

<span>
z-score
</span>

</a>

<div class="flow-arrow">
↓
</div>

<a
class="flow-node"
href="{PAGE_PCA}"
>

<strong>
Act. 2.2: PCA
</strong>

<span>
PC1, PC2 y PC3,
95.31 % de varianza acumulada
</span>

</a>

<div class="flow-arrow">
↓
</div>

<div class="flow-branch">

<a
class="flow-node"
href="{PAGE_HAC}"
>

<strong>
Act. 2.3: HAC-Ward
</strong>

<span>
clustering no restringido,
K de 2 a 10
</span>

</a>

<a
class="flow-node"
href="{PAGE_SKATER}"
>

<strong>
Act. 2.4: SKATER
</strong>

<span>
regionalizacion con vecindad Rook,
K de 2 a 10
</span>

</a>

</div>

<div class="flow-arrow">
↓
</div>

<a
class="flow-node"
href="{PAGE_MAP}"
>

<strong>
Comparacion espacial
</strong>

<span>
HAC, SKATER, Rook
y diferencias por K
</span>

</a>

</div>

<h2>
Dominio espacial
</h2>

{spatial_overview_block()}
"""

    write_page(
        PAGE_INDEX,
        "Zonificacion Maule",
        body,
        ("Explorador visual de datos y resultados"),
    )


# ============================================================
# ACT. 1.1
# ============================================================


def build_grid_page() -> None:
    (
        boundary_map,
        boundary_info,
    ) = generate_boundary_map()

    body = f"""
<h1>
Act. 1.1: Grilla espacial ERA5-Land
</h1>

<div class="note">

La grilla utiliza la geometria nativa
de ERA5-Land y conserva un identificador
estable <code>pixel_id</code>.

El criterio final utiliza el centro
del pixel ERA5-Land respecto del
limite administrativo de Maule.

</div>

<h2>
Construccion del dominio espacial
</h2>

{spatial_grid_block()}

<h2>
Dataset almacenado
</h2>

{
        dataset_preview(
            GRID,
            "grid_table",
        )
    }

<h2>
Figura
</h2>

{gallery(A11_RUN / "figures")}
"""

    original_map = first_existing(
        "outputs/runs/oe1/act_1_1/grid_era5_15d0718/maps/grid_era5_interactivo.html",
        "outputs/maps/grid_era5_interactivo.html",
    )

    if original_map.exists():
        body += f"""
<h2>
Mapa original de Act. 1.1
</h2>

<iframe
class="map-frame"
src="{escape(relative_url(original_map))}"
>
</iframe>
"""

    body += """
<h2>
SUBDERE 2023 y FAO GAUL
</h2>

<div class="note">

La fuente final del limite administrativo
es SUBDERE.

FAO GAUL corresponde a una fuente
administrativa global utilizada durante
el prototipo y disponible como referencia.

La comparacion se genera solamente
si ambos archivos existen actualmente
en el repositorio.

</div>
"""

    if boundary_map is None:
        body += """
<div class="note warning">

No se encontro suficiente informacion
para construir automaticamente
el comparador de limites.

SUBDERE o GAUL puede no estar disponible
actualmente como archivo local.

</div>
"""

    else:
        body += f"""
<div class="metrics">

<div class="metric">

<strong>
SUBDERE
</strong>

<small>
{escape(boundary_info["subdere"])}
</small>

</div>

<div class="metric">

<strong>
{
            (
                boundary_info["difference_cells"]
                if boundary_info["difference_cells"] is not None
                else "N/D"
            )
        }
</strong>

<small>
celdas del grid almacenado
con clasificacion diferente
entre limites
</small>

</div>

</div>

<iframe
class="map-frame"
src="{escape(boundary_map.name)}"
>
</iframe>
"""

        if boundary_info["gaul"] is None:
            body += """
<div class="note warning">

Se encontro SUBDERE,
pero no se encontro
un archivo GAUL local.

Por eso el mapa muestra
SUBDERE y la grilla,
pero no la comparacion completa.

</div>
"""

    body += """
<h2>
Log de terminal
</h2>

<div class="note warning">

No existe un log persistido
especifico de Act. 1.1.

La evidencia disponible corresponde
al dataset espacial, figura,
mapa interactivo y versionado Git.

</div>
"""

    write_page(
        PAGE_GRID,
        "Act. 1.1: Grilla ERA5-Land",
        body,
        ("Definicion del dominio espacial canonico"),
    )


# ============================================================
# ACT. 1.2 Y 1.3
# ============================================================


def build_raw_page() -> None:
    body = f"""
<h1>
Act. 1.2 y 1.3: ERA5-Land RAW
</h1>

<div class="note">

Estas dos actividades cumplen funciones distintas.

Act. 1.2 valida la disponibilidad de ERA5-Land
sobre las 302 celdas espaciales definidas
en Act. 1.1.

Act. 1.3 utiliza el dominio climatico resultante
para realizar la extraccion productiva 1991-2020.

</div>

<h2>
Act. 1.2: piloto, QA y dominio climatico
</h2>

{climate_domain_block()}

<h3>
QA anual 2024
</h3>

{
        render_run_files(
            A12_RUN,
            "a12",
        )
    }

<h3>
Archivos mensuales de QA
</h3>

{render_month_links(A12_RUN / "months")}

<h3>
Logs reales de Act. 1.2
</h3>

{render_logs(LOGS_A12)}

<h2>
Act. 1.3: extraccion ERA5-Land 1991-2020
</h2>

<div class="metrics">

<div class="metric">
<strong>300</strong>
<small>
celdas climaticas
</small>
</div>

<div class="metric">
<strong>10.958</strong>
<small>
fechas
</small>
</div>

<div class="metric">
<strong>3.287.400</strong>
<small>
observaciones esperadas y obtenidas
</small>
</div>

<div class="metric">
<strong>0</strong>
<small>
missing
</small>
</div>

<div class="metric">
<strong>0</strong>
<small>
duplicados
</small>
</div>

</div>

<div class="note success">

<strong>
Resultado de Act. 1.3:
</strong>

<p>
El dominio climatico de 300 celdas
definido previamente se utiliza sin
nuevas exclusiones.
</p>

<p>
La extraccion completa contiene
10.958 dias y 3.287.400 observaciones.
</p>

</div>

<h3>
Dataset RAW consolidado
</h3>

{
        dataset_preview(
            RAW_ERA5,
            "raw_era5",
        )
    }

<h3>
QA, metadata y reporte de Act. 1.3
</h3>

{
        render_run_files(
            A13_RUN,
            "a13",
        )
    }

<h3>
Logs reales de Act. 1.3
</h3>

{render_logs(LOGS_A13)}
"""

    write_page(
        PAGE_RAW,
        ("Act. 1.2 y 1.3: ERA5-Land RAW"),
        body,
        ("QA del dominio climatico y extraccion 1991-2020"),
    )


# ============================================================
# ACT. 1.4
# ============================================================


def build_processed_page() -> None:
    body = f"""
<h1>
Act. 1.4: Preprocesamiento ERA5-Land
</h1>

<div class="note">

El numero de observaciones se mantiene,
pero las variables pasan de las unidades
nativas de ERA5-Land a unidades fisicas
mas faciles de interpretar.

Tambien se incorporan variables derivadas.

</div>

<h2>
Dataset procesado
</h2>

{
        dataset_preview(
            PROCESSED_ERA5,
            "processed_era5",
        )
    }

<h2>
QA y evidencia del run
</h2>

{
        render_run_files(
            A14_RUN,
            "a14",
        )
    }

<h2>
Log real de terminal
</h2>

{render_logs(LOGS_A14)}
"""

    write_page(
        PAGE_PROCESSED,
        "Act. 1.4: ERA5-Land procesado",
        body,
        ("Conversiones fisicas, variables derivadas y QA"),
    )


# ============================================================
# ACT. 1.5
# ============================================================


def build_features_page() -> None:
    body = f"""
<h1>
Act. 1.5: Features climatologicas M0
</h1>

<div class="note">

Aqui cambia la unidad de analisis.

Antes, una fila representa
fecha por pixel.

Despues, una fila representa
una celda climatica resumida
para 1991-2020.

</div>

<div class="domain-flow">

<div class="domain-box">

<strong>
3.287.400
</strong>

<span>
observaciones diarias
</span>

</div>

<div class="domain-arrow">
→
</div>

<div class="domain-box">

<strong>
300
</strong>

<span>
celdas climaticas
</span>

</div>

<div class="domain-arrow">
→
</div>

<div class="domain-box">

<strong>
15
</strong>

<span>
features climatologicas
</span>

</div>

</div>

<h2>
Matriz M0
</h2>

{
        dataset_preview(
            M0_FEATURES,
            "m0_features",
        )
    }

<h2>
QA y evidencia
</h2>

{
        render_run_files(
            A15_RUN,
            "a15",
        )
    }

<h2>
Log real de terminal
</h2>

{render_logs(LOGS_A15)}
"""

    write_page(
        PAGE_FEATURES,
        ("Act. 1.5: Features climatologicas M0"),
        body,
        ("Agregacion climatologica por celda"),
    )


# ============================================================
# ACT. 2.1 REDUNDANCIA
# ============================================================


def build_redundancy_page() -> None:
    body = f"""
<h1>
Act. 2.1: Diagnostico de redundancia
</h1>

<div class="note">

Se evaluan correlaciones de Pearson
entre las 15 variables climatologicas.

El umbral absoluto de 0.90
se utiliza como bandera para revision,
no como regla automatica de eliminacion.

</div>

<h2>
Resultados
</h2>

{
        render_run_files(
            REDUNDANCY_RUN,
            "redundancy",
        )
    }

<h2>
Figuras
</h2>

{gallery(REDUNDANCY_RUN)}

<h2>
Log de terminal
</h2>

{render_logs([])}
"""

    write_page(
        PAGE_REDUNDANCY,
        "Act. 2.1: Redundancia",
        body,
        ("Diagnostico de correlacion y seleccion de variables"),
    )


# ============================================================
# ACT. 2.1 7 VARIABLES
# ============================================================


def build_selected_page() -> None:
    body = f"""
<h1>
Act. 2.1: 7 variables seleccionadas
</h1>

<div class="note">

Esta matriz conserva siete variables
climaticas en sus unidades fisicas
antes de la estandarizacion.

</div>

<h2>
Dataset
</h2>

{
        dataset_preview(
            M0_SELECTED,
            "selected_raw",
        )
    }

<h2>
Evidencia del run
</h2>

{
        render_run_files(
            STANDARD_RUN,
            "selected",
        )
    }

<h2>
Log de terminal
</h2>

{render_logs([])}
"""

    write_page(
        PAGE_SELECTED,
        ("Act. 2.1: 7 variables seleccionadas"),
        body,
        ("Matriz reducida en unidades fisicas"),
    )


# ============================================================
# ACT. 2.1 ZSCORE
# ============================================================


def build_zscore_page() -> None:
    body = f"""
<h1>
Act. 2.1: Estandarizacion z-score
</h1>

<div class="note">

Las siete variables seleccionadas
se transforman para tener media
aproximadamente cero y desviacion
estandar aproximadamente uno.

Los valores ya no representan
directamente grados Celsius,
milimetros o kPa.

</div>

<h2>
Dataset estandarizado
</h2>

{
        dataset_preview(
            M0_STANDARDIZED,
            "m0_zscore",
        )
    }

<h2>
Parametros y QA
</h2>

{
        render_run_files(
            STANDARD_RUN,
            "zscore",
        )
    }

<h2>
Log de terminal
</h2>

{render_logs([])}
"""

    write_page(
        PAGE_ZSCORE,
        "Act. 2.1: Estandarizacion z-score",
        body,
        ("Preparacion de variables para PCA"),
    )


# ============================================================
# ACT. 2.2 PCA
# ============================================================


def build_pca_page() -> None:
    body = f"""
<h1>
Act. 2.2: PCA
</h1>

<div class="note">

PCA transforma las siete variables
estandarizadas a componentes
ortogonales.

PC1, PC2 y PC3 retienen
aproximadamente 95.31 % de la
varianza acumulada.

Estos tres componentes se utilizan
como entrada comun para HAC-Ward
y SKATER.

</div>

<h2>
Scores PCA
</h2>

{
        dataset_preview(
            PCA_SCORES,
            "pca_scores",
        )
    }

<h2>
Varianza, loadings y metadata
</h2>

{
        render_run_files(
            PCA_RUN,
            "pca",
        )
    }

<h2>
Figuras
</h2>

{gallery(PCA_RUN / "figures")}

<h2>
Log de terminal
</h2>

{render_logs([])}
"""

    write_page(
        PAGE_PCA,
        "Act. 2.2: PCA",
        body,
        ("Reduccion dimensional del escenario M0"),
    )


# ============================================================
# ACT. 2.3 HAC
# ============================================================


def build_hac_page() -> None:
    body = f"""
<h1>
Act. 2.3: HAC-Ward
</h1>

<div class="note">

HAC-Ward se ejecuta sobre
PC1, PC2 y PC3.

Se exploran soluciones
desde K=2 hasta K=10.

HAC no impone contiguidad espacial.

</div>

<h2>
Etiquetas por pixel
</h2>

{
        dataset_preview(
            HAC_TABLE,
            "hac_labels",
        )
    }

<h2>
Metricas y evidencia
</h2>

{
        render_run_files(
            HAC_RUN,
            "hac",
        )
    }

<h2>
Dendrograma, metricas y mapas
</h2>

{gallery(HAC_RUN / "figures")}

<h2>
Log de terminal
</h2>

{render_logs([])}
"""

    write_page(
        PAGE_HAC,
        "Act. 2.3: HAC-Ward",
        body,
        ("Clustering jerarquico sin restriccion espacial"),
    )


# ============================================================
# ACT. 2.4 SKATER
# ============================================================


def build_skater_page() -> None:
    body = f"""
<h1>
Act. 2.4: SKATER
</h1>

<div class="note">

SKATER utiliza el mismo espacio
PC1, PC2 y PC3 empleado por HAC-Ward.

A diferencia de HAC,
SKATER incorpora la estructura
de vecindad Rook y produce
regiones espacialmente contiguas.

</div>

<h2>
Etiquetas por pixel
</h2>

{
        dataset_preview(
            SKATER_TABLE,
            "skater_labels",
        )
    }

<h2>
Metricas y QA espacial
</h2>

{
        render_run_files(
            SKATER_RUN,
            "skater",
        )
    }

<h2>
Figuras y mapas
</h2>

{gallery(SKATER_RUN / "figures")}

<h2>
Log de terminal
</h2>

{render_logs([])}
"""

    write_page(
        PAGE_SKATER,
        "Act. 2.4: SKATER",
        body,
        ("Regionalizacion espacial con vecindad Rook"),
    )


# ============================================================
# COMPARACION HAC VS SKATER
# ============================================================


def build_map_page() -> None:
    (
        dual_map,
        comparison,
    ) = generate_dual_cluster_map()

    difference_map = generate_difference_map()

    body = """
<h1>
Comparacion espacial: HAC-Ward y SKATER
</h1>

<div class="note">

El mapa superior presenta HAC-Ward
a la izquierda y SKATER a la derecha.

Los dos mapas estan sincronizados:
al mover o ampliar uno,
el otro sigue la misma vista.

Ambos pueden mostrar el dominio M0
y la vecindad Rook.

</div>
"""

    if dual_map is None:
        body += """
<div class="note warning">

No fue posible generar el comparador
porque no se encontraron
los GeoPackage de HAC y SKATER.

</div>
"""

    else:
        body += f"""
<h2>
Comparador sincronizado
</h2>

<div class="comparison-grid">

<div class="note">
<strong>
Izquierda: HAC-Ward
</strong>

<p>
Clustering sin restriccion espacial.
</p>
</div>

<div class="note">
<strong>
Derecha: SKATER
</strong>

<p>
Regionalizacion con contiguidad Rook.
</p>
</div>

</div>

<iframe
class="map-frame dual"
src="{escape(dual_map.name)}"
>
</iframe>
"""

    if not comparison.empty:
        body += """
<h2>
Coincidencia visual por K
</h2>

<div class="note warning">

Esta tabla NO corresponde a ARI.

Las etiquetas de SKATER primero
se relabelan para maximizar
su correspondencia con HAC.

Luego se cuentan las celdas
que reciben el mismo grupo equivalente.

Se utiliza solamente como apoyo
para inspeccion visual.

</div>
"""

        body += dataframe_block(
            df=comparison,
            table_id=("visual_comparison"),
            path=(OUT / "comparacion_visual_hac_skater.csv"),
            total_rows=len(comparison),
            total_cols=len(comparison.columns),
            description=(
                "Comparacion visual "
                "celda a celda despues "
                "del alineamiento "
                "de etiquetas."
            ),
        )

    body += """
<h2>
Que significa una diferencia
</h2>

<div class="note">

Los numeros de cluster son etiquetas
arbitrarias.

Por ejemplo, el cluster 1 de HAC
puede corresponder espacialmente
al cluster 3 de SKATER.

Por eso primero se realiza
un alineamiento de etiquetas.

Despues del alineamiento:

<p>
<strong>
Coincide:
</strong>
la celda pertenece al mismo
grupo equivalente en ambos metodos.
</p>

<p>
<strong>
Difiere:
</strong>
la celda es asignada a grupos
distintos por HAC y SKATER.
</p>

La comparacion estadistica formal
entre particiones se realizara
posteriormente mediante ARI.

</div>
"""

    if difference_map is not None:
        body += f"""
<h2>
Mapa de diferencias
</h2>

<div class="note">

Rojo:
la celda cambia de grupo
entre HAC y SKATER.

Gris:
la celda coincide despues
del alineamiento de etiquetas.

Puedes cambiar K desde el
control de capas del mapa.

</div>

<iframe
class="map-frame"
src="{escape(difference_map.name)}"
>
</iframe>
"""

    write_page(
        PAGE_MAP,
        ("Comparacion: HAC-Ward y SKATER"),
        body,
        ("Comparacion visual del escenario M0"),
    )


# ============================================================
# LIMPIEZA DE PREVIEWS VIEJOS
# ============================================================


def cleanup_old_previews() -> None:
    old_names = [
        "01_grid.html",
        "02_era5_raw.html",
        "03_era5_procesado.html",
        "04_m0_features.html",
        "05_redundancia.html",
        "06_m0_7_variables.html",
        "07_m0_zscore.html",
        "08_pca.html",
        "09_hac.html",
        "10_skater.html",
        "11_mapa_clustering.html",
        "era5_raw_1991_2020.html",
        "mapa_m0_hac_skater.html",
        "mapa_(act.2.3-2.4)_m0_hac_skater.html",
    ]

    for name in old_names:
        path = OUT / name

        if path.exists():
            path.unlink()

            print(
                "Eliminado preview antiguo:",
                path.relative_to(ROOT),
            )


# ============================================================
# MAIN
# ============================================================


def build_all() -> None:
    cleanup_old_previews()

    build_grid_page()
    build_raw_page()
    build_processed_page()
    build_features_page()

    build_redundancy_page()
    build_selected_page()
    build_zscore_page()

    build_pca_page()
    build_hac_page()
    build_skater_page()

    build_map_page()

    build_index_page()


if __name__ == "__main__":
    build_all()

    print()
    print("==========================================")

    print("VISUALIZADORES GENERADOS")

    print("==========================================")

    print()

    print("Indice:")

    print(f"http://localhost:8001/outputs/previews/{PAGE_INDEX}")

    print()

    print("Comparador HAC y SKATER:")

    print(f"http://localhost:8001/outputs/previews/{PAGE_MAP}")
