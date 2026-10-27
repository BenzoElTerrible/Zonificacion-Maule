from __future__ import annotations

import html
import json
import os
import re
from datetime import datetime, timezone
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

BUILD_TOKEN = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

# Se usa un nombre nuevo para Inicio para evitar que el navegador
# reutilice una copia antigua de 00_indice.html.
PAGE_INDEX = "00_inicio_m0.html"

# Metodologia principal: M0
PAGE_GRID = "01_(act.1.1)_grid.html"
PAGE_PILOT = "02_(act.1.2)_era5_piloto.html"
PAGE_BASELINE = "03_(act.1.3)_era5_1991_2020.html"
PAGE_PROCESSED = "04_(act.1.4)_era5_procesado.html"
PAGE_FEATURES = "05_(act.1.5)_m0_features.html"

PAGE_REDUNDANCY = "06_(act.2.1)_m0_redundancia.html"
PAGE_SELECTED = "07_(act.2.1)_m0_7_variables.html"
PAGE_ZSCORE = "08_(act.2.1)_m0_zscore.html"
PAGE_PCA = "09_(act.2.2)_m0_pca.html"
PAGE_HAC = "10_(act.2.3)_m0_hac.html"
PAGE_SKATER = "11_(act.2.4)_m0_skater.html"
PAGE_MAP = "12_(act.2.3-2.4)_comparacion_m0.html"
PAGE_K_SELECTION = "13_(act.2.5)_seleccion_k_m0.html"
PAGE_METHOD_COMPARISON = "14_(act.2.6)_comparacion_final_m0.html"
PAGE_OE2_SUMMARY = "15_oe2_resumen_m0.html"

# Metodologia M1: se conserva como extension / sensibilidad
PAGE_M1 = "m1_01_(act.1.6-1.7)_escenario_m1.html"
PAGE_M1_PREP = "m1_02_(act.2.1)_preprocesamiento.html"
PAGE_M1_PCA = "m1_03_(act.2.2)_pca.html"
PAGE_M1_HAC = "m1_04_(act.2.3)_hac.html"
PAGE_M1_SKATER = "m1_05_(act.2.4)_skater.html"
PAGE_K_SELECTION_M1 = "m1_06_(act.2.5)_seleccion_k_extendida.html"
PAGE_METHOD_COMPARISON_M1 = "m1_07_(act.2.6)_comparacion_m0_m1.html"

MAP_DUAL = "mapa_comparador_hac_skater.html"
MAP_DIFFERENCES = "mapa_diferencias_hac_skater.html"
MAP_BOUNDARIES = "mapa_subdere_gaul.html"


# ============================================================
# ENLACES INTERNOS VERSIONADOS
# ============================================================


def preview_href(filename: str) -> str:
    """Agrega un token de version para evitar HTML obsoleto en cache."""
    return f"{filename}?v={BUILD_TOKEN}"


# ============================================================
# NAVEGACION
# ============================================================

NAV_HOME = [
    (
        PAGE_INDEX,
        "Inicio",
        "Resumen metodologico",
    ),
]

NAV_M0 = [
    (
        PAGE_GRID,
        "OE1 - Act. 1.1",
        "Grilla ERA5-Land del Maule",
    ),
    (
        PAGE_PILOT,
        "OE1 - Act. 1.2",
        "Piloto y QA climatico 2024",
    ),
    (
        PAGE_BASELINE,
        "OE1 - Act. 1.3",
        "Serie ERA5-Land 1991-2020",
    ),
    (
        PAGE_PROCESSED,
        "OE1 - Act. 1.4",
        "Variables fisicas procesadas",
    ),
    (
        PAGE_FEATURES,
        "OE1 - Act. 1.5",
        "Descriptores climatologicos M0",
    ),
    (
        PAGE_REDUNDANCY,
        "OE2 - Act. 2.1",
        "Diagnostico de redundancia M0",
    ),
    (
        PAGE_SELECTED,
        "OE2 - Act. 2.1",
        "Seleccion de 7 variables",
    ),
    (
        PAGE_ZSCORE,
        "OE2 - Act. 2.1",
        "Estandarizacion z-score",
    ),
    (
        PAGE_PCA,
        "OE2 - Act. 2.2",
        "PCA de M0",
    ),
    (
        PAGE_HAC,
        "OE2 - Act. 2.3",
        "Clustering HAC-Ward",
    ),
    (
        PAGE_SKATER,
        "OE2 - Act. 2.4",
        "Regionalizacion SKATER",
    ),
    (
        PAGE_MAP,
        "OE2 - Act. 2.3 / 2.4",
        "Comparador cartografico M0",
    ),
    (
        PAGE_K_SELECTION,
        "OE2 - Act. 2.5",
        "Seleccion multicriterio de K",
    ),
    (
        PAGE_METHOD_COMPARISON,
        "OE2 - Act. 2.6",
        "HAC-Ward vs SKATER en M0",
    ),
    (
        PAGE_OE2_SUMMARY,
        "OE2",
        "Resumen del escenario M0",
    ),
]

NAV_M1 = [
    (
        PAGE_M1,
        "OE1 - Act. 1.6 y 1.7",
        "Topografia y construccion de M1",
    ),
    (
        PAGE_M1_PREP,
        "OE2 - Act. 2.1 M1",
        "Redundancia y z-score M1",
    ),
    (
        PAGE_M1_PCA,
        "OE2 - Act. 2.2 M1",
        "PCA clima + relieve",
    ),
    (
        PAGE_M1_HAC,
        "OE2 - Act. 2.3 M1",
        "HAC-Ward sobre M1",
    ),
    (
        PAGE_M1_SKATER,
        "OE2 - Act. 2.4 M1",
        "SKATER sobre M1",
    ),
    (
        PAGE_K_SELECTION_M1,
        "OE2 - Act. 2.5 extendida",
        "Diagnostico historico M0/M1",
    ),
    (
        PAGE_METHOD_COMPARISON_M1,
        "OE2 - Act. 2.6 extendida",
        "Comparacion final M0/M1",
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


M1_FEATURES = first_existing(
    "data/processed/m1/act_1_7/"
    "m1_features_1991_2020_be2d1a3/"
    "m1_features_1991_2020.parquet",
)

M1_SELECTED = first_existing(
    "data/processed/m1/act_2_1/m1_standardized_edafe25/m1_selected_raw.parquet",
)

M1_STANDARDIZED = first_existing(
    "data/processed/m1/act_2_1/m1_standardized_edafe25/m1_standardized.parquet",
)

M1_PCA_SCORES = first_existing(
    "data/processed/m1/act_2_2/m1_pca_2b041d5/m1_pca_scores.parquet",
)

M1_HAC_TABLE = first_existing(
    "data/processed/m1/act_2_3/m1_hac_c7e03fc/hac_labels.parquet",
)

M1_SKATER_TABLE = first_existing(
    "data/processed/m1/act_2_4/m1_skater_a498174/skater_labels.parquet",
)

METHOD_COMPARISON_LABELS = first_existing(
    "data/processed/oe2/act_2_6/"
    "method_comparison_k3_ac597f1/"
    "method_comparison_labels.parquet",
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


A16_TOPO_RUN = ROOT / "outputs/runs/oe1/act_1_6/" / "topography_e2aa21f"

A17_M1_RUN = ROOT / "outputs/runs/oe1/act_1_7/" / "m1_features_1991_2020_be2d1a3"

M1_REDUNDANCY_RUN = ROOT / "outputs/runs/oe2/act_2_1/" / "m1_redundancy_f1b6189"

M1_STANDARD_RUN = ROOT / "outputs/runs/oe2/act_2_1/" / "m1_standardized_edafe25"

M1_PCA_RUN = ROOT / "outputs/runs/oe2/act_2_2/" / "m1_pca_2b041d5"

M1_HAC_RUN = ROOT / "outputs/runs/oe2/act_2_3/" / "m1_hac_c7e03fc"

M1_SKATER_RUN = ROOT / "outputs/runs/oe2/act_2_4/" / "m1_skater_a498174"

K_SELECTION_RUN = ROOT / "outputs/runs/oe2/act_2_5/" / "k_diagnostics_2afd76f"

METHOD_COMPARISON_RUN = (
    ROOT / "outputs/runs/oe2/act_2_6/" / "method_comparison_k3_ac597f1"
)

K_SELECTION_PREVIEW_DIR = OUT / "k_selection"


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


LOGS_M1_PCA = [
    ROOT / "outputs/logs/" / "act_2_2_m1_pca.log",
]

LOGS_M1_HAC = [
    ROOT / "outputs/logs/" / "act_2_3_m1_hac.log",
]

LOGS_M1_SKATER = [
    ROOT / "outputs/logs/" / "act_2_4_m1_skater.log",
]

LOGS_K_SELECTION = [
    ROOT / "outputs/logs/" / "act_2_5a_k_diagnostics.log",
]

LOGS_METHOD_COMPARISON = [
    ROOT / "outputs/logs/" / "act_2_6_method_comparison.log",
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


/* ==========================================================
   ESTRUCTURA NARRATIVA Y DIAGRAMA METODOLOGICO
   ========================================================== */

.hero {
    padding: 22px 24px;
    margin-bottom: 22px;
    border: 1px solid #30363d;
    border-radius: 10px;
    background:
        linear-gradient(
            145deg,
            #161b22,
            #0d1117
        );
}

.hero h1 {
    margin-bottom: 8px;
}

.hero p {
    max-width: 1050px;
    margin-bottom: 0;
    color: #c9d1d9;
    line-height: 1.65;
}

.activity-story {
    margin: 16px 0 26px;
    padding: 18px;
    background: #11161d;
    border: 1px solid #30363d;
    border-radius: 10px;
}

.activity-question {
    padding: 14px 16px;
    margin-bottom: 14px;
    border-left: 4px solid #58a6ff;
    background: #161b22;
    border-radius: 6px;
    line-height: 1.55;
}

.activity-question strong {
    color: #f0f6fc;
}

.story-grid {
    display: grid;
    grid-template-columns:
        repeat(
            3,
            minmax(220px, 1fr)
        );
    gap: 12px;
}

.story-card {
    min-height: 150px;
    padding: 14px 15px;
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
}

.story-card strong {
    display: block;
    margin-bottom: 7px;
    color: #f0f6fc;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.story-card p {
    margin: 0;
    color: #c9d1d9;
    line-height: 1.55;
    font-size: 13px;
}

.stage {
    margin: 30px 0 14px;
    padding-top: 6px;
}

.stage > h2 {
    margin-top: 0;
}

.stage-intro {
    max-width: 1100px;
    margin: -2px 0 16px;
    color: #8b949e;
    line-height: 1.6;
}

.result-banner {
    padding: 16px 18px;
    margin: 16px 0;
    background: #122117;
    border: 1px solid #2ea043;
    border-radius: 8px;
    line-height: 1.6;
}

.result-banner strong {
    color: #7ee787;
}

details.evidence {
    margin: 12px 0;
    border: 1px solid #30363d;
    border-radius: 8px;
    background: #11161d;
    overflow: hidden;
}

details.evidence > summary {
    padding: 13px 15px;
    cursor: pointer;
    color: #c9d1d9;
    font-weight: 600;
    background: #161b22;
}

details.evidence > summary:hover {
    background: #21262d;
}

.evidence-body {
    padding: 15px;
}

.evidence-body h3:first-child {
    margin-top: 0;
}

.methodology {
    width: min(980px, 100%);
    margin: 20px auto 30px;
    padding: 24px;
    border: 1px solid #30363d;
    border-radius: 12px;
    background: #0b1016;
}

.method-node {
    display: block;
    width: min(430px, 100%);
    margin: 0 auto;
    padding: 12px 16px;
    color: #e6edf3;
    text-decoration: none;
    text-align: center;
    background: #161b22;
    border: 1px solid #6e7681;
    border-radius: 8px;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.18);
}

.method-node:hover {
    border-color: #58a6ff;
    background: #1b222c;
}

.method-node strong {
    display: block;
    color: #f0f6fc;
    font-size: 14px;
}

.method-node span {
    display: block;
    margin-top: 3px;
    color: #8b949e;
    font-size: 12px;
    line-height: 1.35;
}

.method-node.sensitivity {
    border-style: dashed;
    border-color: #d29922;
}

.method-node.selected {
    border-color: #3fb950;
}

.method-arrow {
    text-align: center;
    color: #8b949e;
    font-size: 20px;
    line-height: 30px;
}

.method-branch {
    display: grid;
    grid-template-columns:
        repeat(2, minmax(0, 1fr));
    gap: 34px;
    align-items: stretch;
    margin: 6px 0;
}

.method-branch .method-node {
    width: 100%;
    height: 100%;
}

.branch-join {
    text-align: center;
    color: #8b949e;
    letter-spacing: 5em;
    overflow: hidden;
    height: 25px;
    line-height: 25px;
}

.method-caption {
    margin: 16px auto 0;
    max-width: 760px;
    color: #8b949e;
    font-size: 12px;
    line-height: 1.55;
    text-align: center;
}

.artifact-grid {
    display: grid;
    grid-template-columns:
        repeat(
            auto-fit,
            minmax(240px, 1fr)
        );
    gap: 12px;
}

.artifact-card {
    padding: 14px 15px;
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
}

.artifact-card code {
    color: #79c0ff;
    font-weight: 700;
}

.artifact-card p {
    margin: 7px 0 0;
    color: #8b949e;
    line-height: 1.5;
    font-size: 13px;
}

.timeline-explainer {
    display: grid;
    grid-template-columns: repeat(3, minmax(180px, 1fr));
    gap: 10px;
    margin: 14px 0;
}

.timeline-explainer .domain-box strong {
    font-size: 22px;
}

.subactivity {
    margin: 28px 0 36px;
    padding: 20px;
    border: 1px solid #30363d;
    border-radius: 10px;
    background: #0b1016;
}

.subactivity > h2 {
    margin-top: 0;
    font-size: 22px;
}

.file-purpose {
    margin: 8px 0 14px;
    color: #8b949e;
    line-height: 1.55;
}

@media (max-width: 1050px) {
    .story-grid {
        grid-template-columns: 1fr;
    }

    .method-branch {
        grid-template-columns: 1fr;
        gap: 12px;
    }

    .branch-join {
        letter-spacing: 0;
    }

    .timeline-explainer {
        grid-template-columns: 1fr;
    }
}


/* ==========================================================
   SIDEBAR AGRUPADO Y RESUMENES MINIMALISTAS
   ========================================================== */

.nav-group {
    margin: 8px 0 10px;
    border-top: 1px solid #30363d;
    padding-top: 7px;
}

.nav-group > summary {
    cursor: pointer;
    list-style: none;
    padding: 8px 11px;
    color: #f0f6fc;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    user-select: none;
}

.nav-group > summary::-webkit-details-marker {
    display: none;
}

.nav-group > summary::after {
    content: "▸";
    float: right;
    color: #8b949e;
}

.nav-group[open] > summary::after {
    content: "▾";
}

.nav-group-note {
    padding: 0 11px 7px;
    color: #6e7681;
    font-size: 11px;
    line-height: 1.4;
}

.activity-summary {
    margin: 12px 0 22px;
    padding: 12px 14px;
    border-left: 3px solid #58a6ff;
    background: #11161d;
    border-radius: 5px;
    color: #c9d1d9;
    line-height: 1.62;
}

.activity-summary p {
    margin: 0;
}

.activity-summary .activity-question-inline {
    color: #f0f6fc;
    font-weight: 650;
}

.dataset-meta {
    margin: 12px 0;
    padding: 10px 12px;
    background: #11161d;
    border: 1px solid #30363d;
    border-radius: 6px;
    color: #8b949e;
    font-size: 12px;
    line-height: 1.5;
}

.dataset-meta p {
    margin: 7px 0 0;
}

.dataset-meta code {
    color: #79c0ff;
}

.simple-explainer {
    margin: 12px 0 18px;
    color: #c9d1d9;
    line-height: 1.65;
    max-width: 1100px;
}

.compact-list {
    margin: 8px 0 18px;
    padding-left: 22px;
    color: #c9d1d9;
    line-height: 1.55;
}

.compact-list li {
    margin: 4px 0;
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
    def render_links(items: list[tuple[str, str, str]]) -> str:
        links: list[str] = []

        for filename, activity, label in items:
            active_class = " active" if filename == active_page else ""

            links.append(
                f"""
<a
    class="nav-item{active_class}"
    href="{escape(preview_href(filename))}"
>
<strong>{escape(activity)}</strong>
<span>{escape(label)}</span>
</a>
"""
            )

        return "".join(links)

    m0_open = " open" if any(item[0] == active_page for item in NAV_M0) else ""
    m1_open = " open" if any(item[0] == active_page for item in NAV_M1) else ""

    return f"""
<aside class="sidebar">

<div class="sidebar-title">
Zonificacion Maule
<span class="sidebar-subtitle">Explorador del pipeline</span>
</div>

{render_links(NAV_HOME)}

<details class="nav-group"{m0_open}>
<summary>Metodologia M0</summary>
<div class="nav-group-note">
Pipeline climatico principal presentado en la memoria.
</div>
{render_links(NAV_M0)}
</details>

<details class="nav-group"{m1_open}>
<summary>Metodologia M1</summary>
<div class="nav-group-note">
Extension con topografia. Se conserva para consulta sin modificar sus datos.
</div>
{render_links(NAV_M1)}
</details>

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
<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
<meta http-equiv="Pragma" content="no-cache">
<meta http-equiv="Expires" content="0">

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


def prepare_dataframe_for_display(
    df: pd.DataFrame,
    table_id: str,
) -> tuple[pd.DataFrame, bool, bool]:
    """Prepara una tabla para lectura humana sin modificar el dataset original."""
    geometry_present = "geometry" in df.columns
    geometry_preview = False

    if geometry_present:
        if table_id == "grid_table":
            geometry_preview = True

            def shorten_geometry(value: object) -> str:
                text = str(value)
                return text if len(text) <= 95 else text[:92] + "..."

            df = df.copy()
            df["geometry"] = df["geometry"].map(shorten_geometry)
        else:
            df = df.drop(columns=["geometry"])

    return df, geometry_present, geometry_preview


def dataframe_block(
    df: pd.DataFrame,
    table_id: str,
    path: Path,
    total_rows: int | None,
    total_cols: int,
    description: str,
) -> str:
    display_df, geometry_present, geometry_preview = prepare_dataframe_for_display(
        df.copy(),
        table_id,
    )

    table = display_df.to_html(
        index=False,
        border=0,
        classes="df",
        table_id=table_id,
        float_format=lambda value: f"{value:.7g}",
    )

    columns = "".join(
        f"<li><code>{escape(column)}</code>: {escape(dtype)}</li>"
        for column, dtype in df.dtypes.items()
    )

    row_text = f"{total_rows:,}" if total_rows is not None else "N/D"

    geometry_note = ""
    if geometry_preview:
        geometry_note = (
            "<p>La columna <code>geometry</code> se muestra truncada para que "
            "pueda inspeccionarse sin llenar la tabla con texto geometrico largo.</p>"
        )
    elif geometry_present:
        geometry_note = (
            "<p>La columna <code>geometry</code> permanece en el archivo original "
            "y se usa en los mapas, pero se oculta en esta tabla.</p>"
        )

    description_html = f"<p>{escape(description)}</p>" if description else ""

    return f"""
<div class="metrics">
<div class="metric">
<strong>{row_text}</strong>
<small>filas reales</small>
</div>
<div class="metric">
<strong>{total_cols}</strong>
<small>columnas reales</small>
</div>
<div class="metric">
<strong>{len(display_df)}</strong>
<small>filas mostradas</small>
</div>
</div>

<div class="dataset-meta">
<strong>Archivo original:</strong>
<code>{escape(path.relative_to(ROOT))}</code>
{description_html}
{geometry_note}
<details>
<summary><strong>Ver columnas y tipos</strong></summary>
<ul class="columns">{columns}</ul>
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
            f"Se muestran hasta {len(df)} filas para inspeccion rapida."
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
        description="",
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
        preview = csv_preview(
            path,
            f"{prefix}_csv_{index}",
        )

        parts.append(
            f"""
<details class="evidence">
<summary>
CSV: {escape(path.name)}
</summary>
<div class="evidence-body">
<p class="file-purpose">
Tabla estructurada producida por el run.
Se mantiene colapsada para que la evidencia tecnica
no interrumpa la lectura principal de la actividad.
</p>
{preview}
</div>
</details>
"""
        )

    for path in sorted(run_dir.glob("*.json")):
        rendered = render_json(path)

        if rendered:
            parts.append(
                f"""
<details class="evidence">
<summary>
JSON: {escape(path.name)}
</summary>
<div class="evidence-body">
<p class="file-purpose">
Registro estructurado de parametros, QA,
procedencia o artefactos del run.
</p>
{rendered}
</div>
</details>
"""
            )

    for path in sorted(run_dir.glob("*.md")):
        rendered = render_text(path)

        if rendered:
            parts.append(
                f"""
<details class="evidence">
<summary>
Documento: {escape(path.name)}
</summary>
<div class="evidence-body">
<p class="file-purpose">
Resumen narrativo generado por la actividad.
</p>
{rendered}
</div>
</details>
"""
            )

    if not parts:
        return """
<div class="note">
No se encontraron CSV, JSON
o reportes en la raiz del run.
</div>
"""

    return "\n".join(parts)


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
# NARRATIVA DEL EXPLORADOR
# ============================================================


def activity_story(
    question: str,
    purpose: str,
    inputs: str,
    process: str,
    outputs: str,
    next_step: str,
) -> str:
    # Inputs/outputs se conservan en la firma para no romper llamadas existentes,
    # pero la cabecera visual se mantiene deliberadamente breve.
    return f"""
<div class="activity-summary">
<p>
<span class="activity-question-inline">Pregunta:</span>
{question}
<br><br>
{purpose} {process}
</p>
</div>
"""


def evidence_block(
    title: str,
    description: str,
    content: str,
    open_by_default: bool = False,
) -> str:
    open_attribute = " open" if open_by_default else ""

    return f"""
<details class="evidence"{open_attribute}>
<summary>{title}</summary>
<div class="evidence-body">
<p class="file-purpose">
{description}
</p>
{content}
</div>
</details>
"""


def find_run_file(
    run_dir: Path,
    patterns: tuple[str, ...],
) -> Path | None:
    if not run_dir.exists():
        return None

    for pattern in patterns:
        matches = sorted(run_dir.glob(pattern))

        if matches:
            return matches[0]

    return None


def optional_csv(
    path: Path | None,
    table_id: str,
) -> str:
    if path is None:
        return """
<div class="note warning">
El archivo no fue localizado automaticamente.
La actividad puede seguir consultandose mediante
sus restantes artefactos y logs.
</div>
"""

    return csv_preview(
        path,
        table_id,
    )


def distributed_parquet_preview(
    path: Path,
    table_id: str,
    row_groups: int = 5,
    rows_per_group: int = 4,
) -> str:
    if not path.exists():
        return missing_block(path)

    parquet = pq.ParquetFile(path)

    n_groups = parquet.num_row_groups

    if n_groups == 0:
        return """
<div class="note">
El Parquet existe pero no contiene row groups.
</div>
"""

    count = min(
        row_groups,
        n_groups,
    )

    indices = sorted(
        {
            round(value)
            for value in np.linspace(
                0,
                n_groups - 1,
                num=count,
            )
        }
    )

    schema_columns = list(parquet.schema.names)

    preferred = [
        "date",
        "pixel_id",
        "temperature_2m",
        "temperature_mean_c",
        "temperature_min_c",
        "temperature_max_c",
        "total_precipitation_sum",
        "precipitation_mm_day",
        "net_solar_radiation_mj_m2_day",
        "vpd_from_daily_mean_kpa",
    ]

    selected_columns = [column for column in preferred if column in schema_columns]

    if len(selected_columns) < 3:
        selected_columns = schema_columns[:8]

    frames = []

    for group_index in indices:
        frame = (
            parquet.read_row_group(
                group_index,
                columns=selected_columns,
            )
            .to_pandas()
            .head(rows_per_group)
        )

        frame.insert(
            0,
            "_row_group",
            group_index,
        )

        frames.append(frame)

    sample = pd.concat(
        frames,
        ignore_index=True,
    )

    return dataframe_block(
        df=sample,
        table_id=table_id,
        path=path,
        total_rows=parquet.metadata.num_rows,
        total_cols=len(schema_columns),
        description=(
            "Muestra distribuida a lo largo de distintos row groups "
            "del Parquet. Sirve para inspeccionar registros de varias "
            "zonas temporales del archivo sin cargar los 3.287.400 "
            "registros completos en el navegador. No reemplaza el QA."
        ),
    )


def methodology_diagram() -> str:
    return f"""
<div class="methodology">

<a class="method-node" href="{preview_href(PAGE_GRID)}">
<strong>OE1 - Actividad 1.1</strong>
<span>Grilla ERA5-Land del Maule y vecindad Rook</span>
</a>
<div class="method-arrow">↓</div>

<a class="method-node" href="{preview_href(PAGE_PILOT)}">
<strong>OE1 - Actividad 1.2</strong>
<span>Piloto ERA5-Land, diagnostico de celdas y QA 2024</span>
</a>
<div class="method-arrow">↓</div>

<a class="method-node" href="{preview_href(PAGE_BASELINE)}">
<strong>OE1 - Actividad 1.3</strong>
<span>Extraccion reproducible ERA5-Land 1991-2020</span>
</a>
<div class="method-arrow">↓</div>

<a class="method-node" href="{preview_href(PAGE_PROCESSED)}">
<strong>OE1 - Actividad 1.4</strong>
<span>Transformaciones fisicas y QA climatico</span>
</a>
<div class="method-arrow">↓</div>

<a class="method-node" href="{preview_href(PAGE_FEATURES)}">
<strong>OE1 - Actividad 1.5</strong>
<span>Descriptores climatologicos del escenario M0</span>
</a>
<div class="method-arrow">↓</div>

<a class="method-node" href="{preview_href(PAGE_REDUNDANCY)}">
<strong>OE2 - Actividad 2.1</strong>
<span>Redundancia, seleccion de variables y z-score</span>
</a>
<div class="method-arrow">↓</div>

<a class="method-node" href="{preview_href(PAGE_PCA)}">
<strong>OE2 - Actividad 2.2</strong>
<span>Reduccion dimensional mediante PCA</span>
</a>
<div class="method-arrow">↓</div>

<div class="method-branch">
<a class="method-node" href="{preview_href(PAGE_HAC)}">
<strong>OE2 - Actividad 2.3</strong>
<span>HAC-Ward: similitud climatica</span>
</a>
<a class="method-node" href="{preview_href(PAGE_SKATER)}">
<strong>OE2 - Actividad 2.4</strong>
<span>SKATER: similitud + contigüidad Rook</span>
</a>
</div>

<div class="branch-join">↘ ↙</div>

<a class="method-node selected" href="{preview_href(PAGE_K_SELECTION)}">
<strong>OE2 - Actividad 2.5</strong>
<span>Seleccion multicriterio del numero de zonas</span>
</a>
<div class="method-arrow">↓</div>

<a class="method-node selected" href="{preview_href(PAGE_METHOD_COMPARISON)}">
<strong>OE2 - Actividad 2.6</strong>
<span>Comparacion HAC-Ward vs SKATER en M0</span>
</a>

<p class="method-caption">
Este es el pipeline principal de la memoria. La variante M1 se conserva
separada en el menu lateral como extension con topografia.
</p>

</div>
"""


def glossary_block() -> str:
    return """
<div class="artifact-grid">

<div class="artifact-card">
<code>Parquet</code>
<p>
Formato columnar binario usado para datasets grandes.
Ocupa menos espacio que CSV y permite leer solo columnas
o bloques necesarios sin cargar todo el archivo.
</p>
</div>

<div class="artifact-card">
<code>CSV</code>
<p>
Tabla de texto legible. Se usa principalmente para metricas,
QA y resultados pequenos que conviene inspeccionar directamente.
</p>
</div>

<div class="artifact-card">
<code>GeoPackage (.gpkg)</code>
<p>
Archivo geoespacial que conserva geometria y atributos.
Permite abrir las celdas y sus resultados en QGIS u otros SIG.
</p>
</div>

<div class="artifact-card">
<code>JSON</code>
<p>
Registro estructurado para metadata, parametros, procedencia,
QA y manifest de una ejecucion. Es una ficha tecnica legible
por programas y tambien por personas.
</p>
</div>

<div class="artifact-card">
<code>report.md</code>
<p>
Resumen narrativo en Markdown del run: que se ejecuto,
con que datos, que controles se realizaron y cual fue el resultado.
</p>
</div>

<div class="artifact-card">
<code>log de terminal</code>
<p>
Transcripcion de la salida real del programa durante una ejecucion.
Sirve para auditar QA, mensajes, errores y el orden exacto
de lo que ocurrio.
</p>
</div>

<div class="artifact-card">
<code>metadata.json</code>
<p>
Ficha estructurada del run: fuentes, parametros, fecha,
commit Git, QA y resultados principales.
</p>
</div>

<div class="artifact-card">
<code>manifest.json</code>
<p>
Inventario de artefactos producidos por el run.
Indica donde quedaron datasets, figuras, reportes y otros outputs.
</p>
</div>

<div class="artifact-card">
<code>uv</code>
<p>
Gestiona el entorno Python y ejecuta comandos con las dependencias
del proyecto reproduciblemente.
</p>
</div>

<div class="artifact-card">
<code>ruff</code>
<p>
Revisa y formatea el codigo Python. Detecta errores de estilo
y varios problemas antes de ejecutar el pipeline.
</p>
</div>

<div class="artifact-card">
<code>Git commit / tag</code>
<p>
Congela versiones del codigo. El commit identifica exactamente
que codigo produjo un run y el tag marca hitos metodologicos validados.
</p>
</div>

<div class="artifact-card">
<code>run</code>
<p>
Una ejecucion concreta del pipeline asociada a un codigo,
entradas, parametros y artefactos de salida identificables.
</p>
</div>

</div>
"""


# ============================================================
# INDICE
# ============================================================


def build_index_page() -> None:
    body = f"""
<div class="hero">
<h1>Explorador reproducible de la zonificacion climatica del Maule</h1>
<p>
El recorrido principal sigue el escenario M0: primero se define la grilla,
se valida y extrae ERA5-Land, las series diarias se transforman en
descriptores climatologicos y luego se comparan HAC-Ward y SKATER.
Los archivos originales no se modifican; este sitio solo los presenta
de una forma mas legible.
</p>
</div>

<h2>Metodologia principal M0</h2>
<p class="stage-intro">
El diagrama muestra unicamente el alcance principal que se presenta en la memoria.
La extension M1 con topografia sigue disponible en el desplegable
<strong>Metodologia M1</strong> del menu lateral.
</p>

{methodology_diagram()}

<h2>Estado actual del pipeline M0</h2>
<div class="metrics">
<div class="metric"><strong>300</strong><small>celdas del dominio climatico</small></div>
<div class="metric"><strong>1991-2020</strong><small>periodo climatologico</small></div>
<div class="metric"><strong>15</strong><small>descriptores candidatos en M0</small></div>
<div class="metric"><strong>HAC / SKATER</strong><small>dos estrategias de zonificacion</small></div>
<div class="metric"><strong>K = 3</strong><small>seleccion usada en la iteracion actual</small></div>
</div>

<div class="note">
<strong>M1 se conserva, no se elimina.</strong>
La topografia y sus resultados permanecen accesibles desde el menu lateral,
pero ya no interrumpen la lectura del pipeline climatico principal.
</div>

<h2>Glosario tecnico</h2>
<p class="stage-intro">
Los siguientes formatos aparecen repetidamente como evidencia y trazabilidad.
</p>
{glossary_block()}
"""

    write_page(
        PAGE_INDEX,
        "Zonificacion climatica del Maule",
        body,
        "Explorador del pipeline principal M0 y extension M1",
    )


def build_grid_page() -> None:
    boundary_map, boundary_info = generate_boundary_map()

    boundary_content = """
<div class="note warning">
No se encontro suficiente informacion local para construir automaticamente
el comparador SUBDERE vs FAO GAUL.
</div>
"""

    if boundary_map is not None:
        boundary_content = f"""
<p class="simple-explainer">
SUBDERE es el limite utilizado por la metodologia actual. FAO GAUL se mantiene
solo como referencia del prototipo para visualizar si cambiar la frontera
administrativa altera la seleccion de celdas.
</p>
<div class="metrics">
<div class="metric">
<strong>SUBDERE</strong>
<small>limite regional utilizado</small>
</div>
<div class="metric">
<strong>{boundary_info["difference_cells"] if boundary_info["difference_cells"] is not None else "N/D"}</strong>
<small>celdas con clasificacion distinta entre limites</small>
</div>
</div>
<iframe class="map-frame" src="{escape(boundary_map.name)}"></iframe>
"""

    original_map = first_existing(
        "outputs/runs/oe1/act_1_1/grid_era5_15d0718/maps/grid_era5_interactivo.html",
        "outputs/maps/grid_era5_interactivo.html",
    )

    interactive_map = ""
    if original_map.exists():
        interactive_map = f"""
<h3>Mapa interactivo de la grilla</h3>
<p class="stage-intro">
Permite inspeccionar cada <code>pixel_id</code> directamente sobre el territorio.
</p>
<iframe class="map-frame" src="{escape(relative_url(original_map))}"></iframe>
"""

    body = f"""
<h1>Act. 1.1: Definicion de la unidad espacial canonica</h1>

{activity_story(
    question=(
        "¿Sobre que celdas se compararan todas las variables y resultados posteriores?"
    ),
    purpose=(
        "Antes de extraer clima se fija una unica grilla para que cada resultado "
        "pueda seguirse siempre mediante el mismo pixel_id."
    ),
    inputs="",
    process=(
        "Se reconstruye la grilla nativa ERA5-Land, se intersecta con el limite "
        "SUBDERE del Maule, se seleccionan las celdas cuyo centro cae dentro de "
        "la region y se construye la vecindad Rook."
    ),
    outputs="",
    next_step="",
)}

<div class="stage">
<h2>1.1.1 Seleccion de las celdas del Maule</h2>
<p class="simple-explainer">
La grilla nativa produce <strong>353 celdas que intersectan el Maule</strong>.
Al aplicar la regla definida para la memoria ---conservar la celda cuando su
centro nativo se encuentra dentro del limite SUBDERE--- quedan
<strong>302 celdas de analisis</strong>. Las otras 51 corresponden a celdas de borde
que tocan la region, pero cuyo centro queda fuera.
</p>

{boundary_content}
</div>

<div class="stage">
<h2>1.1.2 Grilla espacial ERA5-Land del Maule</h2>
<p class="stage-intro">
Este archivo guarda las 302 celdas seleccionadas, sus identificadores,
coordenadas, atributos espaciales y geometria. La columna
<code>geometry</code> se muestra truncada en la tabla para mantenerla legible.
</p>
{dataset_preview(GRID, "grid_table")}
</div>

<div class="stage">
<h2>1.1.3 Inspeccion cartografica</h2>
<p class="stage-intro">
La figura permite comprobar visualmente la posicion de las celdas y el limite regional.
</p>
{gallery(A11_RUN / "figures")}
{interactive_map}
</div>

{evidence_block(
    "Trazabilidad de Act. 1.1",
    "Figuras, mapas y archivos espaciales conservados por la actividad.",
    """
<div class="note">
No existe un log persistido especifico de esta ejecucion. No se genera uno
retroactivamente: la evidencia disponible se mantiene en los artefactos reales.
</div>
""",
)}
"""

    write_page(
        PAGE_GRID,
        "Act. 1.1: Unidad espacial ERA5-Land",
        body,
        "Definir las celdas sobre las que se ejecuta el resto del pipeline",
    )


def build_pilot_page() -> None:
    annual_qa = find_run_file(A12_RUN, ("annual_qa.csv",))
    missing_by_pixel = find_run_file(
        A12_RUN,
        ("*missing_by_pixel*.csv", "*missing*pixel*.csv"),
    )

    body = f"""
<h1>Act. 1.2: Piloto ERA5-Land y control de calidad</h1>

{activity_story(
    question=(
        "¿Las 302 celdas definidas en Act. 1.1 tienen datos ERA5-Land "
        "suficientemente completos para construir la climatologia?"
    ),
    purpose=(
        "La actividad prueba la extraccion antes de escalarla a treinta años y "
        "permite detectar celdas o bandas con problemas reales de disponibilidad."
    ),
    inputs="",
    process=(
        "Primero se ejecuta un piloto mensual en enero de 2024, luego se diagnostican "
        "las celdas con faltantes y finalmente se valida 2024 completo sobre el "
        "dominio climatico resultante."
    ),
    outputs="",
    next_step="",
)}

<h2>1.2.1 Piloto mensual: enero de 2024</h2>
<p class="simple-explainer">
Se prueban las 302 celdas durante 31 dias. El objetivo aqui no es construir
climatologia, sino comprobar que la estructura de la extraccion sea correcta
y revisar la disponibilidad de las nueve bandas utilizadas.
</p>

<ul class="compact-list">
<li><code>temperature_2m</code></li>
<li><code>temperature_2m_min</code></li>
<li><code>temperature_2m_max</code></li>
<li><code>dewpoint_temperature_2m</code></li>
<li><code>total_precipitation_sum</code></li>
<li><code>surface_net_solar_radiation_sum</code></li>
<li><code>u_component_of_wind_10m</code></li>
<li><code>v_component_of_wind_10m</code></li>
<li><code>potential_evaporation_sum</code></li>
</ul>

<div class="metrics">
<div class="metric"><strong>302</strong><small>celdas del piloto</small></div>
<div class="metric"><strong>31</strong><small>dias de enero 2024</small></div>
<div class="metric"><strong>9.362</strong><small>filas esperadas y obtenidas</small></div>
<div class="metric"><strong>0</strong><small>duplicados estructurales</small></div>
<div class="metric"><strong>2</strong><small>celdas con datos enmascarados</small></div>
</div>

<h2>1.2.2 Diagnostico de las dos celdas problemáticas</h2>
<p class="simple-explainer">
Las celdas <code>ERA5_r1252_c1077</code> y
<code>ERA5_r1256_c1074</code> aparecen sin datos durante todo enero.
<code>diagnose_missing.py</code> consulta fechas distribuidas entre 1991 y 2024
para comprobar que el problema no corresponde solamente a ese mes. No se imputan
valores: ambas celdas se registran como no disponibles para el dominio climatico.
</p>

{climate_domain_block()}

{evidence_block(
    "Logs del piloto y diagnostico temporal",
    "Los logs quedan junto al punto metodologico que explican para que el orden sea facil de seguir.",
    render_logs(LOGS_A12[:3]),
    open_by_default=False,
)}

<h2>1.2.3 Validacion anual 2024</h2>
<p class="simple-explainer">
Con las dos celdas anteriores fuera del dominio, la prueba anual se ejecuta sobre
300 celdas y los 366 dias de 2024. Primero se resume la completitud global con
<code>annual_qa.csv</code>; luego <code>missing_by_pixel.csv</code> comprueba si alguna
de las 300 celdas restantes conserva ausencias; finalmente los QA mensuales permiten
rastrear cada lote de extraccion.
</p>

<div class="metrics">
<div class="metric"><strong>300</strong><small>celdas validadas</small></div>
<div class="metric"><strong>366</strong><small>dias por celda</small></div>
<div class="metric"><strong>109.800</strong><small>filas esperadas y obtenidas</small></div>
<div class="metric"><strong>0</strong><small>duplicados</small></div>
<div class="metric"><strong>0</strong><small>missing en el dominio final</small></div>
</div>

<h3>QA anual</h3>
{optional_csv(annual_qa, "a12_annual_qa_clean")}

<h3>Missing por celda</h3>
{optional_csv(missing_by_pixel, "a12_missing_by_pixel_clean")}

<h3>QA mensual</h3>
{render_month_links(A12_RUN / "months")}

{evidence_block(
    "Metadata, reportes y logs restantes de Act. 1.2",
    "Evidencia tecnica adicional conservada para auditoria.",
    render_run_files(A12_RUN, "a12_clean") + render_logs(LOGS_A12[3:]),
)}
"""

    write_page(
        PAGE_PILOT,
        "Act. 1.2: Piloto y QA ERA5-Land",
        body,
        "De 302 celdas espaciales a un dominio climatico validado de 300 celdas",
    )


def build_baseline_page() -> None:
    baseline_qa = find_run_file(
        A13_RUN,
        ("*baseline*qa*.csv", "*qa*baseline*.csv", "*qa*.csv"),
    )
    yearly_summary = find_run_file(
        A13_RUN,
        ("*yearly*summary*.csv", "*annual*summary*.csv", "*year*.csv"),
    )

    body = f"""
<h1>Act. 1.3: Extraccion reproducible ERA5-Land 1991-2020</h1>

{activity_story(
    question=(
        "¿Se puede construir para las 300 celdas una serie diaria completa y "
        "consistente durante todo el periodo 1991-2020?"
    ),
    purpose=(
        "Esta actividad construye la base temporal de treinta años que luego se "
        "transformara en descriptores climatologicos por celda."
    ),
    inputs="",
    process=(
        "La extraccion se ejecuta por años, se valida cada lote y despues se "
        "consolida el periodo completo manteniendo siempre las mismas 300 celdas."
    ),
    outputs="",
    next_step="",
)}

<h2>1.3.1 Dataset ERA5-Land 1991-2020</h2>
<p class="simple-explainer">
El resultado contiene una fila por combinacion <code>fecha + pixel_id</code>.
Cada una de las 300 celdas posee 10.958 fechas diarias, por lo que el archivo
completo contiene 3.287.400 registros.
</p>

<div class="metrics">
<div class="metric"><strong>300</strong><small>celdas climaticas</small></div>
<div class="metric"><strong>10.958</strong><small>fechas por celda</small></div>
<div class="metric"><strong>3.287.400</strong><small>filas totales</small></div>
</div>

{dataset_preview(RAW_ERA5, "raw_era5_story")}

<h2>1.3.2 QA global y resumen por año</h2>
<p class="simple-explainer">
El QA global verifica el archivo completo despues de unir todos los lotes anuales.
Se comprueba que no aparezcan huecos, duplicados ni años con una cantidad inesperada
de observaciones. El resultado final reporta cero missing y cero duplicados.
</p>

<div class="metrics">
<div class="metric"><strong>0</strong><small>missing reportados</small></div>
<div class="metric"><strong>0</strong><small>duplicados reportados</small></div>
</div>

{optional_csv(baseline_qa, "a13_baseline_qa_clean")}
{optional_csv(yearly_summary, "a13_yearly_summary_clean")}

{evidence_block(
    "1.3.3 Metadata, reportes y logs",
    "Trazabilidad de la extraccion 1991-2020 y de los controles ejecutados.",
    render_run_files(A13_RUN, "a13_clean") + render_logs(LOGS_A13),
)}
"""

    write_page(
        PAGE_BASELINE,
        "Act. 1.3: ERA5-Land 1991-2020",
        body,
        "Serie diaria completa para 300 celdas durante el periodo climatologico",
    )


def build_processed_page() -> None:
    body = f"""
<h1>Act. 1.4: Transformaciones fisicas y QA climatico</h1>

{activity_story(
    question=(
        "¿Como convertir las variables nativas de ERA5-Land en magnitudes "
        "fisicas faciles de interpretar y utilizar?"
    ),
    purpose=(
        "Las unidades RAW son correctas para el reanalisis, pero antes de construir "
        "climatologias deben quedar expresadas de forma clara y consistente."
    ),
    inputs="",
    process=(
        "Se convierten temperatura, precipitacion y radiacion; se deriva la magnitud "
        "del viento y VPD; y se aplican controles fisicos sin modificar los datos RAW."
    ),
    outputs="",
    next_step="",
)}

<h2>1.4.1 Dataset diario con variables fisicas</h2>
<p class="stage-intro">
Se mantienen las mismas 3.287.400 observaciones de Act. 1.3; lo que cambia son
las unidades y las variables derivadas utilizadas posteriormente para resumir clima.
</p>
{dataset_preview(PROCESSED_ERA5, "processed_era5_story")}

{evidence_block(
    "1.4.2 QA, metadata, reporte y log",
    "Evidencia tecnica de las transformaciones y controles fisicos aplicados.",
    render_run_files(A14_RUN, "a14_story") + "<h3>Log de ejecucion</h3>" + render_logs(LOGS_A14),
)}
"""

    write_page(
        PAGE_PROCESSED,
        "Act. 1.4: Variables fisicas procesadas",
        body,
        "Convertir ERA5-Land a variables fisicamente interpretables antes de resumir clima",
    )


def build_features_page() -> None:
    body = f"""
<h1>Act. 1.5: Construccion de descriptores climatologicos M0</h1>

{activity_story(
    question=(
        "¿Como representar el clima de cada celda sin utilizar directamente millones "
        "de registros diarios en el clustering?"
    ),
    purpose=(
        "El clustering debe comparar lugares segun su clima caracteristico, no dias individuales."
    ),
    inputs="",
    process=(
        "La serie 1991-2020 se resume mediante climatologias y descriptores de temperatura, "
        "precipitacion, heladas, radiacion, VPD y viento."
    ),
    outputs="",
    next_step="",
)}

<p class="simple-explainer">
Hasta Act. 1.4 una fila representa <code>fecha + pixel_id</code>. Desde Act. 1.5,
cada fila representa una de las <strong>300 celdas</strong> y sus columnas resumen
el comportamiento climatico 1991-2020. El resultado preliminar contiene
<strong>15 descriptores climatologicos</strong> por celda y constituye la matriz M0.
</p>

<h2>1.5.1 Matriz de descriptores climatologicos M0</h2>
{dataset_preview(M0_FEATURES, "m0_features_story")}

{evidence_block(
    "1.5.2 QA, metadata, reporte y log",
    "Evidencia de la construccion de los descriptores y del control de una fila por celda.",
    render_run_files(A15_RUN, "a15_story") + "<h3>Log de ejecucion</h3>" + render_logs(LOGS_A15),
)}
"""

    write_page(
        PAGE_FEATURES,
        "Act. 1.5: Descriptores climatologicos M0",
        body,
        "De series diarias a una representacion climatica de largo plazo por celda",
    )


def build_redundancy_page() -> None:
    body = f"""
<h1>
Act. 2.1: Diagnostico de redundancia de M0
</h1>

{
        activity_story(
            question=(
                "¿Las 15 features de M0 aportan informacion distinta "
                "o algunas describen casi el mismo gradiente climatico?"
            ),
            purpose=(
                "Variables muy correlacionadas pueden sobreponderar un mismo "
                "fenomeno en las distancias. El objetivo es diagnosticar "
                "redundancia sin eliminar variables mecanicamente."
            ),
            inputs=("Matriz M0 de 300 celdas por 15 features climatologicas."),
            process=(
                "Se calcula correlacion de Pearson y se marcan pares con "
                "|r| >= 0.90 para revision metodologica. El umbral es una "
                "bandera de diagnostico, no una regla automatica."
            ),
            outputs=(
                "Mapa de correlaciones, pares redundantes y justificacion "
                "de la seleccion de variables que representara M0."
            ),
            next_step=(
                "La siguiente vista muestra las siete variables climaticas "
                "retenidas antes de estandarizarlas."
            ),
        )
    }

<h2>2.1.1 Evidencia principal de redundancia</h2>

{gallery(REDUNDANCY_RUN)}

{
        evidence_block(
            "2.1.2 Tablas, metadata y reporte del diagnostico",
            (
                "Matrices y listados numericos usados para justificar "
                "la seleccion. Se dejan colapsados para separar diagnostico "
                "visual de evidencia exhaustiva."
            ),
            render_run_files(
                REDUNDANCY_RUN,
                "redundancy_story",
            ),
        )
    }
"""

    write_page(
        PAGE_REDUNDANCY,
        "Act. 2.1: Redundancia M0",
        body,
        (
            "Evitar que variables casi equivalentes dominen "
            "la representacion multivariada"
        ),
    )


def build_selected_page() -> None:
    body = f"""
<h1>
Act. 2.1: Variables climaticas retenidas para M0
</h1>

{
        activity_story(
            question=(
                "¿Que conjunto reducido conserva dimensiones climaticas "
                "fisicamente distintas sin repetir excesivamente informacion?"
            ),
            purpose=(
                "Construir una representacion climatica mas parsimoniosa "
                "antes de estandarizar y aplicar PCA."
            ),
            inputs=("Las 15 features originales y el diagnostico de correlacion."),
            process=(
                "Se conservan siete variables climaticas representativas. "
                "La decision combina correlacion y significado fisico; "
                "no corresponde a una eliminacion ciega por umbral."
            ),
            outputs=(
                "Matriz de 300 celdas por siete variables aun expresadas "
                "en sus unidades fisicas originales."
            ),
            next_step=(
                "La estandarizacion z-score coloca las siete variables "
                "en una escala comparable antes de PCA."
            ),
        )
    }

<h2>2.1.3 Matriz seleccionada en unidades fisicas</h2>

{
        dataset_preview(
            M0_SELECTED,
            "selected_raw_story",
        )
    }

{
        evidence_block(
            "2.1.4 Evidencia del run de seleccion",
            (
                "Parametros, scaler posterior, metadata y reporte "
                "asociados al run de preprocesamiento M0."
            ),
            render_run_files(
                STANDARD_RUN,
                "selected_story",
            ),
        )
    }
"""

    write_page(
        PAGE_SELECTED,
        "Act. 2.1: 7 variables M0",
        body,
        ("Representacion climatica parsimoniosa antes de la estandarizacion"),
    )


def build_zscore_page() -> None:
    body = f"""
<h1>
Act. 2.1: Estandarizacion z-score de M0
</h1>

{
        activity_story(
            question=(
                "¿Como impedir que una variable domine PCA solamente "
                "porque esta medida en una escala numerica mas grande?"
            ),
            purpose=(
                "PCA y las distancias son sensibles a escala. Temperatura, "
                "precipitacion, radiacion y VPD deben entrar en condiciones "
                "comparables."
            ),
            inputs=(
                "Las siete variables climaticas seleccionadas en sus unidades fisicas."
            ),
            process=(
                "Cada variable se centra y escala con z-score: "
                "media aproximadamente cero y desviacion estandar uno."
            ),
            outputs=("Matriz estandarizada de 300 celdas por siete variables."),
            next_step=(
                "Act. 2.2 usa esta matriz para obtener componentes "
                "principales no correlacionados."
            ),
        )
    }

<div class="result-banner">
<strong>Importante:</strong>
despues del z-score los numeros ya no son grados Celsius,
milimetros o kPa. Indican cuantas desviaciones estandar se encuentra
una celda por encima o debajo de la media regional de cada variable.
</div>

<h2>2.1.5 Matriz estandarizada</h2>

{
        dataset_preview(
            M0_STANDARDIZED,
            "m0_zscore_story",
        )
    }

{
        evidence_block(
            "2.1.6 Parametros del scaler y QA",
            (
                "Permite reconstruir exactamente la transformacion "
                "de las variables seleccionadas."
            ),
            render_run_files(
                STANDARD_RUN,
                "zscore_story",
            ),
        )
    }
"""

    write_page(
        PAGE_ZSCORE,
        "Act. 2.1: Z-score M0",
        body,
        ("Poner todas las variables en una escala comparable antes de PCA"),
    )


def build_pca_page() -> None:
    body = f"""
<h1>
Act. 2.2: PCA del escenario climatico M0
</h1>

{
        activity_story(
            question=(
                "¿Se puede representar la estructura conjunta de las siete "
                "variables climaticas con menos dimensiones sin perder "
                "demasiada informacion?"
            ),
            purpose=(
                "Las variables aun comparten estructura. PCA crea ejes "
                "ortogonales que condensan los principales gradientes "
                "multivariados antes del clustering."
            ),
            inputs=("Matriz z-score M0: 300 celdas por siete variables."),
            process=(
                "Se ajusta PCA y se retienen componentes hasta superar "
                "90 % de varianza acumulada."
            ),
            outputs=(
                "Tres componentes principales, PC1-PC3, que retienen "
                "aproximadamente 95.31 % de la varianza de M0."
            ),
            next_step=(
                "HAC-Ward y SKATER reciben exactamente estos tres scores "
                "como espacio comun de clustering."
            ),
        )
    }

<div class="result-banner">
<strong>PCA no crea zonas.</strong>
Solo cambia la representacion: siete variables correlacionadas
se resumen en tres coordenadas multivariadas. Las zonas aparecen
recien en Act. 2.3 y 2.4.
</div>

<h2>2.2.1 Scores por celda</h2>

{
        dataset_preview(
            PCA_SCORES,
            "pca_scores_story",
        )
    }

<h2>2.2.2 Varianza explicada y loadings</h2>

{gallery(PCA_RUN / "figures")}

{
        evidence_block(
            "2.2.3 Tablas, metadata y reporte PCA",
            (
                "Incluye varianza por componente, cargas de las variables "
                "y parametros que permiten interpretar y reproducir PCA."
            ),
            render_run_files(
                PCA_RUN,
                "pca_story",
            ),
        )
    }
"""

    write_page(
        PAGE_PCA,
        "Act. 2.2: PCA M0",
        body,
        (
            "Reducir siete dimensiones climaticas a tres ejes "
            "multivariados antes del clustering"
        ),
    )


def build_hac_page() -> None:
    body = f"""
<h1>
Act. 2.3: HAC-Ward sobre M0
</h1>

{
        activity_story(
            question=(
                "¿Que grupos aparecen si las celdas se agrupan solo por "
                "similitud climatica, sin obligarlas a ser vecinas?"
            ),
            purpose=(
                "HAC-Ward funciona como referencia no espacial. "
                "Permite observar la estructura multivariada antes de "
                "imponer continuidad geografica."
            ),
            inputs=("PC1, PC2 y PC3 de las 300 celdas M0."),
            process=(
                "Se construye un clustering jerarquico Ward y se cortan "
                "soluciones K=2..10. Para cada K se calculan metricas "
                "internas y tamanos de cluster."
            ),
            outputs=(
                "Etiquetas HAC para cada pixel_id y cada K, dendrograma, "
                "Silhouette, Davies-Bouldin, WSS y mapas."
            ),
            next_step=(
                "SKATER repite el problema sobre el mismo espacio PCA, "
                "pero introduciendo contigüidad Rook para contrastar "
                "cuanto cambia la regionalizacion."
            ),
        )
    }

<div class="result-banner">
<strong>Lectura:</strong>
si HAC separa dos celdas climaticamente parecidas puede asignarlas
al mismo cluster aunque esten lejos entre si. Esa libertad es
precisamente lo que luego se contrasta con SKATER.
</div>

<h2>2.3.1 Etiquetas HAC por pixel y K</h2>

{
        dataset_preview(
            HAC_TABLE,
            "hac_labels_story",
        )
    }

<h2>2.3.2 Dendrograma, metricas y mapas</h2>

{gallery(HAC_RUN / "figures")}

{
        evidence_block(
            "2.3.3 Tablas y evidencia completa del run HAC",
            (
                "Metricas K=2..10, metadata, manifest y reporte "
                "que sustentan las figuras superiores."
            ),
            render_run_files(
                HAC_RUN,
                "hac_story",
            ),
        )
    }
"""

    write_page(
        PAGE_HAC,
        "Act. 2.3: HAC-Ward M0",
        body,
        ("Referencia de clustering climatico sin restriccion de contigüidad espacial"),
    )


def build_skater_page() -> None:
    body = f"""
<h1>
Act. 2.4: SKATER sobre M0
</h1>

{
        activity_story(
            question=(
                "¿Que zonas aparecen cuando, ademas de similitud climatica, "
                "se exige que cada region sea espacialmente contigua?"
            ),
            purpose=(
                "Una zonificacion cartografica regional debe evaluar "
                "explicitamente la espacialidad. SKATER introduce la "
                "vecindad Rook como restriccion del clustering."
            ),
            inputs=(
                "Los mismos PC1-PC3 de M0 utilizados por HAC y el grafo "
                "Rook de las 300 celdas."
            ),
            process=(
                "SKATER corta un arbol espacial para producir K=2..10 "
                "regiones conectadas. Se calculan las mismas metricas "
                "internas y se verifica fragmentacion."
            ),
            outputs=(
                "Etiquetas SKATER por pixel_id y K, metricas, QA "
                "de conectividad y mapas contiguos."
            ),
            next_step=(
                "Act. 2.5 revisa las soluciones M0 de HAC-Ward y SKATER "
                "para seleccionar un K defendible para el escenario principal."
            ),
        )
    }

<div class="result-banner">
<strong>Diferencia con HAC:</strong>
SKATER puede aceptar una separacion interna algo peor si eso es
necesario para evitar clusters geograficamente fragmentados.
Por eso comparar ambos metodos es parte del experimento y no
una competencia para declarar uno universalmente mejor.
</div>

<h2>2.4.1 Etiquetas SKATER por pixel y K</h2>

{
        dataset_preview(
            SKATER_TABLE,
            "skater_labels_story",
        )
    }

<h2>2.4.2 Metricas, conectividad y mapas</h2>

{gallery(SKATER_RUN / "figures")}

{
        evidence_block(
            "2.4.3 Tablas y evidencia completa del run SKATER",
            (
                "Metricas K=2..10 y controles de contigüidad "
                "que sustentan la regionalizacion."
            ),
            render_run_files(
                SKATER_RUN,
                "skater_story",
            ),
        )
    }
"""

    write_page(
        PAGE_SKATER,
        "Act. 2.4: SKATER M0",
        body,
        ("Regionalizacion climatica con restriccion explicita de contigüidad Rook"),
    )


def build_map_page() -> None:
    (
        dual_map,
        comparison,
    ) = generate_dual_cluster_map()

    difference_map = generate_difference_map()

    body = f"""
<h1>
Comparacion exploratoria M0: HAC-Ward vs SKATER
</h1>

{
        activity_story(
            question=(
                "¿Donde cambian las asignaciones cuando se pasa de un "
                "clustering puramente multivariado a uno espacialmente contiguo?"
            ),
            purpose=(
                "Inspeccionar visualmente la sensibilidad de las fronteras "
                "al metodo antes de seleccionar K y antes de la comparacion "
                "formal de Act. 2.6."
            ),
            inputs=(
                "Etiquetas HAC y SKATER M0 para K=2..10 sobre las mismas 300 celdas."
            ),
            process=(
                "Se alinean etiquetas equivalentes mediante Hungarian "
                "solo para visualizacion y se muestran mapas sincronizados "
                "y celdas de acuerdo/desacuerdo."
            ),
            outputs=(
                "Comparador cartografico interactivo y tabla descriptiva "
                "de coincidencia por K."
            ),
            next_step=(
                "La seleccion formal de K integra metricas internas, estructura espacial "
                "y revision cartografica de las soluciones M0."
            ),
        )
    }
"""

    if dual_map is None:
        body += """
<div class="note warning">
No fue posible generar el comparador porque no se encontraron
los GeoPackage de HAC y SKATER.
</div>
"""
    else:
        body += f"""
<h2>Comparador sincronizado</h2>
<p class="stage-intro">
Izquierda: HAC-Ward sin restriccion espacial. Derecha: SKATER
con Rook. Las etiquetas de color se alinean para facilitar
la comparacion visual, porque los numeros originales de cluster
son arbitrarios.
</p>

<iframe
class="map-frame dual"
src="{escape(dual_map.name)}"
>
</iframe>
"""

    if not comparison.empty:
        body += dataframe_block(
            df=comparison,
            table_id="visual_comparison_story",
            path=(OUT / "comparacion_visual_hac_skater.csv"),
            total_rows=len(comparison),
            total_cols=len(comparison.columns),
            description=(
                "Apoyo visual despues de alinear etiquetas. "
                "Esta coincidencia no es ARI y no se utiliza "
                "como sustituto de la comparacion estadistica formal."
            ),
        )

    if difference_map is not None:
        body += evidence_block(
            "Mapa interactivo de diferencias por K",
            (
                "Rojo identifica celdas cuya asignacion difiere "
                "despues de alinear las etiquetas; gris identifica "
                "acuerdo. Puedes cambiar K desde las capas."
            ),
            f"""
<iframe
class="map-frame"
src="{escape(difference_map.name)}"
>
</iframe>
""",
            open_by_default=True,
        )

    write_page(
        PAGE_MAP,
        "Comparacion exploratoria HAC-Ward vs SKATER",
        body,
        ("Donde cambia la zonificacion M0 cuando se impone contigüidad espacial"),
    )


def official_image_grid(
    items: list[tuple[str, Path]],
) -> str:
    figures = []

    for title, path in items:
        if not path.exists():
            figures.append(
                f"""
<figure>
<figcaption>
{escape(title)}: archivo no encontrado
</figcaption>
</figure>
"""
            )
            continue

        url = relative_url(path)

        figures.append(
            f"""
<figure>
<a href="{escape(url)}" target="_blank">
<img
src="{escape(url)}"
loading="lazy"
alt="{escape(title)}"
>
</a>
<figcaption>
<strong>{escape(title)}</strong>
<br>
{escape(path.relative_to(ROOT))}
</figcaption>
</figure>
"""
        )

    return '<div class="gallery">' + "".join(figures) + "</div>"


def candidate_k_grid(
    k: int,
) -> str:
    items = [
        (
            f"M0 HAC K={k}",
            HAC_RUN / "figures" / "maps" / f"hac_k{k}.png",
        ),
        (
            f"M0 SKATER K={k}",
            SKATER_RUN / "figures" / "maps" / f"skater_k{k}.png",
        ),
    ]

    return official_image_grid(items)


def candidate_k_grid_extended(
    k: int,
) -> str:
    items = [
        (
            f"M0 HAC K={k}",
            HAC_RUN / "figures" / "maps" / f"hac_k{k}.png",
        ),
        (
            f"M0 SKATER K={k}",
            SKATER_RUN / "figures" / "maps" / f"skater_k{k}.png",
        ),
        (
            f"M1 HAC K={k}",
            M1_HAC_RUN / "figures" / "maps" / f"hac_k{k}.png",
        ),
        (
            f"M1 SKATER K={k}",
            M1_SKATER_RUN / "figures" / "maps" / f"skater_k{k}.png",
        ),
    ]

    return official_image_grid(items)


def selected_feature_count(
    path: Path,
) -> int | None:
    if not path.exists():
        return None

    try:
        columns = list(pq.ParquetFile(path).schema.names)
    except (OSError, ValueError):
        return None

    excluded = {
        "pixel_id",
        "longitude",
        "latitude",
    }

    return len([column for column in columns if column not in excluded])


def pca_selected_summary(
    run_dir: Path,
) -> tuple[int | None, float | None]:
    path = run_dir / "explained_variance.csv"

    if not path.exists():
        return (
            None,
            None,
        )

    try:
        df = pd.read_csv(path)
    except (
        OSError,
        UnicodeError,
        ValueError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ):
        return (
            None,
            None,
        )

    required = {
        "selected_90pct",
        "cumulative_variance_pct",
    }

    if not required.issubset(df.columns):
        return (
            None,
            None,
        )

    selected_raw = df["selected_90pct"]

    if pd.api.types.is_bool_dtype(selected_raw):
        mask = selected_raw
    else:
        mask = (
            selected_raw.astype(str)
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                    "yes",
                ]
            )
        )

    selected = df[mask]

    if selected.empty:
        return (
            0,
            None,
        )

    return (
        len(selected),
        float(selected["cumulative_variance_pct"].iloc[-1]),
    )


def build_m1_scenario_page() -> None:
    body = f"""
<h1>
Act. 1.6 y 1.7: Topografia y escenarios M0/M1
</h1>

<div class="hero">
<p>
M0 sigue siendo la zonificacion climatica principal.
M1 no pretende aumentar artificialmente la resolucion de ERA5-Land:
es un experimento de sensibilidad para preguntar si la estructura
obtenida cambia al describir tambien el relieve contenido dentro
de cada celda climatica.
</p>
</div>

{
        activity_story(
            question=(
                "¿Cuanto cambia la representacion y la zonificacion "
                "si al clima se agrega informacion del relieve?"
            ),
            purpose=(
                "Separar el resultado principal M0 de una prueba explicita "
                "de sensibilidad topografica, manteniendo el mismo dominio "
                "de 300 celdas."
            ),
            inputs=(
                "Las 15 features climaticas de M0 y cinco descriptores "
                "topograficos candidatos calculados sobre DEM."
            ),
            process=(
                "Act. 1.6 caracteriza topografia y compara fuentes DEM. "
                "Act. 1.7 hace un join exacto por pixel_id y construye "
                "M1 sin modificar la resolucion fisica de ERA5-Land."
            ),
            outputs=(
                "Matriz M1 preliminar de 300 celdas por 20 features "
                "candidatas: 15 climaticas y cinco topograficas."
            ),
            next_step=(
                "Act. 2.1 M1 estudia redundancia para decidir que descriptor "
                "topografico aporta informacion no excesivamente duplicada."
            ),
        )
    }

<div class="domain-flow">
<div class="domain-box">
<strong>15</strong>
<span>features climaticas</span>
</div>
<div class="domain-arrow">+</div>
<div class="domain-box">
<strong>5</strong>
<span>features topograficas candidatas</span>
</div>
<div class="domain-arrow">→</div>
<div class="domain-box">
<strong>20</strong>
<span>features candidatas M1</span>
</div>
</div>

<h2>1.6.1 Caracterizacion topografica</h2>

{gallery(A16_TOPO_RUN)}

{
        evidence_block(
            "Evidencia tecnica de Act. 1.6",
            (
                "Resultados de evaluacion de la fuente DEM "
                "y de los descriptores topograficos candidatos."
            ),
            render_run_files(
                A16_TOPO_RUN,
                "a16_topography_story",
            ),
        )
    }

<h2>1.7.1 Matriz M1 construida por pixel_id</h2>

{
        dataset_preview(
            M1_FEATURES,
            "m1_features_story",
        )
    }

{
        evidence_block(
            "Evidencia tecnica de Act. 1.7",
            (
                "QA del join M0 + topografia, metadata y reporte "
                "de la construccion del escenario de sensibilidad."
            ),
            render_run_files(
                A17_M1_RUN,
                "a17_m1_story",
            ),
        )
    }
"""

    write_page(
        PAGE_M1,
        "Act. 1.6 y 1.7: Escenarios M0/M1",
        body,
        (
            "Agregar relieve como sensibilidad sin cambiar "
            "la resolucion climatica de ERA5-Land"
        ),
    )


def build_m1_preprocessing_page() -> None:
    body = f"""
<h1>
Act. 2.1 M1: Redundancia, seleccion y estandarizacion
</h1>

{
        activity_story(
            question=(
                "¿Que componente topografica puede agregarse a las siete "
                "variables climaticas sin convertir M1 en un bloque "
                "dominado por variables de relieve redundantes?"
            ),
            purpose=(
                "Mantener M1 comparable con M0 y aislar el efecto de una "
                "dimension topografica interpretable."
            ),
            inputs=("Matriz M1 preliminar de 20 features candidatas."),
            process=(
                "Se diagnostican correlaciones clima-clima, topo-topo y "
                "clima-topografia. Se mantienen las siete variables de M0 "
                "y se incorpora relief_p90_p10_m. Luego las ocho variables "
                "se estandarizan con z-score."
            ),
            outputs=(
                "Matriz M1 seleccionada y matriz estandarizada "
                "de 300 celdas por ocho variables."
            ),
            next_step=(
                "Act. 2.2 M1 ejecuta un PCA independiente para evaluar "
                "como la incorporacion de relieve redistribuye la varianza."
            ),
        )
    }

<div class="domain-flow">
<div class="domain-box">
<strong>20</strong>
<span>features candidatas</span>
</div>
<div class="domain-arrow">→</div>
<div class="domain-box">
<strong>8</strong>
<span>7 clima + relief_p90_p10_m</span>
</div>
<div class="domain-arrow">→</div>
<div class="domain-box">
<strong>z-score</strong>
<span>escala comparable</span>
</div>
</div>

<h2>2.1 M1.1 Diagnostico de redundancia</h2>

{gallery(M1_REDUNDANCY_RUN)}

{
        evidence_block(
            "Tablas del diagnostico M1",
            (
                "Correlaciones y decisiones que sustentan la eleccion "
                "de una sola dimension topografica representativa."
            ),
            render_run_files(
                M1_REDUNDANCY_RUN,
                "m1_redundancy_story",
            ),
        )
    }

<h2>2.1 M1.2 Variables seleccionadas</h2>

{
        dataset_preview(
            M1_SELECTED,
            "m1_selected_story",
        )
    }

<h2>2.1 M1.3 Variables estandarizadas</h2>

{
        dataset_preview(
            M1_STANDARDIZED,
            "m1_standardized_story",
        )
    }

{
        evidence_block(
            "Scaler, metadata y reporte M1",
            ("Parametros necesarios para reconstruir la estandarizacion de M1."),
            render_run_files(
                M1_STANDARD_RUN,
                "m1_standard_story",
            ),
        )
    }
"""

    write_page(
        PAGE_M1_PREP,
        "Act. 2.1 M1: Preprocesamiento",
        body,
        ("Mantener comparabilidad con M0 e introducir una dimension de relieve"),
    )


def build_m1_pca_page() -> None:
    body = f"""
<h1>
Act. 2.2 M1: PCA de clima + relieve
</h1>

{
        activity_story(
            question=(
                "¿La incorporacion de relief_p90_p10_m cambia la dimension "
                "necesaria para resumir el sistema multivariado?"
            ),
            purpose=(
                "Evaluar sensibilidad de la representacion antes de comparar "
                "zonificaciones. M1 se ajusta independientemente de M0."
            ),
            inputs=("Matriz estandarizada M1 de 300 celdas por ocho variables."),
            process=(
                "Se ajusta PCA nuevamente y se retienen componentes "
                "hasta superar 90 % de varianza acumulada."
            ),
            outputs=(
                "Tres componentes M1 que retienen aproximadamente "
                "93.70 % de la varianza; el relieve participa en la "
                "estructura retenida sin aumentar el numero de PCs."
            ),
            next_step=(
                "HAC y SKATER M1 utilizan estos tres componentes "
                "para repetir exactamente el experimento de clustering."
            ),
        )
    }

<div class="result-banner">
<strong>Resultado:</strong>
M0 y M1 requieren tres PCs. La topografia redistribuye parte de
la varianza entre componentes, pero no obliga a aumentar la
dimensionalidad retenida bajo el umbral de 90 %.
</div>

<h2>2.2 M1.1 Scores por celda</h2>

{
        dataset_preview(
            M1_PCA_SCORES,
            "m1_pca_scores_story",
        )
    }

<h2>2.2 M1.2 Varianza y loadings</h2>

{gallery(M1_PCA_RUN / "figures")}

{
        evidence_block(
            "Tablas, metadata, reporte y log PCA M1",
            (
                "Evidencia para interpretar cuanto aporta cada variable "
                "y reproducir la transformacion."
            ),
            (
                render_run_files(
                    M1_PCA_RUN,
                    "m1_pca_story",
                )
                + "<h3>Log de ejecucion</h3>"
                + render_logs(LOGS_M1_PCA)
            ),
        )
    }
"""

    write_page(
        PAGE_M1_PCA,
        "Act. 2.2 M1: PCA",
        body,
        ("Sensibilidad de la representacion multivariada al incorporar relieve"),
    )


def build_m1_hac_page() -> None:
    body = f"""
<h1>
Act. 2.3 M1: HAC-Ward
</h1>

{
        activity_story(
            question=(
                "¿Cuanto cambia la estructura no espacial de los clusters "
                "cuando el espacio PCA incorpora relieve?"
            ),
            purpose=(
                "Repetir la rama HAC bajo M1 para medir sensibilidad "
                "respecto del escenario climatico principal M0."
            ),
            inputs=("PC1-PC3 de M1 para las mismas 300 celdas."),
            process=(
                "Se aplica HAC-Ward para K=2..10 con el mismo esquema "
                "de metricas utilizado en M0."
            ),
            outputs=("Etiquetas HAC M1, metricas internas, WSS, dendrograma y mapas."),
            next_step=(
                "Act. 2.5 compara estabilidad M0-M1 para cada K "
                "y la integra con el resto de los criterios."
            ),
        )
    }

<h2>2.3 M1.1 Etiquetas por celda</h2>

{
        dataset_preview(
            M1_HAC_TABLE,
            "m1_hac_labels_story",
        )
    }

<h2>2.3 M1.2 Metricas, dendrograma y mapas</h2>

{gallery(M1_HAC_RUN / "figures")}

{
        evidence_block(
            "Evidencia completa HAC M1",
            (
                "Tablas, metadata, reporte y log de la rama "
                "no espacial del escenario de sensibilidad."
            ),
            (
                render_run_files(
                    M1_HAC_RUN,
                    "m1_hac_story",
                )
                + "<h3>Log de ejecucion</h3>"
                + render_logs(LOGS_M1_HAC)
            ),
        )
    }
"""

    write_page(
        PAGE_M1_HAC,
        "Act. 2.3 M1: HAC-Ward",
        body,
        ("Sensibilidad del clustering no espacial a la incorporacion de relieve"),
    )


def build_m1_skater_page() -> None:
    body = f"""
<h1>
Act. 2.4 M1: SKATER
</h1>

{
        activity_story(
            question=(
                "¿Cuanto cambia la regionalizacion espacialmente contigua "
                "cuando se incorpora relieve a la representacion?"
            ),
            purpose=(
                "Repetir la rama espacial bajo M1 manteniendo el mismo "
                "grafo Rook y el mismo rango K=2..10."
            ),
            inputs=("PC1-PC3 de M1 y grafo Rook comun de 300 celdas."),
            process=(
                "Se ejecuta SKATER para K=2..10 y se comprueba "
                "que cada cluster sea espacialmente conectado."
            ),
            outputs=(
                "Etiquetas SKATER M1, metricas internas, QA de conectividad "
                "y mapas de las regionalizaciones."
            ),
            next_step=(
                "Act. 2.5 combina M0 y M1 de ambas ramas para decidir "
                "un unico K comparable."
            ),
        )
    }

<h2>2.4 M1.1 Etiquetas por celda</h2>

{
        dataset_preview(
            M1_SKATER_TABLE,
            "m1_skater_labels_story",
        )
    }

<h2>2.4 M1.2 Metricas, conectividad y mapas</h2>

{gallery(M1_SKATER_RUN / "figures")}

{
        evidence_block(
            "Evidencia completa SKATER M1",
            ("Tablas, QA espacial, metadata, reporte y log."),
            (
                render_run_files(
                    M1_SKATER_RUN,
                    "m1_skater_story",
                )
                + "<h3>Log de ejecucion</h3>"
                + render_logs(LOGS_M1_SKATER)
            ),
        )
    }
"""

    write_page(
        PAGE_M1_SKATER,
        "Act. 2.4 M1: SKATER",
        body,
        ("Sensibilidad de la regionalizacion contigua a la incorporacion de relieve"),
    )


def scenario_csv_preview(
    path: Path,
    table_id: str,
    scenario: str,
) -> str:
    if not path.exists():
        return missing_block(path)

    try:
        df = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return csv_preview(path, table_id)

    target = scenario.upper()
    scenario_columns = [
        column for column in df.columns
        if str(column).lower() in {"scenario", "escenario", "dataset", "space"}
    ]

    for column in scenario_columns:
        mask = df[column].astype(str).str.upper().str.contains(target, na=False)
        if mask.any():
            df = df[mask].copy()
            break

    drop_token = "m1" if target == "M0" else "m0"
    keep_columns = [
        column for column in df.columns
        if drop_token not in str(column).lower()
    ]
    if keep_columns:
        df = df[keep_columns]

    return dataframe_block(
        df=df,
        table_id=table_id,
        path=path,
        total_rows=len(df),
        total_cols=len(df.columns),
        description="",
    )


def scenario_dataset_preview(
    path: Path,
    table_id: str,
    scenario: str,
) -> str:
    if not path.exists():
        return missing_block(path)

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        return missing_block(path)

    target = scenario.upper()
    drop_token = "m1" if target == "M0" else "m0"
    keep_columns = [
        column for column in df.columns
        if drop_token not in str(column).lower()
    ]
    if keep_columns:
        df = df[keep_columns]

    return dataframe_block(
        df=df.head(300),
        table_id=table_id,
        path=path,
        total_rows=len(df),
        total_cols=len(df.columns),
        description="",
    )


def gallery_matching(
    directory: Path,
    include: tuple[str, ...],
    exclude: tuple[str, ...] = (),
) -> str:
    if not directory.exists():
        return missing_block(directory)

    images: list[Path] = []
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        images.extend(directory.rglob(pattern))

    selected = []
    for image_path in sorted(set(images)):
        name = str(image_path.relative_to(directory)).lower()
        if include and not all(token.lower() in name for token in include):
            continue
        if any(token.lower() in name for token in exclude):
            continue
        selected.append(image_path)

    if not selected:
        return """
<div class="note">
No se encontraron figuras especificas con ese nombre. Los archivos originales
se conservan en el run y pueden consultarse desde la vista extendida M1.
</div>
"""

    figures = []
    for image_path in selected:
        url = relative_url(image_path)
        figures.append(
            f"""
<figure>
<a href="{escape(url)}" target="_blank">
<img src="{escape(url)}" loading="lazy" alt="{escape(image_path.name)}">
</a>
<figcaption>{escape(image_path.relative_to(ROOT))}</figcaption>
</figure>
"""
        )

    return '<div class="gallery">' + "".join(figures) + "</div>"


def build_k_selection_page() -> None:
    body = f"""
<h1>Act. 2.5: Seleccion multicriterio de K para M0</h1>

{activity_story(
    question=(
        "¿Cuantas zonas permiten representar la estructura climatica M0 sin "
        "producir una particion innecesariamente compleja?"
    ),
    purpose=(
        "K no se fija de antemano ni se decide con una sola metrica."
    ),
    inputs="",
    process=(
        "Se revisan las soluciones HAC-Ward y SKATER para distintos K considerando "
        "calidad interna, tamanos de cluster, fragmentacion y lectura cartografica."
    ),
    outputs="",
    next_step="",
)}

<div class="metrics">
<div class="metric"><strong>2 a 10</strong><small>K explorado en la iteracion</small></div>
<div class="metric"><strong>3</strong><small>K usado actualmente</small></div>
</div>

<p class="simple-explainer">
Esta pagina muestra solo la lectura M0 usada por la metodologia principal.
El diagnostico historico que tambien incorporaba M1 se conserva intacto en
<strong>Metodologia M1 → Act. 2.5 extendida</strong>.
</p>

<h2>Revision cartografica M0</h2>
<h3>K=2</h3>
{candidate_k_grid(2)}
<h3>K=3</h3>
{candidate_k_grid(3)}
<h3>K=4</h3>
{candidate_k_grid(4)}
<h3>K=5</h3>
{candidate_k_grid(5)}

{evidence_block(
    "Metricas originales de HAC-Ward M0",
    "Tablas y QA producidos durante la exploracion HAC.",
    render_run_files(HAC_RUN, "k_m0_hac"),
)}

{evidence_block(
    "Metricas originales de SKATER M0",
    "Tablas y QA producidos durante la exploracion SKATER.",
    render_run_files(SKATER_RUN, "k_m0_skater"),
)}
"""

    write_page(
        PAGE_K_SELECTION,
        "Act. 2.5: Seleccion de K en M0",
        body,
        "Seleccion del numero de zonas para el escenario climatico principal",
    )


def build_k_selection_m1_page() -> None:
    final_selection = K_SELECTION_RUN / "final_k_selection.json"

    body = f"""
<h1>
Act. 2.5: Seleccion multicriterio del numero de macrozonas
</h1>

{
        activity_story(
            question=(
                "¿Cuantas macrozonas son suficientes para capturar estructura "
                "climatica sin producir una particion innecesariamente "
                "compleja o inestable?"
            ),
            purpose=(
                "Evitar elegir K solamente porque una metrica individual "
                "alcanza su mejor valor. La zonificacion debe ser defendible "
                "estadistica, espacial y cartograficamente."
            ),
            inputs=(
                "Metricas y etiquetas HAC/SKATER para M0 y M1, K=2..10, "
                "grafo Rook comun y mapas de las soluciones."
            ),
            process=(
                "Se integran Silhouette, Davies-Bouldin, comportamiento WSS, "
                "tamanos, singletons, fragmentacion, estabilidad M0-M1 "
                "mediante ARI/NMI y revision cartografica."
            ),
            outputs=("Diagnostico multicriterio y seleccion de un K comun: K=3."),
            next_step=(
                "Act. 2.6 fija K=3 y compara formalmente HAC-Ward "
                "contra SKATER en M0 y M1."
            ),
        )
    }

<div class="metrics">
<div class="metric">
<strong>2 a 10</strong>
<small>K explorado</small>
</div>
<div class="metric">
<strong>2, 3, 4</strong>
<small>shortlist automatica</small>
</div>
<div class="metric">
<strong>2, 3, 4, 5</strong>
<small>revision cartografica</small>
</div>
<div class="metric">
<strong>3</strong>
<small>K seleccionado</small>
</div>
</div>

<div class="result-banner">
<strong>Por que K=3:</strong>
K=2 tiene la separacion interna mas fuerte pero resulta demasiado
general para el objetivo regional. K=4 y K=5 introducen subdivisiones
mas sensibles al metodo y al escenario. K=3 conserva buena calidad
interna, alta estabilidad en la rama HAC, ausencia de fragmentacion
HAC en M0/M1 y una estructura cartografica parsimoniosa.
</div>

<h2>2.5.1 Diagnostico numerico</h2>

{
        evidence_block(
            "Tablas completas del diagnostico K=2..10",
            (
                "Metricas internas, estabilidad M0-M1, codos WSS, "
                "fragmentacion y tabla multicriterio."
            ),
            render_run_files(
                K_SELECTION_RUN,
                "k_selection_story",
            ),
            open_by_default=True,
        )
    }

{render_json(final_selection)}

<h2>2.5.2 Revision cartografica de candidatos</h2>

<p class="stage-intro">
Los colores y numeros de cluster son etiquetas arbitrarias.
Aqui se evalua la geometria de las particiones: si aparecen regiones
grandes, coherentes y reproducibles entre M0/M1 y HAC/SKATER.
</p>

<h3>K=2</h3>
{candidate_k_grid_extended(2)}

<h3>K=3</h3>
{candidate_k_grid_extended(3)}

<h3>K=4</h3>
{candidate_k_grid_extended(4)}

<h3>K=5</h3>
{candidate_k_grid_extended(5)}

<h2>2.5.3 Figuras del diagnostico</h2>

{gallery(K_SELECTION_RUN / "figures")}

{
        evidence_block(
            "Log real de Act. 2.5",
            (
                "Salida de terminal del diagnostico multicriterio "
                "que produjo las tablas mostradas arriba."
            ),
            render_logs(LOGS_K_SELECTION),
        )
    }
"""

    write_page(
        PAGE_K_SELECTION_M1,
        "Act. 2.5 extendida: Seleccion de K M0/M1",
        body,
        ("Integrar calidad interna, estabilidad y espacialidad para seleccionar K=3"),
    )


def build_method_comparison_page() -> None:
    summary_path = METHOD_COMPARISON_RUN / "method_comparison_summary.csv"

    body = f"""
<h1>Act. 2.6: Comparacion final HAC-Ward vs SKATER en M0</h1>

{activity_story(
    question=(
        "Con K fijado en tres zonas, ¿cuanto cambia M0 al pasar de HAC-Ward "
        "a SKATER y exigir contigüidad espacial?"
    ),
    purpose=(
        "Esta comparacion cuantifica el efecto del metodo sobre la misma representacion "
        "climatica M0 y el mismo numero de zonas."
    ),
    inputs="",
    process=(
        "Se comparan las etiquetas HAC-Ward y SKATER de M0 mediante ARI, NMI, "
        "coincidencia celda a celda y mapas de desacuerdo."
    ),
    outputs="",
    next_step="",
)}

<h2>2.6.1 Resumen cuantitativo M0</h2>
{scenario_csv_preview(summary_path, "method_comparison_m0", "M0")}

<h2>2.6.2 Figuras M0</h2>
{gallery_matching(METHOD_COMPARISON_RUN / "figures", include=("m0",), exclude=("m1",))}

<h2>2.6.3 Etiquetas M0 por celda</h2>
{evidence_block(
    "Abrir tabla de etiquetas M0",
    "Se ocultan las columnas M1 en esta vista; el archivo original permanece intacto.",
    scenario_dataset_preview(METHOD_COMPARISON_LABELS, "method_labels_m0", "M0"),
)}

<div class="note">
<strong>Comparacion M1 conservada:</strong>
la pagina historica que compara M0 y M1 completos sigue disponible en el desplegable
<strong>Metodologia M1</strong>. Esta vista principal no elimina ni reescribe esos resultados.
</div>
"""

    write_page(
        PAGE_METHOD_COMPARISON,
        "Act. 2.6: HAC-Ward vs SKATER en M0",
        body,
        "Comparacion final del escenario climatico principal",
    )


def build_m1_method_comparison_page() -> None:
    summary_path = METHOD_COMPARISON_RUN / "method_comparison_summary.csv"

    body = f"""
<h1>
Act. 2.6: Comparacion formal HAC-Ward vs SKATER
</h1>

{
        activity_story(
            question=(
                "Con K fijado en tres macrozonas, ¿cuanto coinciden "
                "realmente HAC-Ward y SKATER y donde se producen "
                "sus desacuerdos?"
            ),
            purpose=(
                "Cuantificar el efecto de imponer contigüidad espacial "
                "sobre una misma representacion y un mismo numero de clusters."
            ),
            inputs=("Soluciones HAC y SKATER de M0 y M1 con K=3."),
            process=(
                "Se calculan ARI y NMI, que son invariantes al nombre "
                "arbitrario de los clusters. Para la coincidencia celda a "
                "celda se alinean etiquetas SKATER con HAC mediante Hungarian."
            ),
            outputs=(
                "ARI, NMI, porcentaje de coincidencia, celdas de desacuerdo "
                "y mapas comparativos para M0 y M1."
            ),
            next_step=(
                "OE3 puede evaluar robustez con mayor profundidad: "
                "coherencia, sensibilidad M0-M1, PCA/no-PCA y estabilidad temporal."
            ),
        )
    }

<div class="result-banner">
<strong>Lectura cientifica:</strong>
los metodos recuperan una estructura parcialmente comun, no identica.
Eso es coherente con sus objetivos: HAC prioriza similitud multivariada;
SKATER sacrifica parte de esa libertad para garantizar regiones contiguas.
</div>

<h2>2.6.1 Resumen cuantitativo</h2>

{
        csv_preview(
            summary_path,
            "method_comparison_summary_story",
        )
    }

<h2>2.6.2 Mapas de acuerdo y desacuerdo</h2>

{gallery(METHOD_COMPARISON_RUN / "figures")}

<h2>2.6.3 Etiquetas por celda</h2>

{
        evidence_block(
            "Abrir tabla de etiquetas comparadas",
            (
                "Permite rastrear exactamente que asignacion recibio "
                "cada pixel_id en HAC y SKATER."
            ),
            dataset_preview(
                METHOD_COMPARISON_LABELS,
                "method_comparison_labels_story",
            ),
        )
    }

{
        evidence_block(
            "Metadata, reporte y log de Act. 2.6",
            ("Trazabilidad del run final de OE2."),
            (
                render_run_files(
                    METHOD_COMPARISON_RUN,
                    "method_comparison_story",
                )
                + "<h3>Log de ejecucion</h3>"
                + render_logs(LOGS_METHOD_COMPARISON)
            ),
        )
    }
"""

    write_page(
        PAGE_METHOD_COMPARISON_M1,
        "Act. 2.6 extendida: HAC-Ward vs SKATER M0/M1",
        body,
        ("Comparacion formal con K=3 sobre los escenarios M0 y M1"),
    )


def build_oe2_summary_page() -> None:
    m0_features = selected_feature_count(M0_SELECTED)
    m0_pcs, m0_variance = pca_selected_summary(PCA_RUN)
    method_summary_path = METHOD_COMPARISON_RUN / "method_comparison_summary.csv"

    def shown(value: object, digits: int | None = None) -> str:
        if value is None:
            return "N/D"
        if digits is not None:
            return f"{float(value):.{digits}f}"
        return str(value)

    body = f"""
<div class="hero">
<h1>OE2: Resumen del escenario climatico M0</h1>
<p>
OE2 toma los descriptores climatologicos construidos en OE1 y busca una estructura
de zonas climaticamente homogeneas. La lectura principal se concentra en M0:
seleccion de variables, z-score, PCA, HAC-Ward, SKATER, K y comparacion final.
</p>
</div>

<h2>Resumen del pipeline</h2>
<div class="story-grid">
<div class="story-card"><strong>1. Redundancia</strong><p>15 descriptores se revisan para evitar repetir el mismo gradiente.</p></div>
<div class="story-card"><strong>2. Seleccion y z-score</strong><p>M0 conserva {shown(m0_features)} variables y las expresa en una escala comparable.</p></div>
<div class="story-card"><strong>3. PCA</strong><p>{shown(m0_pcs)} componentes retienen {shown(m0_variance, 2)} % de la varianza.</p></div>
<div class="story-card"><strong>4. HAC-Ward</strong><p>Referencia basada en similitud climatica sin contigüidad obligatoria.</p></div>
<div class="story-card"><strong>5. SKATER</strong><p>Regionalizacion que incorpora vecindad Rook y continuidad territorial.</p></div>
<div class="story-card"><strong>6. K y comparacion</strong><p>La iteracion actual utiliza K=3 y compara formalmente ambas particiones en M0.</p></div>
</div>

<h2>Datos que llegan al clustering</h2>
<div class="metrics">
<div class="metric"><strong>300</strong><small>celdas climaticas</small></div>
<div class="metric"><strong>{shown(m0_features)}</strong><small>variables seleccionadas M0</small></div>
<div class="metric"><strong>{shown(m0_pcs)}</strong><small>PCs retenidos</small></div>
<div class="metric"><strong>K = 3</strong><small>iteracion actual</small></div>
</div>

<h2>Comparacion final M0</h2>
{scenario_csv_preview(method_summary_path, "oe2_m0_summary", "M0")}

<div class="cards">
<a class="card" href="{preview_href(PAGE_K_SELECTION)}"><strong>Seleccion de K M0</strong><span>Revision de soluciones candidatas</span></a>
<a class="card" href="{preview_href(PAGE_METHOD_COMPARISON)}"><strong>Comparacion HAC vs SKATER M0</strong><span>ARI, NMI y diferencias espaciales</span></a>
<a class="card" href="{preview_href(PAGE_INDEX)}"><strong>Volver al mapa metodologico</strong><span>Recorrer el pipeline desde OE1</span></a>
</div>

<div class="note">
La variante M1 no se pierde: permanece completa en su propio desplegable lateral,
separada del alcance principal mostrado en esta pagina.
</div>
"""

    write_page(
        PAGE_OE2_SUMMARY,
        "OE2: Resumen M0",
        body,
        "De los descriptores climatologicos a la comparacion HAC-Ward vs SKATER",
    )


LEGACY_REDIRECTS = {
    "00_indice.html": PAGE_INDEX,
    "02_(act.1.2-1.3)_era5_raw.html": PAGE_PILOT,
    "03_(act.1.4)_era5_procesado.html": PAGE_PROCESSED,
    "04_(act.1.5)_m0_features.html": PAGE_FEATURES,
    "05_(act.1.6-1.7)_escenarios_m0_m1.html": PAGE_M1,
    "10_(act.2.2)_m0_pca.html": PAGE_PCA,
    "11_(act.2.2)_m1_pca.html": PAGE_M1_PCA,
    "12_(act.2.3)_m0_hac.html": PAGE_HAC,
    "13_(act.2.3)_m1_hac.html": PAGE_M1_HAC,
    "14_(act.2.4)_m0_skater.html": PAGE_SKATER,
    "15_(act.2.4)_m1_skater.html": PAGE_M1_SKATER,
    "16_(act.2.3-2.4)_comparacion_m0.html": PAGE_MAP,
    "17_(act.2.5)_seleccion_k.html": PAGE_K_SELECTION,
    "18_(act.2.6)_comparacion_final.html": PAGE_METHOD_COMPARISON,
    "19_oe2_resumen.html": PAGE_OE2_SUMMARY,
}


def write_legacy_redirects() -> None:
    """Mantiene enlaces viejos funcionales sin duplicar contenido."""
    for old_name, new_name in LEGACY_REDIRECTS.items():
        target = preview_href(new_name)
        html_text = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
<meta http-equiv="Pragma" content="no-cache">
<meta http-equiv="Expires" content="0">
<meta http-equiv="refresh" content="0; url={target}">
<title>Redireccionando...</title>
</head>
<body>
<p>Redireccionando al visor actualizado...</p>
<script>location.replace({json.dumps(target)});</script>
</body>
</html>
"""
        (OUT / old_name).write_text(html_text, encoding="utf-8")


def audit_internal_html_links() -> None:
    """Falla si un HTML generado enlaza a otro HTML local inexistente."""
    problems: list[str] = []
    for page_path in sorted(OUT.glob("*.html")):
        text = page_path.read_text(encoding="utf-8", errors="replace")
        for href in re.findall(r'href="([^"]+\.html(?:\?[^"#]*)?(?:#[^"]*)?)"', text):
            clean = href.split("#", 1)[0].split("?", 1)[0]
            if clean.startswith(("http://", "https://")):
                continue
            target = (page_path.parent / clean).resolve()
            if not target.exists():
                problems.append(f"{page_path.name} -> {href}")
    if problems:
        sample = "\n".join(problems[:30])
        raise RuntimeError(
            "Se detectaron enlaces HTML internos rotos:\n" + sample
        )
    print("AUDITORIA LINKS: PASS")


def cleanup_old_previews() -> None:
    """
    Elimina paginas numeradas antiguas antes de regenerar el
    explorador. Los mapas auxiliares se conservan.
    """

    legacy_names = {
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
    }

    for path in OUT.glob("*.html"):
        name = path.name

        numbered_page = len(name) >= 3 and name[:2].isdigit() and name[2] == "_"

        if numbered_page or name in legacy_names:
            path.unlink()

            print(
                "Eliminado preview anterior:",
                path.relative_to(ROOT),
            )


# ============================================================
# MAIN
# ============================================================


def build_all() -> None:
    cleanup_old_previews()

    # OE1 - metodologia principal M0
    build_grid_page()
    build_pilot_page()
    build_baseline_page()
    build_processed_page()
    build_features_page()

    # OE2 - metodologia principal M0
    build_redundancy_page()
    build_selected_page()
    build_zscore_page()
    build_pca_page()
    build_hac_page()
    build_skater_page()
    build_map_page()
    build_k_selection_page()
    build_method_comparison_page()
    build_oe2_summary_page()

    # Metodologia M1 conservada como extension
    build_m1_scenario_page()
    build_m1_preprocessing_page()
    build_m1_pca_page()
    build_m1_hac_page()
    build_m1_skater_page()
    build_k_selection_m1_page()
    build_m1_method_comparison_page()

    # El indice se genera al final
    build_index_page()

    # Compatibilidad con nombres antiguos y control de links.
    write_legacy_redirects()
    audit_internal_html_links()




# ============================================================
# EJECUCION
# ============================================================

if __name__ == "__main__":
    print()
    print("==========================================")
    print("GENERANDO VISUALIZADORES ACTUALIZADOS")
    print("==========================================")
    print(f"ROOT: {ROOT}")
    print(f"SALIDA: {OUT}")
    print()

    build_all()

    print()
    print("==========================================")
    print("VISUALIZADORES GENERADOS")
    print("==========================================")
    print()
    print(f"Indice: {OUT / PAGE_INDEX}")
    print()
