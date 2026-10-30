import html
import json
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd
import folium

ROOT = Path(__file__).resolve().parents[1]

GRID_PATH = ROOT / "data" / "processed" / "grid_era5.parquet"
METADATA_PATH = ROOT / "data" / "processed" / "grid_metadata.json"
GRID_GPKG_PATH = ROOT / "data" / "processed" / "grid_era5.gpkg"
MAULE_PATH = ROOT / "data" / "processed" / "maule_subdere2023.gpkg"

FIGURE_PATH = ROOT / "outputs" / "figures" / "grid_era5.png"
MAP_PATH = ROOT / "outputs" / "maps" / "grid_era5_interactivo.html"

ACT12_RUN_DIR = (
    ROOT / "outputs" / "runs" / "oe1" / "act_1_2" / "era5_2024_b96623f"
)
ACT12_QA_PATH = ACT12_RUN_DIR / "annual_qa.csv"
ACT12_MISSING_PATH = ACT12_RUN_DIR / "missing_by_pixel.csv"
ACT12_METADATA_PATH = ACT12_RUN_DIR / "metadata.json"
ACT12_MAP_PATH = ROOT / "outputs" / "maps" / "era5_disponibilidad_2024.html"

OUTPUT_DIR = ROOT / "outputs" / "explorer"
OUTPUT_PATH = OUTPUT_DIR / "index.html"

ACT13_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe1" / "act_1_3"
ACT14_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe1" / "act_1_4"
ACT15_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe1" / "act_1_5"

ACT21_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_1"

ACT22_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_2"

ACT23_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_3"
ACT24_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_4"
ACT25_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_5"

ACT31_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe3" / "act_3_1"
ACT32_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe3" / "act_3_2"
ACT33_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe3" / "act_3_3"
ACT34_RUNS_ROOT = ROOT / "outputs" / "runs" / "oe3" / "act_3_4"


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


def latest_run_dir(root):
    candidates = [
        path.parent
        for path in root.glob("*/metadata.json")
    ]

    if not candidates:
        raise FileNotFoundError(
            f"No existen runs con metadata.json en {root}"
        )

    return max(
        candidates,
        key=lambda path: (path / "metadata.json").stat().st_mtime,
    )


def main():
    act13_run_dir = latest_run_dir(ACT13_RUNS_ROOT)
    act14_run_dir = latest_run_dir(ACT14_RUNS_ROOT)
    act15_run_dir = latest_run_dir(ACT15_RUNS_ROOT)

    act21_redundancy_candidates = [
        p.parent
        for p in ACT21_RUNS_ROOT.glob("m0_redundancy_*/metadata.json")
    ]

    act21_standardized_candidates = [
        p.parent
        for p in ACT21_RUNS_ROOT.glob("m0_standardized_*/metadata.json")
    ]

    if not act21_redundancy_candidates:
        raise FileNotFoundError(
            "No existe run de redundancia de Act. 2.1"
        )

    if not act21_standardized_candidates:
        raise FileNotFoundError(
            "No existe run estandarizado de Act. 2.1"
        )

    act21_redundancy_dir = max(
        act21_redundancy_candidates,
        key=lambda p: (p / "metadata.json").stat().st_mtime,
    )

    act21_standardized_dir = max(
        act21_standardized_candidates,
        key=lambda p: (p / "metadata.json").stat().st_mtime,
    )

    act21_redundancy_metadata_path = (
        act21_redundancy_dir / "metadata.json"
    )

    act21_high_corr_path = (
        act21_redundancy_dir
        / "high_correlation_pairs_ge_090.csv"
    )

    act21_standardized_metadata_path = (
        act21_standardized_dir / "metadata.json"
    )

    act21_scaler_path = (
        act21_standardized_dir / "scaler_parameters.csv"
    )


    act22_candidates = [
        p.parent
        for p in ACT22_RUNS_ROOT.glob(
            "m0_pca_*/metadata.json"
        )
    ]

    if not act22_candidates:
        raise FileNotFoundError(
            "No existe run PCA de Act. 2.2"
        )

    act22_run_dir = max(
        act22_candidates,
        key=lambda p: (
            p / "metadata.json"
        ).stat().st_mtime,
    )

    act22_metadata_path = (
        act22_run_dir / "metadata.json"
    )

    act22_explained_path = (
        act22_run_dir
        / "explained_variance.csv"
    )

    act22_loadings_path = (
        act22_run_dir
        / "loadings.csv"
    )

    act22_scree_path = (
        act22_run_dir
        / "figures"
        / "scree_plot.png"
    )

    act22_heatmap_path = (
        act22_run_dir
        / "figures"
        / "loadings_heatmap.png"
    )


    act23_run_dir = latest_run_dir(ACT23_RUNS_ROOT)
    act24_run_dir = latest_run_dir(ACT24_RUNS_ROOT)
    act25_run_dir = latest_run_dir(ACT25_RUNS_ROOT)

    act23_metadata_path = act23_run_dir / "metadata.json"
    act23_metrics_path = act23_run_dir / "hac_metrics.csv"

    act24_metadata_path = act24_run_dir / "metadata.json"
    act24_metrics_path = act24_run_dir / "skater_metrics.csv"

    act25_metadata_path = act25_run_dir / "metadata.json"
    act25_summary_path = act25_run_dir / "k_selection_summary.csv"
    act25_decision_path = act25_run_dir / "k_selection_decision.json"


    act31_run_dir = latest_run_dir(ACT31_RUNS_ROOT)
    act32_run_dir = latest_run_dir(ACT32_RUNS_ROOT)
    act33_run_dir = latest_run_dir(ACT33_RUNS_ROOT)
    act34_run_dir = latest_run_dir(ACT34_RUNS_ROOT)

    act31_metadata_path = act31_run_dir / "metadata.json"
    act31_summary_path = act31_run_dir / "method_comparison_summary.csv"
    act31_map_path = act31_run_dir / "figures" / "hac_vs_skater.png"

    act32_metadata_path = act32_run_dir / "metadata.json"
    act32_summary_path = act32_run_dir / "spatial_coherence_summary.csv"
    act32_cluster_path = act32_run_dir / "cluster_components.csv"
    act32_map_path = (
        act32_run_dir
        / "figures"
        / "spatial_fragmentation.png"
    )

    act33_metadata_path = act33_run_dir / "metadata.json"
    act33_evidence_path = (
        act33_run_dir
        / "method_selection_evidence.csv"
    )
    act33_decision_path = (
        act33_run_dir
        / "method_selection_decision.json"
    )
    act33_profile_path = (
        act33_run_dir
        / "zone_profile_zscores.csv"
    )
    act33_map_path = (
        act33_run_dir
        / "figures"
        / "selected_zonation.png"
    )
    act33_heatmap_path = (
        act33_run_dir
        / "figures"
        / "selected_zone_profiles.png"
    )

    act34_metadata_path = act34_run_dir / "metadata.json"
    act34_zone_summary_path = (
        act34_run_dir
        / "final_zone_summary.csv"
    )
    act34_map_path = (
        act34_run_dir
        / "figures"
        / "final_zonation.png"
    )

    act15_qa_path = act15_run_dir / "feature_qa.csv"
    act15_metadata_path = act15_run_dir / "metadata.json"

    act14_qa_path = act14_run_dir / "variable_qa.csv"
    act14_metadata_path = act14_run_dir / "metadata.json"

    act13_qa_path = act13_run_dir / "baseline_qa.csv"
    act13_years_path = act13_run_dir / "yearly_summary.csv"
    act13_metadata_path = act13_run_dir / "metadata.json"

    require_files(
        [
            GRID_PATH,
            METADATA_PATH,
            GRID_GPKG_PATH,
            MAULE_PATH,
            FIGURE_PATH,
            MAP_PATH,
            ACT12_QA_PATH,
            ACT12_MISSING_PATH,
            ACT12_METADATA_PATH,
            act13_qa_path,
            act13_years_path,
            act13_metadata_path,
            act14_qa_path,
            act14_metadata_path,
            act15_qa_path,
            act15_metadata_path,
            act21_redundancy_metadata_path,
            act21_high_corr_path,
            act21_standardized_metadata_path,
            act21_scaler_path,
            act22_metadata_path,
            act22_explained_path,
            act22_loadings_path,
            act22_scree_path,
            act22_heatmap_path,
            act23_metadata_path,
            act23_metrics_path,
            act24_metadata_path,
            act24_metrics_path,
            act25_metadata_path,
            act25_summary_path,
            act25_decision_path,
            act31_metadata_path,
            act31_summary_path,
            act31_map_path,
            act32_metadata_path,
            act32_summary_path,
            act32_cluster_path,
            act32_map_path,
            act33_metadata_path,
            act33_evidence_path,
            act33_decision_path,
            act33_profile_path,
            act33_map_path,
            act33_heatmap_path,
            act34_metadata_path,
            act34_zone_summary_path,
            act34_map_path,
        ]
    )

    grid = gpd.read_parquet(GRID_PATH)

    with open(METADATA_PATH, encoding="utf-8") as file:
        metadata = json.load(file)

    annual_qa = pd.read_csv(ACT12_QA_PATH)
    missing_by_pixel = pd.read_csv(ACT12_MISSING_PATH)

    with open(ACT12_METADATA_PATH, encoding="utf-8") as file:
        act12_metadata = json.load(file)

    act13_qa = pd.read_csv(act13_qa_path)
    act13_years = pd.read_csv(act13_years_path)

    with open(act13_metadata_path, encoding="utf-8") as file:
        act13_metadata = json.load(file)

    act14_qa = pd.read_csv(act14_qa_path)

    with open(act14_metadata_path, encoding="utf-8") as file:
        act14_metadata = json.load(file)

    act15_qa = pd.read_csv(act15_qa_path)

    with open(act15_metadata_path, encoding="utf-8") as file:
        act15_metadata = json.load(file)

    with open(
        act21_redundancy_metadata_path,
        encoding="utf-8",
    ) as file:
        act21_redundancy_metadata = json.load(file)

    with open(
        act21_standardized_metadata_path,
        encoding="utf-8",
    ) as file:
        act21_standardized_metadata = json.load(file)

    act21_high_corr = pd.read_csv(
        act21_high_corr_path
    )

    act21_scaler = pd.read_csv(
        act21_scaler_path
    )


    with open(
        act22_metadata_path,
        encoding="utf-8",
    ) as file:
        act22_metadata = json.load(file)

    act22_explained = pd.read_csv(
        act22_explained_path
    )

    act22_loadings = pd.read_csv(
        act22_loadings_path,
        index_col=0,
    )


    with open(
        act23_metadata_path,
        encoding="utf-8",
    ) as file:
        act23_metadata = json.load(file)

    act23_metrics = pd.read_csv(
        act23_metrics_path
    )

    with open(
        act24_metadata_path,
        encoding="utf-8",
    ) as file:
        act24_metadata = json.load(file)

    act24_metrics = pd.read_csv(
        act24_metrics_path
    )

    with open(
        act25_metadata_path,
        encoding="utf-8",
    ) as file:
        act25_metadata = json.load(file)

    with open(
        act25_decision_path,
        encoding="utf-8",
    ) as file:
        act25_decision = json.load(file)

    act25_summary = pd.read_csv(
        act25_summary_path
    )


    with open(
        act31_metadata_path,
        encoding="utf-8",
    ) as file:
        act31_metadata = json.load(file)

    act31_summary = pd.read_csv(
        act31_summary_path
    )

    with open(
        act32_metadata_path,
        encoding="utf-8",
    ) as file:
        act32_metadata = json.load(file)

    act32_summary = pd.read_csv(
        act32_summary_path
    )

    act32_clusters = pd.read_csv(
        act32_cluster_path
    )

    with open(
        act33_metadata_path,
        encoding="utf-8",
    ) as file:
        act33_metadata = json.load(file)

    with open(
        act33_decision_path,
        encoding="utf-8",
    ) as file:
        act33_decision = json.load(file)

    act33_evidence = pd.read_csv(
        act33_evidence_path
    )

    act33_profiles = pd.read_csv(
        act33_profile_path
    )

    with open(
        act34_metadata_path,
        encoding="utf-8",
    ) as file:
        act34_metadata = json.load(file)

    act34_zone_summary = pd.read_csv(
        act34_zone_summary_path
    )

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


    act12_domain = act12_metadata["domain"]
    act12_validation = act12_metadata["validation"]
    act12_missing = act12_metadata["missing"]

    n_consulted = int(act12_domain["era5_cells"])
    n_missing_cells = int(missing_by_pixel["pixel_id"].nunique())
    n_usable = n_consulted - n_missing_cells

    act12_days = int(act12_validation["unique_dates"])
    act12_expected_rows = int(act12_validation["expected_rows"])
    act12_actual_rows = int(act12_validation["actual_rows"])
    act12_duplicates = int(act12_validation["duplicates"])
    act12_missing_values = int(act12_missing["missing_values_total"])
    act12_missing_rows = int(act12_missing["rows_with_any_missing"])
    act12_status = html.escape(str(act12_metadata.get("status", "-")))

    qa_display = annual_qa[
        [
            "band",
            "native_unit",
            "n_values",
            "n_missing",
            "missing_pct",
            "qa_unit",
            "qa_min",
            "qa_max",
        ]
    ].copy()

    qa_display["missing_pct"] = qa_display["missing_pct"].round(4)
    qa_display["qa_min"] = qa_display["qa_min"].round(4)
    qa_display["qa_max"] = qa_display["qa_max"].round(4)

    act12_qa_html = qa_display.to_html(
        index=False,
        border=0,
        classes="data-table",
        justify="center",
        escape=True,
    )

    missing_display = missing_by_pixel.merge(
        grid[
            [
                "pixel_id",
                "longitude",
                "latitude",
                "coverage_pct",
                "is_boundary",
            ]
        ],
        on="pixel_id",
        how="left",
    )

    missing_display = missing_display[
        [
            "pixel_id",
            "longitude",
            "latitude",
            "coverage_pct",
            "is_boundary",
            "rows_with_any_missing",
            "missing_values_total",
        ]
    ].sort_values("pixel_id")

    missing_display["longitude"] = missing_display["longitude"].round(2)
    missing_display["latitude"] = missing_display["latitude"].round(2)
    missing_display["coverage_pct"] = missing_display["coverage_pct"].round(2)

    act12_missing_html = missing_display.to_html(
        index=False,
        border=0,
        classes="data-table",
        justify="center",
        escape=True,
    )



    # --------------------------------------------------------
    # ACTIVIDAD 1.3: BASELINE ERA5-LAND 1991-2020
    # --------------------------------------------------------

    act13_validation = act13_metadata["validation"]
    act13_missing = act13_metadata["missing"]

    act13_start_year = int(act13_metadata["start_year"])
    act13_end_year = int(act13_metadata["end_year"])

    act13_n_years = (
        act13_end_year - act13_start_year + 1
    )

    act13_days = int(act13_validation["unique_dates"])
    act13_cells = int(act13_validation["unique_pixels"])
    act13_expected_rows = int(act13_validation["expected_rows"])
    act13_actual_rows = int(act13_validation["actual_rows"])
    act13_duplicates = int(act13_validation["duplicates"])
    act13_missing_values = int(
        act13_missing["missing_values_total"]
    )

    act13_status = html.escape(
        str(act13_metadata.get("status", "-"))
    )

    act13_run_id = html.escape(
        str(act13_metadata.get("run_id", "-"))
    )

    act13_git_commit = html.escape(
        str(
            act13_metadata
            .get("git", {})
            .get("commit", "-")
        )
    )

    qa13_display = act13_qa[
        [
            "band",
            "native_unit",
            "n_values",
            "n_missing",
            "missing_pct",
            "qa_unit",
            "qa_min",
            "qa_max",
        ]
    ].copy()

    qa13_display["missing_pct"] = (
        qa13_display["missing_pct"].round(4)
    )
    qa13_display["qa_min"] = (
        qa13_display["qa_min"].round(4)
    )
    qa13_display["qa_max"] = (
        qa13_display["qa_max"].round(4)
    )

    act13_qa_html = qa13_display.to_html(
        index=False,
        border=0,
        classes="data-table",
        justify="center",
        escape=True,
    )

    act13_years_html = act13_years.to_html(
        index=False,
        border=0,
        classes="data-table",
        justify="center",
        escape=True,
    )


    # --------------------------------------------------------
    # ACTIVIDAD 1.4
    # --------------------------------------------------------

    act14_physical = act14_metadata["physical_qa"]
    act14_corrections = act14_metadata["corrections"]

    act14_rows = int(act14_physical["rows"])
    act14_cells = int(act14_physical["unique_pixels"])
    act14_days = int(act14_physical["unique_dates"])
    act14_duplicates = int(act14_physical["duplicates"])
    act14_missing = int(act14_physical["missing_values"])

    act14_status = html.escape(
        str(act14_metadata.get("status", "-"))
    )

    act14_source_run = html.escape(
        str(act14_metadata.get("source_run", "-"))
    )

    precip_neg = int(
        act14_corrections["precipitation"]["negative_values_raw"]
    )

    precip_neg_min = float(
        act14_corrections["precipitation"]["minimum_negative_mm"]
    )

    qa14_display = act14_qa.copy()

    for col in ["min", "p01", "median", "mean", "p99", "max"]:
        if col in qa14_display.columns:
            qa14_display[col] = qa14_display[col].round(4)

    act14_qa_html = qa14_display.to_html(
        index=False,
        border=0,
        classes="data-table",
        justify="center",
        escape=True,
    )


    # --------------------------------------------------------
    # ACTIVIDAD 1.5
    # --------------------------------------------------------

    act15_summary = act15_metadata["feature_qa"]

    act15_rows = int(act15_summary["rows"])
    act15_pixels = int(act15_summary["unique_pixels"])
    act15_feature_count = int(act15_summary["feature_count"])
    act15_missing = int(act15_summary["missing_values"])
    act15_infinite = int(act15_summary["infinite_values"])
    act15_duplicates = int(act15_summary["duplicated_pixels"])

    act15_status = html.escape(
        str(act15_metadata.get("status", "-"))
    )

    act15_source_run = html.escape(
        str(act15_metadata.get("source_run", "-"))
    )

    qa15_display = act15_qa.copy()

    for col in ["min", "p01", "median", "mean", "p99", "max"]:
        if col in qa15_display.columns:
            qa15_display[col] = qa15_display[col].round(4)

    act15_qa_html = qa15_display.to_html(
        index=False,
        border=0,
        classes="data-table",
        justify="center",
        escape=True,
    )


    # --------------------------------------------------------
    # ACTIVIDAD 2.1
    # --------------------------------------------------------

    act21_input = act21_standardized_metadata["input_qa"]
    act21_std = act21_standardized_metadata["standardization_qa"]

    act21_rows = int(act21_input["rows"])
    act21_original = int(
        act21_input["feature_count_original"]
    )
    act21_selected = int(
        act21_input["selected_features"]
    )
    act21_excluded = int(
        act21_input["excluded_features"]
    )

    act21_high_count = int(
        act21_redundancy_metadata[
            "high_correlation_pair_count"
        ]
    )

    act21_status = html.escape(
        str(
            act21_standardized_metadata.get(
                "status",
                "-"
            )
        )
    )

    act21_high_display = act21_high_corr.copy()

    if "r" in act21_high_display.columns:
        act21_high_display["r"] = (
            act21_high_display["r"].round(4)
        )

    if "abs_r" in act21_high_display.columns:
        act21_high_display["abs_r"] = (
            act21_high_display["abs_r"].round(4)
        )

    act21_high_html = act21_high_display.to_html(
        index=False,
        border=0,
        classes="data-table",
        justify="center",
        escape=True,
    )

    act21_scaler_display = act21_scaler.copy()

    for col in ["mean", "scale", "variance"]:
        if col in act21_scaler_display.columns:
            act21_scaler_display[col] = (
                act21_scaler_display[col].round(6)
            )

    act21_scaler_html = (
        act21_scaler_display.to_html(
            index=False,
            border=0,
            classes="data-table",
            justify="center",
            escape=True,
        )
    )


    # --------------------------------------------------------
    # ACTIVIDAD 2.2
    # --------------------------------------------------------

    act22_pca = act22_metadata["pca"]
    act22_qa = act22_metadata["pca_qa"]

    act22_rows = int(
        act22_qa["rows"]
    )

    act22_input_features = int(
        act22_metadata[
            "input_feature_count"
        ]
    )

    act22_components = int(
        act22_pca[
            "n_components_selected"
        ]
    )

    act22_variance_pct = (
        float(
            act22_pca[
                "cumulative_variance_selected"
            ]
        )
        * 100.0
    )

    act22_status = html.escape(
        str(
            act22_metadata.get(
                "status",
                "-"
            )
        )
    )

    explained_display = (
        act22_explained.copy()
    )

    for col in [
        "explained_variance_pct",
        "cumulative_variance_pct",
    ]:
        if col in explained_display.columns:
            explained_display[col] = (
                explained_display[col]
                .round(3)
            )

    act22_explained_html = (
        explained_display.to_html(
            index=False,
            border=0,
            classes="data-table",
            justify="center",
            escape=True,
        )
    )

    selected_components = (
        act22_pca[
            "selected_components"
        ]
    )

    loadings_display = (
        act22_loadings[
            selected_components
        ]
        .round(4)
        .reset_index()
    )

    loadings_display = (
        loadings_display.rename(
            columns={
                loadings_display.columns[0]:
                    "feature"
            }
        )
    )

    act22_loadings_html = (
        loadings_display.to_html(
            index=False,
            border=0,
            classes="data-table",
            justify="center",
            escape=True,
        )
    )

    outputs_root = ROOT / "outputs"

    act22_scree_src = (
        "../"
        + act22_scree_path
        .relative_to(outputs_root)
        .as_posix()
    )

    act22_heatmap_src = (
        "../"
        + act22_heatmap_path
        .relative_to(outputs_root)
        .as_posix()
    )


    # --------------------------------------------------------
    # ACTIVIDADES 2.3 - 2.5
    # --------------------------------------------------------

    hac_display = act23_metrics.copy()
    skater_display = act24_metrics.copy()

    for table in [hac_display, skater_display]:
        for col in [
            "silhouette",
            "davies_bouldin",
            "wss",
        ]:
            if col in table.columns:
                table[col] = table[col].round(4)

    act23_metrics_html = hac_display.to_html(
        index=False,
        border=0,
        classes="data-table",
        justify="center",
        escape=True,
    )

    act24_metrics_html = skater_display.to_html(
        index=False,
        border=0,
        classes="data-table",
        justify="center",
        escape=True,
    )

    selection_display = act25_summary[
        [
            "k",
            "hac_silhouette",
            "hac_davies_bouldin",
            "skater_silhouette",
            "skater_davies_bouldin",
            "distance_hac_elbow",
            "distance_skater_elbow",
            "mean_evidence_rank",
            "worst_min_cluster_size",
            "total_singletons",
        ]
    ].copy()

    for col in [
        "hac_silhouette",
        "hac_davies_bouldin",
        "skater_silhouette",
        "skater_davies_bouldin",
        "mean_evidence_rank",
    ]:
        selection_display[col] = (
            selection_display[col].round(4)
        )

    act25_summary_html = selection_display.to_html(
        index=False,
        border=0,
        classes="data-table",
        justify="center",
        escape=True,
    )

    act25_selected_k = int(
        act25_decision["selected_k"]
    )

    act25_hac_elbow = int(
        act25_decision["wss_elbows"]["hac"]
    )

    act25_skater_elbow = int(
        act25_decision["wss_elbows"]["skater"]
    )

    act23_rows = int(
        act23_metadata["input_qa"]["rows"]
    )

    act23_k_count = len(
        act23_metadata["method"]["k_values"]
    )

    act24_rows = int(
        act24_metadata["input_qa"]["rows"]
    )

    act24_rook = act24_metadata["rook_qa"]


    # --------------------------------------------------------
    # OE3
    # --------------------------------------------------------

    act31_row = act31_summary.iloc[0]

    act31_k = int(
        act31_row["k"]
    )

    act31_ari = float(
        act31_row["ari"]
    )

    act31_nmi = float(
        act31_row["nmi"]
    )

    act31_agreement = float(
        act31_row["agreement_pct"]
    )

    act31_disagreement = int(
        act31_row["disagreement_count"]
    )

    act32_display = act32_summary.copy()

    for col in [
        "boundary_ratio",
        "mean_neighbors",
    ]:
        if col in act32_display.columns:
            act32_display[col] = (
                act32_display[col].round(4)
            )

    act32_summary_html = (
        act32_display.to_html(
            index=False,
            border=0,
            classes="data-table",
            justify="center",
            escape=True,
        )
    )

    act32_cluster_display = (
        act32_clusters.copy()
    )

    act32_cluster_html = (
        act32_cluster_display.to_html(
            index=False,
            border=0,
            classes="data-table",
            justify="center",
            escape=True,
        )
    )

    act33_evidence_display = (
        act33_evidence.copy()
    )

    for col in [
        "silhouette",
        "davies_bouldin",
        "wss",
        "boundary_ratio",
        "mean_quality_rank",
    ]:
        if col in act33_evidence_display.columns:
            act33_evidence_display[col] = (
                act33_evidence_display[col]
                .round(4)
            )

    act33_evidence_html = (
        act33_evidence_display.to_html(
            index=False,
            border=0,
            classes="data-table",
            justify="center",
            escape=True,
        )
    )

    act33_selected_method = str(
        act33_decision[
            "selected_method"
        ]
    )

    act33_selected_k = int(
        act33_decision[
            "selected_k"
        ]
    )

    act33_reason = html.escape(
        str(
            act33_decision[
                "reason"
            ]
        )
    )

    selected_profile = (
        act33_profiles[
            act33_profiles["method"]
            == act33_selected_method
        ]
        .copy()
    )

    selected_profile["abs_z"] = (
        selected_profile[
            "mean_z"
        ].abs()
    )

    top_profiles = (
        selected_profile
        .sort_values(
            [
                "zone",
                "abs_z",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .groupby(
            "zone",
            as_index=False,
        )
        .head(5)
        [
            [
                "zone",
                "feature",
                "mean_z",
            ]
        ]
    )

    top_profiles[
        "mean_z"
    ] = (
        top_profiles[
            "mean_z"
        ].round(3)
    )

    act33_profiles_html = (
        top_profiles.to_html(
            index=False,
            border=0,
            classes="data-table",
            justify="center",
            escape=True,
        )
    )

    act34_domain = (
        act34_metadata[
            "domain"
        ]
    )

    act34_method = str(
        act34_metadata[
            "selected_method"
        ]
    )

    act34_k = int(
        act34_metadata[
            "selected_k"
        ]
    )

    act34_zone_display = (
        act34_zone_summary.copy()
    )

    for col in [
        "strongest_above_z",
        "strongest_below_z",
    ]:
        act34_zone_display[col] = (
            act34_zone_display[
                col
            ].round(3)
        )

    act34_zone_html = (
        act34_zone_display.to_html(
            index=False,
            border=0,
            classes="data-table",
            justify="center",
            escape=True,
        )
    )

    outputs_root = ROOT / "outputs"

    act31_map_src = (
        "../"
        + act31_map_path
        .relative_to(
            outputs_root
        )
        .as_posix()
    )

    act32_map_src = (
        "../"
        + act32_map_path
        .relative_to(
            outputs_root
        )
        .as_posix()
    )

    act33_map_src = (
        "../"
        + act33_map_path
        .relative_to(
            outputs_root
        )
        .as_posix()
    )

    act33_heatmap_src = (
        "../"
        + act33_heatmap_path
        .relative_to(
            outputs_root
        )
        .as_posix()
    )

    act34_map_src = (
        "../"
        + act34_map_path
        .relative_to(
            outputs_root
        )
        .as_posix()
    )

    # --------------------------------------------------------
    # MAPA ACT. 1.2: DISPONIBILIDAD ERA5-LAND
    # --------------------------------------------------------
    missing_ids = set(missing_by_pixel["pixel_id"].astype(str))

    availability = grid.copy()
    availability["era5_status"] = availability["pixel_id"].apply(
        lambda x: (
            "Sin datos ERA5-Land"
            if str(x) in missing_ids
            else "Datos disponibles"
        )
    )

    map_center = [
        float(availability["latitude"].mean()),
        float(availability["longitude"].mean()),
    ]

    availability_map = folium.Map(
        location=map_center,
        zoom_start=7,
        tiles="OpenStreetMap",
    )

    folium.GeoJson(
        availability,
        name="Disponibilidad ERA5-Land",
        style_function=lambda feature: {
            "fillColor": (
                "#d73027"
                if feature["properties"]["era5_status"] == "Sin datos ERA5-Land"
                else "#1a9850"
            ),
            "color": "#222222",
            "weight": 0.8,
            "fillOpacity": 0.65,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "pixel_id",
                "era5_status",
                "coverage_pct",
                "n_rook_neighbors",
            ],
            aliases=[
                "Pixel:",
                "Estado:",
                "Cobertura Maule (%):",
                "Vecinos Rook:",
            ],
            localize=True,
        ),
    ).add_to(availability_map)

    bounds = availability.total_bounds
    availability_map.fit_bounds(
        [
            [float(bounds[1]), float(bounds[0])],
            [float(bounds[3]), float(bounds[2])],
        ]
    )

    ACT12_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    availability_map.save(ACT12_MAP_PATH)

    files = [
        GRID_PATH,
        GRID_GPKG_PATH,
        METADATA_PATH,
        MAULE_PATH,
        FIGURE_PATH,
        MAP_PATH,
        ACT12_QA_PATH,
        ACT12_MISSING_PATH,
        ACT12_METADATA_PATH,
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

    <a class="nav-item" href="#act-1-2">
        Actividad 1.2<br>
        Disponibilidad ERA5-Land
    </a>
    <a class="nav-item" href="#act-1-3">
        Actividad 1.3<br>
        Línea base 1991–2020
    </a>
    <a class="nav-item" href="#act-1-4">
        Actividad 1.4<br>
        Transformaciones físicas
    </a>
    <a class="nav-item" href="#act-1-5">
        Actividad 1.5<br>
        Descriptores climáticos
    </a>
    <a class="nav-item" href="#act-2-1">
        Actividad 2.1<br>
        Redundancia y estandarización
    </a>
    <a class="nav-item" href="#act-2-2">
        Actividad 2.2<br>
        PCA climático
    </a>
    <a class="nav-item" href="#act-2-3">
        Actividad 2.3<br>
        HAC-Ward
    </a>

    <a class="nav-item" href="#act-2-4">
        Actividad 2.4<br>
        SKATER
    </a>

    <a class="nav-item" href="#act-2-5">
        Actividad 2.5<br>
        Selección de K
    </a>
    <a class="nav-item" href="#act-3-1">
        Actividad 3.1<br>
        Concordancia
    </a>

    <a class="nav-item" href="#act-3-2">
        Actividad 3.2<br>
        Coherencia espacial
    </a>

    <a class="nav-item" href="#act-3-3">
        Actividad 3.3<br>
        Selección final
    </a>

    <a class="nav-item" href="#act-3-4">
        Actividad 3.4<br>
        Producto final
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

<section id="act-1-2">
    <h3>Actividad 1.2 — Disponibilidad y validación ERA5-Land</h3>

    <div class="note">
        Las 353 celdas definidas en la Actividad 1.1 fueron consultadas
        sin exclusiones previas. El control de calidad detectó
        automáticamente las celdas sin soporte ERA5-Land.
        No se aplicó ningún umbral de cobertura regional para eliminarlas.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{n_consulted}</div>
            <div class="label">Celdas consultadas</div>
        </div>

        <div class="card">
            <div class="value">{n_usable}</div>
            <div class="label">Celdas con datos completos</div>
        </div>

        <div class="card">
            <div class="value">{n_missing_cells}</div>
            <div class="label">Sin soporte ERA5-Land</div>
        </div>

        <div class="card">
            <div class="value">{act12_days}</div>
            <div class="label">Días validados en 2024</div>
        </div>

        <div class="card">
            <div class="value">{act12_actual_rows:,}</div>
            <div class="label">Registros obtenidos</div>
        </div>

        <div class="card">
            <div class="value">{act12_duplicates}</div>
            <div class="label">Duplicados</div>
        </div>
    </div>
</section>

<section>
    <h3>Mapa de disponibilidad ERA5-Land</h3>

    <p>
        El dominio espacial conserva las 353 celdas de la Actividad 1.1.
        El control de calidad de la Actividad 1.2 identificó
        13 celdas con ausencia persistente de datos.
    </p>

    <div class="note">
        <strong>Verde:</strong> 340 celdas con datos ERA5-Land utilizables.<br>
        <strong>Rojo:</strong> 13 celdas excluidas del análisis climático
        por ausencia persistente de datos.
    </div>

    <iframe
        class="map-frame"
        src="../maps/era5_disponibilidad_2024.html"
        title="Disponibilidad ERA5-Land 2024">
    </iframe>
</section>

<section>
    <h3>Resultado del control de calidad anual</h3>

    <table class="meta-table">
        <tr>
            <td>Filas esperadas</td>
            <td><strong>{act12_expected_rows:,}</strong></td>
        </tr>
        <tr>
            <td>Filas obtenidas</td>
            <td><strong>{act12_actual_rows:,}</strong></td>
        </tr>
        <tr>
            <td>Filas con al menos un faltante</td>
            <td>{act12_missing_rows:,}</td>
        </tr>
        <tr>
            <td>Valores faltantes totales</td>
            <td>{act12_missing_values:,}</td>
        </tr>
        <tr>
            <td>Estado registrado por el QA</td>
            <td><strong>{act12_status}</strong></td>
        </tr>
    </table>

    <div class="note">
        El estado REVIEW_REQUIRED no corresponde a una falla estructural:
        las 129.198 combinaciones celda-día fueron obtenidas y no existen
        duplicados. El aviso se debe a las 13 celdas costeras que presentan
        ausencia persistente de datos ERA5-Land.
    </div>
</section>

<section>
    <h3>QA por variable climática</h3>

    <div class="table-wrapper">
        {act12_qa_html}
    </div>
</section>

<section>
    <h3>13 celdas sin soporte ERA5-Land</h3>

    <p>
        Estas celdas fueron descubiertas por el control de calidad después
        de consultar el dominio completo. Se mantienen en la grilla espacial
        de 353 celdas, pero no forman parte del dominio climático utilizable.
    </p>

    <div class="table-wrapper">
        {act12_missing_html}
    </div>
</section>

<section id="act-1-3">
    <h3>Actividad 1.3 — Línea base climática ERA5-Land 1991–2020</h3>

    <div class="note">
        La línea base climática utiliza únicamente las 340 celdas
        con disponibilidad ERA5-Land verificadas en la Actividad 1.2.
        Las 13 celdas con ausencia persistente permanecen documentadas
        en el dominio espacial, pero no se utilizan en este análisis.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{act13_n_years}</div>
            <div class="label">Años</div>
        </div>

        <div class="card">
            <div class="value">{act13_days:,}</div>
            <div class="label">Días</div>
        </div>

        <div class="card">
            <div class="value">{act13_cells}</div>
            <div class="label">Celdas climáticas</div>
        </div>

        <div class="card">
            <div class="value">{act13_actual_rows:,}</div>
            <div class="label">Registros</div>
        </div>

        <div class="card">
            <div class="value">{act13_duplicates}</div>
            <div class="label">Duplicados</div>
        </div>

        <div class="card">
            <div class="value">{act13_missing_values}</div>
            <div class="label">Valores faltantes</div>
        </div>
    </div>
</section>

<section>
    <h3>QA global 1991–2020</h3>

    <table class="meta-table">
        <tr>
            <td>Periodo</td>
            <td>
                <strong>
                    {act13_start_year}–{act13_end_year}
                </strong>
            </td>
        </tr>

        <tr>
            <td>Filas esperadas</td>
            <td>{act13_expected_rows:,}</td>
        </tr>

        <tr>
            <td>Filas obtenidas</td>
            <td>{act13_actual_rows:,}</td>
        </tr>

        <tr>
            <td>Duplicados</td>
            <td>{act13_duplicates}</td>
        </tr>

        <tr>
            <td>Valores faltantes</td>
            <td>{act13_missing_values}</td>
        </tr>

        <tr>
            <td>Estado</td>
            <td><strong>{act13_status}</strong></td>
        </tr>

        <tr>
            <td>Run</td>
            <td><code>{act13_run_id}</code></td>
        </tr>

        <tr>
            <td>Commit</td>
            <td><code>{act13_git_commit}</code></td>
        </tr>
    </table>

    <div class="note">
        El control de calidad final verificó continuidad temporal,
        número esperado de registros, unicidad de las combinaciones
        celda-fecha y ausencia de datos faltantes.
    </div>
</section>

<section>
    <h3>QA por variable ERA5-Land</h3>

    <div class="table-wrapper">
        {act13_qa_html}
    </div>
</section>

<section>
    <h3>Resumen por año</h3>

    <p>
        Cada año fue descargado y validado individualmente antes
        de construir el conjunto consolidado 1991–2020.
    </p>

    <div class="table-wrapper">
        {act13_years_html}
    </div>
</section>

<section id="act-1-4">
    <h3>Actividad 1.4 — Transformaciones físicas y QA</h3>

    <div class="note">
        El baseline ERA5-Land 1991–2020 fue convertido desde
        unidades nativas hacia variables físicamente interpretables.
        El dataset RAW original se conserva intacto.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{act14_cells}</div>
            <div class="label">Celdas</div>
        </div>

        <div class="card">
            <div class="value">{act14_days:,}</div>
            <div class="label">Días</div>
        </div>

        <div class="card">
            <div class="value">{act14_rows:,}</div>
            <div class="label">Registros</div>
        </div>

        <div class="card">
            <div class="value">{act14_duplicates}</div>
            <div class="label">Duplicados</div>
        </div>

        <div class="card">
            <div class="value">{act14_missing}</div>
            <div class="label">Missing</div>
        </div>

        <div class="card">
            <div class="value">{act14_status}</div>
            <div class="label">Estado QA</div>
        </div>
    </div>
</section>

<section>
    <h3>Transformaciones realizadas</h3>

    <table class="meta-table">
        <tr><td>Temperatura</td><td>K → °C</td></tr>
        <tr><td>Precipitación</td><td>m → mm/día</td></tr>
        <tr><td>Radiación</td><td>J/m² → MJ/m²/día</td></tr>
        <tr><td>Viento</td><td>u10, v10 y magnitud vectorial</td></tr>
        <tr><td>Humedad</td><td>Depresión punto de rocío + VPD</td></tr>
        <tr><td>Evaporación potencial</td><td>m → mm/día; signo ECMWF conservado</td></tr>
    </table>
</section>

<section>
    <h3>Control de calidad físico</h3>

    <table class="meta-table">
        <tr>
            <td>Violaciones Tmin ≤ Tmedia ≤ Tmax</td>
            <td>{act14_physical["temperature_order_violations"]}</td>
        </tr>
        <tr>
            <td>Punto de rocío > temperatura</td>
            <td>{act14_physical["dewpoint_above_temperature_count"]}</td>
        </tr>
        <tr>
            <td>Radiación negativa</td>
            <td>{act14_physical["negative_radiation_count"]}</td>
        </tr>
        <tr>
            <td>Precipitación negativa procesada</td>
            <td>{act14_physical["negative_processed_precip_count"]}</td>
        </tr>
        <tr>
            <td>VPD negativo</td>
            <td>{act14_physical["negative_processed_vpd_count"]}</td>
        </tr>
    </table>

    <div class="note">
        Se detectaron {precip_neg:,} valores RAW de precipitación
        ligeramente negativos. El mínimo fue {precip_neg_min:.8f} mm.
        Se llevaron a cero únicamente en el dataset procesado.
    </div>
</section>

<section>
    <h3>QA por variable procesada</h3>

    <div class="table-wrapper">
        {act14_qa_html}
    </div>
</section>

<section>
    <h3>Trazabilidad</h3>

    <table class="meta-table">
        <tr>
            <td>Baseline de origen</td>
            <td><code>{act14_source_run}</code></td>
        </tr>
        <tr>
            <td>Estado</td>
            <td><strong>{act14_status}</strong></td>
        </tr>
    </table>
</section>

<section id="act-1-5">
    <h3>Actividad 1.5 — Descriptores climatológicos</h3>

    <div class="note">
        Los 30 años de observaciones diarias fueron resumidos
        en una matriz climática con una fila por cada celda
        ERA5-Land disponible.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{act15_rows}</div>
            <div class="label">Celdas</div>
        </div>

        <div class="card">
            <div class="value">{act15_feature_count}</div>
            <div class="label">Descriptores</div>
        </div>

        <div class="card">
            <div class="value">{act15_missing}</div>
            <div class="label">Missing</div>
        </div>

        <div class="card">
            <div class="value">{act15_infinite}</div>
            <div class="label">Infinitos</div>
        </div>

        <div class="card">
            <div class="value">{act15_duplicates}</div>
            <div class="label">Píxeles duplicados</div>
        </div>

        <div class="card">
            <div class="value">{act15_status}</div>
            <div class="label">Estado QA</div>
        </div>
    </div>
</section>

<section>
    <h3>Matriz climática</h3>

    <div class="note">
        Cada una de las 340 celdas queda representada por
        15 variables descriptivas de temperatura, precipitación,
        radiación, humedad atmosférica y viento.
        Esta matriz será la entrada del análisis multivariado
        del Objetivo Específico 2.
    </div>

    <table class="meta-table">
        <tr>
            <td>Filas</td>
            <td>{act15_rows}</td>
        </tr>

        <tr>
            <td>Pixel ID únicos</td>
            <td>{act15_pixels}</td>
        </tr>

        <tr>
            <td>Descriptores</td>
            <td>{act15_feature_count}</td>
        </tr>

        <tr>
            <td>Baseline procesado de origen</td>
            <td><code>{act15_source_run}</code></td>
        </tr>
    </table>
</section>

<section>
    <h3>Distribución de los descriptores</h3>

    <div class="table-wrapper">
        {act15_qa_html}
    </div>
</section>

<section>
    <h3>Resultado</h3>

    <div class="note">
        La matriz final contiene {act15_rows} celdas y
        {act15_feature_count} descriptores, sin valores faltantes,
        infinitos ni píxeles duplicados.
    </div>
</section>

<section id="act-2-1">
    <h3>Actividad 2.1 — Redundancia, selección y estandarización</h3>

    <div class="note">
        Los 15 descriptores climáticos fueron evaluados mediante
        correlación de Pearson. Los pares con |r| ≥ 0.90 se
        utilizaron como bandera de redundancia y no como regla
        automática de eliminación.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{act21_rows}</div>
            <div class="label">Celdas</div>
        </div>

        <div class="card">
            <div class="value">{act21_original}</div>
            <div class="label">Descriptores originales</div>
        </div>

        <div class="card">
            <div class="value">{act21_high_count}</div>
            <div class="label">Pares |r| ≥ 0.90</div>
        </div>

        <div class="card">
            <div class="value">{act21_selected}</div>
            <div class="label">Variables retenidas</div>
        </div>

        <div class="card">
            <div class="value">{act21_excluded}</div>
            <div class="label">Variables excluidas</div>
        </div>

        <div class="card">
            <div class="value">{act21_status}</div>
            <div class="label">Estado</div>
        </div>
    </div>
</section>

<section>
    <h3>Redundancia detectada</h3>

    <div class="table-wrapper">
        {act21_high_html}
    </div>
</section>

<section>
    <h3>Resultado de la estandarización</h3>

    <table class="meta-table">
        <tr>
            <td>Filas</td>
            <td>{act21_std["rows"]}</td>
        </tr>
        <tr>
            <td>Variables</td>
            <td>{act21_std["features"]}</td>
        </tr>
        <tr>
            <td>Missing</td>
            <td>{act21_std["missing_values"]}</td>
        </tr>
        <tr>
            <td>Infinitos</td>
            <td>{act21_std["infinite_values"]}</td>
        </tr>
        <tr>
            <td>Máximo |media z|</td>
            <td>{act21_std["max_abs_feature_mean"]:.3e}</td>
        </tr>
        <tr>
            <td>Máxima desviación de sd=1</td>
            <td>{act21_std["max_abs_std_deviation_from_one"]:.3e}</td>
        </tr>
    </table>
</section>

<section>
    <h3>Parámetros del StandardScaler</h3>

    <div class="table-wrapper">
        {act21_scaler_html}
    </div>
</section>

<section id="act-2-2">
    <h3>Actividad 2.2 — Análisis de Componentes Principales</h3>

    <div class="note">
        La matriz climática estandarizada fue transformada mediante
        PCA. Se conservó el número mínimo de componentes necesario
        para explicar al menos el 90% de la varianza acumulada.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{act22_rows}</div>
            <div class="label">Celdas</div>
        </div>

        <div class="card">
            <div class="value">{act22_input_features}</div>
            <div class="label">Variables de entrada</div>
        </div>

        <div class="card">
            <div class="value">{act22_components}</div>
            <div class="label">PCs retenidos</div>
        </div>

        <div class="card">
            <div class="value">{act22_variance_pct:.2f}%</div>
            <div class="label">Varianza acumulada</div>
        </div>

        <div class="card">
            <div class="value">{act22_qa["missing_values"]}</div>
            <div class="label">Missing</div>
        </div>

        <div class="card">
            <div class="value">{act22_status}</div>
            <div class="label">Estado</div>
        </div>
    </div>
</section>

<section>
    <h3>Varianza explicada</h3>

    <div class="table-wrapper">
        {act22_explained_html}
    </div>

    <div style="margin-top:1.5rem">
        <img
            src="{act22_scree_src}"
            alt="Scree plot PCA"
            style="max-width:100%;height:auto;"
        >
    </div>
</section>

<section>
    <h3>Loadings de los componentes retenidos</h3>

    <div class="table-wrapper">
        {act22_loadings_html}
    </div>

    <div style="margin-top:1.5rem">
        <img
            src="{act22_heatmap_src}"
            alt="Heatmap de loadings PCA"
            style="max-width:100%;height:auto;"
        >
    </div>
</section>

<section>
    <h3>Salida para clustering</h3>

    <div class="note">
        La representación multivariada utilizada en las etapas
        siguientes contiene {act22_rows} celdas descritas por
        {act22_components} componentes principales, que explican
        {act22_variance_pct:.2f}% de la varianza acumulada.
    </div>
</section>

<section id="act-2-3">
    <h3>Actividad 2.3 — HAC-Ward</h3>

    <div class="note">
        HAC-Ward se ejecutó sobre los scores PCA retenidos.
        Se evaluaron múltiples soluciones candidatas sin imponer
        restricciones espaciales y sin seleccionar todavía un K final.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{act23_rows}</div>
            <div class="label">Celdas</div>
        </div>

        <div class="card">
            <div class="value">{act23_metadata["input_qa"]["dimensions"]}</div>
            <div class="label">PCs</div>
        </div>

        <div class="card">
            <div class="value">{act23_k_count}</div>
            <div class="label">Valores de K</div>
        </div>

        <div class="card">
            <div class="value">{act23_metadata["status"]}</div>
            <div class="label">Estado</div>
        </div>
    </div>

    <div class="table-wrapper">
        {act23_metrics_html}
    </div>
</section>


<section id="act-2-4">
    <h3>Actividad 2.4 — SKATER</h3>

    <div class="note">
        SKATER utiliza los mismos scores PCA que HAC-Ward,
        incorporando la vecindad Rook para construir regiones
        espacialmente contiguas.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{act24_rows}</div>
            <div class="label">Celdas</div>
        </div>

        <div class="card">
            <div class="value">{act24_rook["components"]}</div>
            <div class="label">Componentes Rook</div>
        </div>

        <div class="card">
            <div class="value">{act24_rook["islands"]}</div>
            <div class="label">Islas</div>
        </div>

        <div class="card">
            <div class="value">{act24_metadata["connectivity_qa"]["max_fragmentation_excess"]}</div>
            <div class="label">Fragmentación máxima</div>
        </div>

        <div class="card">
            <div class="value">{act24_metadata["status"]}</div>
            <div class="label">Estado</div>
        </div>
    </div>

    <div class="table-wrapper">
        {act24_metrics_html}
    </div>
</section>


<section id="act-2-5">
    <h3>Actividad 2.5 — Selección multicriterio del número de zonas</h3>

    <div class="note">
        HAC-Ward y SKATER fueron comparados utilizando el mismo
        rango de K. Se integraron Silhouette, Davies-Bouldin,
        evidencia de codo WSS y tamaños de grupos mediante
        consenso de rankings.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{act25_selected_k}</div>
            <div class="label">K* seleccionado</div>
        </div>

        <div class="card">
            <div class="value">{act25_hac_elbow}</div>
            <div class="label">Codo HAC</div>
        </div>

        <div class="card">
            <div class="value">{act25_skater_elbow}</div>
            <div class="label">Codo SKATER</div>
        </div>

        <div class="card">
            <div class="value">{act25_metadata["status"]}</div>
            <div class="label">Estado</div>
        </div>
    </div>

    <div class="table-wrapper">
        {act25_summary_html}
    </div>

    <div class="note">
        Resultado: K* = {act25_selected_k}. Esta actividad
        determina únicamente el número común de zonas.
        La decisión entre HAC-Ward y SKATER se realiza en OE3.
    </div>
</section>

<section id="act-3-1">
    <h3>Actividad 3.1 — Evaluación estadística y concordancia</h3>

    <div class="note">
        HAC-Ward y SKATER se comparan utilizando el mismo K
        seleccionado en OE2. ARI y NMI cuantifican la semejanza
        entre particiones; la coincidencia celda a celda se calcula
        después de alinear las etiquetas mediante Hungarian.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{act31_k}</div>
            <div class="label">K común</div>
        </div>

        <div class="card">
            <div class="value">{act31_ari:.3f}</div>
            <div class="label">ARI</div>
        </div>

        <div class="card">
            <div class="value">{act31_nmi:.3f}</div>
            <div class="label">NMI</div>
        </div>

        <div class="card">
            <div class="value">{act31_agreement:.2f}%</div>
            <div class="label">Coincidencia</div>
        </div>

        <div class="card">
            <div class="value">{act31_disagreement}</div>
            <div class="label">Celdas distintas</div>
        </div>
    </div>

    <img
        src="{act31_map_src}"
        alt="Comparación HAC versus SKATER"
        style="max-width:100%;height:auto;"
    >
</section>


<section id="act-3-2">
    <h3>Actividad 3.2 — Coherencia y fragmentación espacial</h3>

    <div class="note">
        Se evalúa cada zonificación sobre el mismo grafo Rook.
        F mide el exceso de componentes espaciales y RB representa
        la proporción de aristas de vecindad que cruzan entre zonas.
    </div>

    <div class="table-wrapper">
        {act32_summary_html}
    </div>

    <h4>Componentes por zona</h4>

    <div class="table-wrapper">
        {act32_cluster_html}
    </div>

    <img
        src="{act32_map_src}"
        alt="Fragmentación espacial"
        style="max-width:100%;height:auto;"
    >
</section>


<section id="act-3-3">
    <h3>Actividad 3.3 — Interpretación climática y selección final</h3>

    <div class="card-grid">
        <div class="card">
            <div class="value">{act33_selected_method}</div>
            <div class="label">Método final</div>
        </div>

        <div class="card">
            <div class="value">{act33_selected_k}</div>
            <div class="label">Zonas</div>
        </div>

        <div class="card">
            <div class="value">{act33_metadata["expected_rows"]}</div>
            <div class="label">Celdas zonificadas</div>
        </div>

        <div class="card">
            <div class="value">{len(act33_metadata["feature_columns"])}</div>
            <div class="label">Descriptores interpretados</div>
        </div>
    </div>

    <div class="note">
        {act33_reason}
    </div>

    <h4>Evidencia para la selección</h4>

    <div class="table-wrapper">
        {act33_evidence_html}
    </div>

    <h4>Variables más características de cada zona</h4>

    <div class="table-wrapper">
        {act33_profiles_html}
    </div>

    <img
        src="{act33_heatmap_src}"
        alt="Perfiles climáticos de las zonas"
        style="max-width:100%;height:auto;"
    >

    <img
        src="{act33_map_src}"
        alt="Zonificación seleccionada"
        style="max-width:100%;height:auto;margin-top:1.5rem;"
    >
</section>


<section id="act-3-4">
    <h3>Actividad 3.4 — Producto final reproducible</h3>

    <div class="note">
        El producto final conserva el dominio espacial completo.
        Las celdas sin disponibilidad ERA5-Land permanecen
        representadas explícitamente, pero no reciben una zona
        climática ni son imputadas.
    </div>

    <div class="card-grid">
        <div class="card">
            <div class="value">{act34_method}</div>
            <div class="label">Método final</div>
        </div>

        <div class="card">
            <div class="value">{act34_k}</div>
            <div class="label">Zonas</div>
        </div>

        <div class="card">
            <div class="value">{act34_domain["official_spatial_cells"]}</div>
            <div class="label">Dominio espacial</div>
        </div>

        <div class="card">
            <div class="value">{act34_domain["zoned_cells"]}</div>
            <div class="label">Celdas zonificadas</div>
        </div>

        <div class="card">
            <div class="value">{act34_domain["excluded_no_era5_cells"]}</div>
            <div class="label">Sin ERA5</div>
        </div>

        <div class="card">
            <div class="value">{act34_metadata["status"]}</div>
            <div class="label">Estado</div>
        </div>
    </div>

    <h4>Resumen final de zonas</h4>

    <div class="table-wrapper">
        {act34_zone_html}
    </div>

    <img
        src="{act34_map_src}"
        alt="Mapa final de zonificación climática"
        style="max-width:100%;height:auto;"
    >

    <div class="note">
        La unidad analítica sigue siendo la celda ERA5-Land.
        El mapa no interpola ni genera resolución climática
        adicional.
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
