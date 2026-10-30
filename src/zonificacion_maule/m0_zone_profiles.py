import json
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from zonificacion_maule.era5 import get_git_info


ROOT = Path(__file__).resolve().parents[2]

ACT15_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe1" / "act_1_5"
)

ACT21_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_1"
)

ACT22_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_2"
)

ACT31_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe3" / "act_3_1"
)

ACT32_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe3" / "act_3_2"
)

PROCESSED_ROOT = (
    ROOT / "data" / "processed" / "m0" / "act_3_3"
)

RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe3" / "act_3_3"
)

GRID_PATH = (
    ROOT / "data" / "processed" / "grid_era5.gpkg"
)


# ============================================================
# UTILIDADES
# ============================================================

def read_json(path):
    with open(
        path,
        encoding="utf-8",
    ) as file:
        return json.load(file)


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


def latest_pass(
    root,
    prefix,
    activity,
):
    candidates = []

    for path in root.glob(
        f"{prefix}*/metadata.json"
    ):
        metadata = read_json(path)

        if metadata.get("status") != "PASS":
            continue

        if metadata.get("activity") != activity:
            continue

        candidates.append(
            (
                path.stat().st_mtime,
                path,
                metadata,
            )
        )

    if not candidates:
        raise FileNotFoundError(
            f"No existe run PASS de {activity}"
        )

    return max(
        candidates,
        key=lambda item: item[0],
    )


# ============================================================
# TRAZABILIDAD COMPLETA HASTA ACT. 1.5
# ============================================================

def resolve_sources():
    (
        _mtime32,
        metadata32_path,
        act32,
    ) = latest_pass(
        ACT32_RUNS_ROOT,
        "m0_spatial_validation_",
        "3.2",
    )

    act31_run = (
        act32["source_run"]
    )

    metadata31_path = (
        ACT31_RUNS_ROOT
        / act31_run
        / "metadata.json"
    )

    if not metadata31_path.exists():
        raise FileNotFoundError(
            metadata31_path
        )

    act31 = read_json(
        metadata31_path
    )

    if act31.get("status") != "PASS":
        raise RuntimeError(
            "La Actividad 3.1 fuente no es PASS."
        )

    if (
        int(act31["selected_k"])
        != int(act32["selected_k"])
    ):
        raise RuntimeError(
            "3.1 y 3.2 no utilizan el mismo K*."
        )

    if (
        int(act31["expected_rows"])
        != int(act32["expected_rows"])
    ):
        raise RuntimeError(
            "3.1 y 3.2 no utilizan "
            "el mismo dominio."
        )

    pca_run = (
        act31["source_runs"]["pca"]
    )

    pca_metadata_path = (
        ACT22_RUNS_ROOT
        / pca_run
        / "metadata.json"
    )

    if not pca_metadata_path.exists():
        raise FileNotFoundError(
            pca_metadata_path
        )

    pca = read_json(
        pca_metadata_path
    )

    standardized_run = (
        pca["source_run"]
    )

    standardize_metadata_path = (
        ACT21_RUNS_ROOT
        / standardized_run
        / "metadata.json"
    )

    if not standardize_metadata_path.exists():
        raise FileNotFoundError(
            standardize_metadata_path
        )

    standardized = read_json(
        standardize_metadata_path
    )

    feature_run = (
        standardized["source_run"]
    )

    feature_metadata_path = (
        ACT15_RUNS_ROOT
        / feature_run
        / "metadata.json"
    )

    if not feature_metadata_path.exists():
        raise FileNotFoundError(
            feature_metadata_path
        )

    feature_metadata = read_json(
        feature_metadata_path
    )

    features_path = (
        ROOT
        / feature_metadata[
            "features_parquet"
        ]
    )

    labels_path = (
        ROOT
        / act31[
            "comparison_labels"
        ]
    )

    summary31_path = (
        ROOT
        / act31[
            "summary_file"
        ]
    )

    summary32_path = (
        ROOT
        / act32[
            "summary_file"
        ]
    )

    for path in [
        features_path,
        labels_path,
        summary31_path,
        summary32_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    feature_columns = list(
        feature_metadata[
            "feature_columns"
        ]
    )

    return {
        "act32": act32,
        "act32_run": act32["run_id"],
        "act31": act31,
        "act31_run": act31["run_id"],
        "pca_run": pca_run,
        "standardized_run": standardized_run,
        "feature_run": feature_run,
        "selected_k": int(
            act32["selected_k"]
        ),
        "expected_rows": int(
            act32["expected_rows"]
        ),
        "features_path": features_path,
        "feature_columns": feature_columns,
        "labels_path": labels_path,
        "summary31_path": summary31_path,
        "summary32_path": summary32_path,
    }


# ============================================================
# CARGA
# ============================================================

def load_analysis_table(source):
    features = pd.read_parquet(
        source["features_path"]
    )

    required_features = {
        "pixel_id",
        *source["feature_columns"],
    }

    missing = (
        required_features
        - set(features.columns)
    )

    if missing:
        raise RuntimeError(
            "Faltan descriptores climáticos: "
            f"{sorted(missing)}"
        )

    labels = pd.read_parquet(
        source["labels_path"],
        columns=[
            "pixel_id",
            "hac_label",
            "skater_label",
        ],
    )

    features["pixel_id"] = (
        features["pixel_id"].astype(str)
    )

    labels["pixel_id"] = (
        labels["pixel_id"].astype(str)
    )

    if features["pixel_id"].duplicated().any():
        raise RuntimeError(
            "Features con pixel_id duplicados."
        )

    if labels["pixel_id"].duplicated().any():
        raise RuntimeError(
            "Labels con pixel_id duplicados."
        )

    table = labels.merge(
        features[
            [
                "pixel_id",
                *source[
                    "feature_columns"
                ],
            ]
        ],
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    table = (
        table
        .sort_values("pixel_id")
        .reset_index(drop=True)
    )

    if (
        len(table)
        != source["expected_rows"]
    ):
        raise RuntimeError(
            "La tabla 3.3 no conserva "
            "el dominio analítico."
        )

    if table.isna().any().any():
        raise RuntimeError(
            "La tabla 3.3 contiene missing."
        )

    return table


# ============================================================
# PERFILES CLIMÁTICOS
# ============================================================

def build_profiles(
    table,
    source,
):
    feature_columns = (
        source["feature_columns"]
    )

    records = []

    z_records = []

    regional_mean = (
        table[
            feature_columns
        ].mean()
    )

    regional_std = (
        table[
            feature_columns
        ].std(ddof=0)
    )

    if (
        regional_std == 0
    ).any():
        raise RuntimeError(
            "Existe un descriptor sin variación."
        )

    methods = {
        "HAC": "hac_label",
        "SKATER": "skater_label",
    }

    for method, label_column in (
        methods.items()
    ):
        for zone, group in table.groupby(
            label_column
        ):
            for feature in (
                feature_columns
            ):
                values = group[
                    feature
                ]

                mean = float(
                    values.mean()
                )

                records.append(
                    {
                        "method": method,
                        "zone": int(zone),
                        "feature": feature,
                        "n_cells": int(
                            len(group)
                        ),
                        "mean": mean,
                        "median": float(
                            values.median()
                        ),
                        "std": float(
                            values.std(
                                ddof=0
                            )
                        ),
                        "min": float(
                            values.min()
                        ),
                        "max": float(
                            values.max()
                        ),
                    }
                )

                z_records.append(
                    {
                        "method": method,
                        "zone": int(zone),
                        "feature": feature,
                        "mean_z": float(
                            (
                                mean
                                - regional_mean[
                                    feature
                                ]
                            )
                            / regional_std[
                                feature
                            ]
                        ),
                    }
                )

    return (
        pd.DataFrame(records),
        pd.DataFrame(z_records),
    )


# ============================================================
# EVIDENCIA MÉTODOS
# ============================================================

def build_method_evidence(
    source,
):
    statistical = pd.read_csv(
        source["summary31_path"]
    )

    if len(statistical) != 1:
        raise RuntimeError(
            "3.1 debe contener "
            "una fila resumen."
        )

    stat = statistical.iloc[0]

    spatial = pd.read_csv(
        source["summary32_path"]
    )

    spatial = (
        spatial
        .set_index("method")
    )

    required_methods = {
        "HAC",
        "SKATER",
    }

    if (
        set(spatial.index)
        != required_methods
    ):
        raise RuntimeError(
            "3.2 no contiene exactamente "
            "HAC y SKATER."
        )

    records = []

    metric_map = {
        "HAC": {
            "silhouette": (
                "hac_silhouette"
            ),
            "davies_bouldin": (
                "hac_davies_bouldin"
            ),
            "wss": "hac_wss",
        },
        "SKATER": {
            "silhouette": (
                "skater_silhouette"
            ),
            "davies_bouldin": (
                "skater_davies_bouldin"
            ),
            "wss": "skater_wss",
        },
    }

    for method in [
        "HAC",
        "SKATER",
    ]:
        spatial_row = (
            spatial.loc[method]
        )

        metric_names = (
            metric_map[method]
        )

        records.append(
            {
                "method": method,
                "silhouette": float(
                    stat[
                        metric_names[
                            "silhouette"
                        ]
                    ]
                ),
                "davies_bouldin": float(
                    stat[
                        metric_names[
                            "davies_bouldin"
                        ]
                    ]
                ),
                "wss": float(
                    stat[
                        metric_names[
                            "wss"
                        ]
                    ]
                ),
                "fragmentation_excess": int(
                    spatial_row[
                        "fragmentation_excess"
                    ]
                ),
                "disconnected_clusters": int(
                    spatial_row[
                        "disconnected_clusters"
                    ]
                ),
                "singleton_fragments": int(
                    spatial_row[
                        "singleton_fragments"
                    ]
                ),
                "boundary_ratio": float(
                    spatial_row[
                        "boundary_ratio"
                    ]
                ),
                "min_cluster_size": int(
                    spatial_row[
                        "min_cluster_size"
                    ]
                ),
                "max_cluster_size": int(
                    spatial_row[
                        "max_cluster_size"
                    ]
                ),
            }
        )

    evidence = pd.DataFrame(
        records
    )

    evidence[
        "spatially_eligible"
    ] = (
        evidence[
            "disconnected_clusters"
        ]
        == 0
    )

    # Rankings se calculan para disponer de
    # un desempate reproducible si ambos métodos
    # resultan espacialmente elegibles.
    evidence[
        "rank_silhouette"
    ] = evidence[
        "silhouette"
    ].rank(
        ascending=False,
        method="min",
    )

    evidence[
        "rank_davies_bouldin"
    ] = evidence[
        "davies_bouldin"
    ].rank(
        ascending=True,
        method="min",
    )

    evidence[
        "rank_wss"
    ] = evidence[
        "wss"
    ].rank(
        ascending=True,
        method="min",
    )

    evidence[
        "rank_boundary_ratio"
    ] = evidence[
        "boundary_ratio"
    ].rank(
        ascending=True,
        method="min",
    )

    evidence[
        "mean_quality_rank"
    ] = evidence[
        [
            "rank_silhouette",
            "rank_davies_bouldin",
            "rank_wss",
            "rank_boundary_ratio",
        ]
    ].mean(
        axis=1
    )

    return evidence


# ============================================================
# SELECCIÓN FINAL DE MÉTODO
# ============================================================

def select_method(
    evidence,
):
    eligible = evidence[
        evidence[
            "spatially_eligible"
        ]
    ].copy()

    if len(eligible) == 1:
        row = eligible.iloc[0]

        reason = (
            "Único método con todas las zonas "
            "espacialmente conectadas bajo "
            "contigüidad Rook."
        )

        return (
            str(row["method"]),
            reason,
            row,
        )

    if len(eligible) > 1:
        ordered = (
            eligible
            .sort_values(
                [
                    "mean_quality_rank",
                    "boundary_ratio",
                    "silhouette",
                    "method",
                ],
                ascending=[
                    True,
                    True,
                    False,
                    True,
                ],
            )
        )

        row = ordered.iloc[0]

        reason = (
            "Ambos métodos satisfacen la "
            "conectividad espacial; se selecciona "
            "el de mejor consenso entre calidad "
            "interna y razón de fronteras."
        )

        return (
            str(row["method"]),
            reason,
            row,
        )

    # Fallback reproducible si ningún método
    # resultara completamente conectado.
    ordered = (
        evidence
        .sort_values(
            [
                "fragmentation_excess",
                "disconnected_clusters",
                "singleton_fragments",
                "boundary_ratio",
                "mean_quality_rank",
                "method",
            ],
            ascending=[
                True,
                True,
                True,
                True,
                True,
                True,
            ],
        )
    )

    row = ordered.iloc[0]

    reason = (
        "Ningún método satisface conectividad "
        "completa; se selecciona la alternativa "
        "con menor fragmentación espacial y, "
        "como desempate, mejor calidad global."
    )

    return (
        str(row["method"]),
        reason,
        row,
    )


# ============================================================
# PRODUCTO DEL MÉTODO SELECCIONADO
# ============================================================

def build_selected_product(
    table,
    selected_method,
):
    label_column = {
        "HAC": "hac_label",
        "SKATER": "skater_label",
    }[
        selected_method
    ]

    result = table[
        [
            "pixel_id",
            label_column,
        ]
    ].copy()

    result = result.rename(
        columns={
            label_column: "zone_id"
        }
    )

    result[
        "selected_method"
    ] = selected_method

    return result


def build_selected_spatial(
    selected_labels,
    expected_rows,
):
    if not GRID_PATH.exists():
        raise FileNotFoundError(
            GRID_PATH
        )

    grid = gpd.read_file(
        GRID_PATH
    )

    grid["pixel_id"] = (
        grid["pixel_id"].astype(str)
    )

    grid = (
        grid[
            [
                "pixel_id",
                "geometry",
            ]
        ]
        .drop_duplicates(
            subset="pixel_id"
        )
    )

    spatial = grid.merge(
        selected_labels,
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    if len(spatial) != expected_rows:
        raise RuntimeError(
            "Producto 3.3 perdió celdas."
        )

    return spatial


# ============================================================
# FIGURAS
# ============================================================

def save_profile_heatmap(
    profile_z,
    method,
    output_path,
):
    selected = profile_z[
        profile_z["method"]
        == method
    ]

    matrix = selected.pivot(
        index="zone",
        columns="feature",
        values="mean_z",
    )

    fig, ax = plt.subplots(
        figsize=(
            max(
                12,
                0.8
                * len(
                    matrix.columns
                ),
            ),
            6,
        )
    )

    image = ax.imshow(
        matrix.to_numpy(),
        aspect="auto",
        cmap="coolwarm",
        vmin=-2,
        vmax=2,
    )

    ax.set_xticks(
        range(
            len(
                matrix.columns
            )
        )
    )

    ax.set_xticklabels(
        matrix.columns,
        rotation=70,
        ha="right",
        fontsize=8,
    )

    ax.set_yticks(
        range(
            len(
                matrix.index
            )
        )
    )

    ax.set_yticklabels(
        [
            f"Zona {zone}"
            for zone
            in matrix.index
        ]
    )

    ax.set_title(
        f"Perfiles climáticos relativos — {method}"
    )

    fig.colorbar(
        image,
        ax=ax,
        label=(
            "Media de zona estandarizada "
            "respecto del dominio"
        ),
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_selected_map(
    spatial,
    selected_method,
    output_path,
):
    fig, ax = plt.subplots(
        figsize=(8, 9)
    )

    spatial.plot(
        column="zone_id",
        categorical=True,
        legend=True,
        edgecolor="black",
        linewidth=0.25,
        ax=ax,
    )

    ax.set_title(
        "Zonificación seleccionada "
        f"— {selected_method}"
    )

    ax.set_axis_off()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# REPORTE
# ============================================================

def write_report(
    path,
    run_id,
    source,
    evidence,
    selected_method,
    selection_reason,
    profile_z,
):
    selected_row = (
        evidence[
            evidence["method"]
            == selected_method
        ]
        .iloc[0]
    )

    lines = [
        "# OE3 - Actividad 3.3",
        "",
        "# Perfiles climáticos y selección del método",
        "",
        f"Run: `{run_id}`",
        "",
        "## Fuente",
        "",
        (
            f"- Actividad 3.1: "
            f"`{source['act31_run']}`"
        ),
        (
            f"- Actividad 3.2: "
            f"`{source['act32_run']}`"
        ),
        (
            f"- Matriz climática: "
            f"`{source['feature_run']}`"
        ),
        (
            f"- K*: "
            f"{source['selected_k']}"
        ),
        (
            f"- Celdas: "
            f"{source['expected_rows']}"
        ),
        "",
        "## Evidencia comparativa",
        "",
        (
            "| Método | Silhouette | DB | WSS | "
            "F | Desconectados | RB | Elegible espacial |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for row in (
        evidence.itertuples(
            index=False
        )
    ):
        lines.append(
            f"| {row.method} "
            f"| {row.silhouette:.4f} "
            f"| {row.davies_bouldin:.4f} "
            f"| {row.wss:.2f} "
            f"| {row.fragmentation_excess} "
            f"| {row.disconnected_clusters} "
            f"| {row.boundary_ratio:.4f} "
            f"| {row.spatially_eligible} |"
        )

    lines.extend(
        [
            "",
            "## Regla de decisión",
            "",
            (
                "Para el producto de zonificación, "
                "la conectividad espacial de cada "
                "zona se utiliza como requisito de "
                "elegibilidad. Si más de un método "
                "cumple este requisito, se utiliza "
                "un consenso entre Silhouette, "
                "Davies-Bouldin, WSS y razón de "
                "fronteras."
            ),
            "",
            "## Método seleccionado",
            "",
            f"**{selected_method}**",
            "",
            selection_reason,
            "",
            (
                f"- Silhouette: "
                f"{selected_row['silhouette']:.4f}"
            ),
            (
                f"- Davies-Bouldin: "
                f"{selected_row['davies_bouldin']:.4f}"
            ),
            (
                f"- WSS: "
                f"{selected_row['wss']:.2f}"
            ),
            (
                f"- F: "
                f"{int(selected_row['fragmentation_excess'])}"
            ),
            (
                f"- Clusters desconectados: "
                f"{int(selected_row['disconnected_clusters'])}"
            ),
            (
                f"- RB: "
                f"{selected_row['boundary_ratio']:.4f}"
            ),
            "",
            "## Perfiles climáticos",
            "",
            (
                "Las zonas se interpretan usando "
                "los descriptores climáticos "
                "originales de la Actividad 1.5, "
                "no los componentes PCA."
            ),
            "",
        ]
    )

    selected_profiles = profile_z[
        profile_z["method"]
        == selected_method
    ]

    for zone in sorted(
        selected_profiles["zone"]
        .unique()
    ):
        zone_table = (
            selected_profiles[
                selected_profiles[
                    "zone"
                ]
                == zone
            ]
            .assign(
                abs_z=lambda df:
                    df["mean_z"].abs()
            )
            .sort_values(
                "abs_z",
                ascending=False,
            )
            .head(5)
        )

        lines.append(
            f"### Zona {zone}"
        )

        lines.append("")

        for row in (
            zone_table.itertuples(
                index=False
            )
        ):
            direction = (
                "sobre"
                if row.mean_z > 0
                else "bajo"
            )

            lines.append(
                f"- `{row.feature}`: "
                f"z={row.mean_z:.2f}, "
                f"{direction} la media regional."
            )

        lines.append("")

    lines.extend(
        [
            "## Estado",
            "",
            "**PASS**",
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
    print("OE3 - ACTIVIDAD 3.3")
    print("PERFILES CLIMÁTICOS + SELECCIÓN FINAL")
    print("=====================================")

    git_info = get_git_info()

    short_commit = (
        git_info["commit"][:7]
        if git_info["commit"]
        else "unknown"
    )

    run_id = (
        f"m0_zone_profiles_"
        f"{short_commit}"
    )

    data_dir = (
        PROCESSED_ROOT
        / run_id
    )

    run_dir = (
        RUNS_ROOT
        / run_id
    )

    figures_dir = (
        run_dir
        / "figures"
    )

    data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    source = resolve_sources()

    print()
    print("TRAZABILIDAD")
    print("============")

    print(
        f"Act. 3.1: "
        f"{source['act31_run']}"
    )

    print(
        f"Act. 3.2: "
        f"{source['act32_run']}"
    )

    print(
        f"Features: "
        f"{source['feature_run']}"
    )

    print(
        f"K*: "
        f"{source['selected_k']}"
    )

    print(
        f"Celdas: "
        f"{source['expected_rows']}"
    )

    print(
        "Descriptores interpretativos: "
        f"{len(source['feature_columns'])}"
    )

    table = load_analysis_table(
        source
    )

    (
        profiles,
        profile_z,
    ) = build_profiles(
        table,
        source,
    )

    evidence = (
        build_method_evidence(
            source
        )
    )

    (
        selected_method,
        selection_reason,
        selected_evidence,
    ) = select_method(
        evidence
    )

    print()
    print("EVIDENCIA COMPARATIVA")
    print("=====================")

    print(
        evidence[
            [
                "method",
                "silhouette",
                "davies_bouldin",
                "wss",
                "fragmentation_excess",
                "disconnected_clusters",
                "boundary_ratio",
                "spatially_eligible",
                "mean_quality_rank",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("DECISIÓN FINAL")
    print("==============")

    print(
        f"Método seleccionado: "
        f"{selected_method}"
    )

    print(
        f"Razón: "
        f"{selection_reason}"
    )

    selected_labels = (
        build_selected_product(
            table,
            selected_method,
        )
    )

    selected_spatial = (
        build_selected_spatial(
            selected_labels,
            source["expected_rows"],
        )
    )

    # --------------------------------------------------------
    # Salidas
    # --------------------------------------------------------

    profiles_path = (
        run_dir
        / "zone_profiles_long.csv"
    )

    profile_z_path = (
        run_dir
        / "zone_profile_zscores.csv"
    )

    evidence_path = (
        run_dir
        / "method_selection_evidence.csv"
    )

    decision_path = (
        run_dir
        / "method_selection_decision.json"
    )

    labels_parquet = (
        data_dir
        / "selected_method_labels.parquet"
    )

    labels_csv = (
        data_dir
        / "selected_method_labels.csv"
    )

    labels_gpkg = (
        data_dir
        / "selected_method_labels.gpkg"
    )

    heatmap_path = (
        figures_dir
        / "selected_zone_profiles.png"
    )

    map_path = (
        figures_dir
        / "selected_zonation.png"
    )

    metadata_path = (
        run_dir
        / "metadata.json"
    )

    manifest_path = (
        run_dir
        / "manifest.json"
    )

    report_path = (
        run_dir
        / "report.md"
    )

    profiles.to_csv(
        profiles_path,
        index=False,
    )

    profile_z.to_csv(
        profile_z_path,
        index=False,
    )

    evidence.to_csv(
        evidence_path,
        index=False,
    )

    selected_labels.to_parquet(
        labels_parquet,
        index=False,
    )

    selected_labels.to_csv(
        labels_csv,
        index=False,
    )

    if labels_gpkg.exists():
        labels_gpkg.unlink()

    selected_spatial.to_file(
        labels_gpkg,
        driver="GPKG",
    )

    save_profile_heatmap(
        profile_z,
        selected_method,
        heatmap_path,
    )

    save_selected_map(
        selected_spatial,
        selected_method,
        map_path,
    )

    decision = {
        "selected_method": (
            selected_method
        ),
        "selected_k": (
            source["selected_k"]
        ),
        "reason": (
            selection_reason
        ),
        "rule": {
            "spatial_connectivity_gate": True,
            "tie_break_if_multiple_eligible": (
                "mean rank of silhouette, "
                "Davies-Bouldin, WSS and "
                "boundary ratio"
            ),
        },
        "selected_evidence": {
            key: (
                bool(value)
                if isinstance(
                    value,
                    (bool, np.bool_),
                )
                else (
                    int(value)
                    if isinstance(
                        value,
                        np.integer,
                    )
                    else (
                        float(value)
                        if isinstance(
                            value,
                            np.floating,
                        )
                        else value
                    )
                )
            )
            for key, value
            in selected_evidence
            .to_dict()
            .items()
        },
    }

    write_json(
        decision_path,
        decision,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE3",
        "activity": "3.3",
        "created_utc": (
            datetime.now(UTC).isoformat()
        ),
        "selected_method": (
            selected_method
        ),
        "selected_k": (
            source["selected_k"]
        ),
        "expected_rows": (
            source["expected_rows"]
        ),
        "feature_columns": (
            source["feature_columns"]
        ),
        "source_runs": {
            "act_1_5": (
                source["feature_run"]
            ),
            "act_3_1": (
                source["act31_run"]
            ),
            "act_3_2": (
                source["act32_run"]
            ),
        },
        "selection_reason": (
            selection_reason
        ),
        "status": "PASS",
        "git": git_info,
        "selected_labels": (
            relative_path(
                labels_parquet
            )
        ),
        "selected_gpkg": (
            relative_path(
                labels_gpkg
            )
        ),
        "profiles_file": (
            relative_path(
                profiles_path
            )
        ),
        "profile_zscores_file": (
            relative_path(
                profile_z_path
            )
        ),
        "method_evidence_file": (
            relative_path(
                evidence_path
            )
        ),
        "decision_file": (
            relative_path(
                decision_path
            )
        ),
    }

    write_json(
        metadata_path,
        metadata,
    )

    write_report(
        report_path,
        run_id,
        source,
        evidence,
        selected_method,
        selection_reason,
        profile_z,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE3",
        "activity": "3.3",
        "title": (
            "Perfiles climáticos y "
            "selección del método"
        ),
        "status": "PASS",
        "git_commit": (
            git_info["commit"]
        ),
        "git_branch": (
            git_info["branch"]
        ),
        "selected_method": (
            selected_method
        ),
        "selected_k": (
            source["selected_k"]
        ),
        "artifacts": {
            "labels_parquet": (
                relative_path(
                    labels_parquet
                )
            ),
            "labels_csv": (
                relative_path(
                    labels_csv
                )
            ),
            "labels_gpkg": (
                relative_path(
                    labels_gpkg
                )
            ),
            "profiles": (
                relative_path(
                    profiles_path
                )
            ),
            "profile_zscores": (
                relative_path(
                    profile_z_path
                )
            ),
            "method_evidence": (
                relative_path(
                    evidence_path
                )
            ),
            "decision": (
                relative_path(
                    decision_path
                )
            ),
            "profile_heatmap": (
                relative_path(
                    heatmap_path
                )
            ),
            "selected_map": (
                relative_path(
                    map_path
                )
            ),
            "metadata": (
                relative_path(
                    metadata_path
                )
            ),
            "report": (
                relative_path(
                    report_path
                )
            ),
        },
    }

    write_json(
        manifest_path,
        manifest,
    )

    print()
    print("PERFILES DEL MÉTODO SELECCIONADO")
    print("===============================")

    selected_z = (
        profile_z[
            profile_z["method"]
            == selected_method
        ]
    )

    for zone in sorted(
        selected_z["zone"].unique()
    ):
        strongest = (
            selected_z[
                selected_z["zone"]
                == zone
            ]
            .assign(
                abs_z=lambda df:
                    df["mean_z"].abs()
            )
            .sort_values(
                "abs_z",
                ascending=False,
            )
            .head(5)
        )

        print()
        print(
            f"Zona {zone}"
        )

        print(
            strongest[
                [
                    "feature",
                    "mean_z",
                ]
            ].to_string(
                index=False
            )
        )

    print()
    print("RESULTADO")
    print("=========")

    print("Estado: PASS")

    print(
        f"Método final: "
        f"{selected_method}"
    )

    print(
        f"K*: "
        f"{source['selected_k']}"
    )

    print(
        f"Celdas: "
        f"{source['expected_rows']}"
    )

    print(
        f"Descriptores de perfil: "
        f"{len(source['feature_columns'])}"
    )

    print()
    print("RUN REGISTRADO")
    print("==============")

    print(
        f"Run ID: {run_id}"
    )

    print(
        f"Labels: {labels_parquet}"
    )

    print(
        f"GeoPackage: {labels_gpkg}"
    )

    print(
        f"Perfiles: {profiles_path}"
    )

    print(
        f"Decisión: {decision_path}"
    )

    print(
        f"Mapa: {map_path}"
    )

    print(
        f"Metadata: {metadata_path}"
    )

    print(
        f"Reporte: {report_path}"
    )


if __name__ == "__main__":
    main()
