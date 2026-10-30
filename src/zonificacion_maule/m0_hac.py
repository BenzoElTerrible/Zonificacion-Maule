import json
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import (
    cut_tree,
    dendrogram,
    linkage,
)

from sklearn.metrics import (
    davies_bouldin_score,
    silhouette_score,
)

from zonificacion_maule.config import (
    CLUSTER_K_VALUES,
)

from zonificacion_maule.era5 import (
    get_git_info,
)


ROOT = Path(__file__).resolve().parents[2]

ACT22_RUNS_ROOT = (
    ROOT
    / "outputs"
    / "runs"
    / "oe2"
    / "act_2_2"
)

GRID_PATH = (
    ROOT
    / "data"
    / "processed"
    / "grid_era5.gpkg"
)

PROCESSED_ROOT = (
    ROOT
    / "data"
    / "processed"
    / "m0"
    / "act_2_3"
)

RUNS_ROOT = (
    ROOT
    / "outputs"
    / "runs"
    / "oe2"
    / "act_2_3"
)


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
    return str(
        path.relative_to(ROOT)
    )


# ============================================================
# RESOLVER PCA ACTUAL
# ============================================================

def resolve_pca_source():
    candidates = []

    for metadata_path in (
        ACT22_RUNS_ROOT.glob(
            "m0_pca_*/metadata.json"
        )
    ):
        with open(
            metadata_path,
            encoding="utf-8",
        ) as file:
            metadata = json.load(file)

        if metadata.get("status") != "PASS":
            continue

        if metadata.get("activity") != "2.2":
            continue

        candidates.append(
            (
                metadata_path.stat().st_mtime,
                metadata_path,
                metadata,
            )
        )

    if not candidates:
        raise FileNotFoundError(
            "No existe un run PASS "
            "de PCA en Actividad 2.2."
        )

    (
        _mtime,
        metadata_path,
        metadata,
    ) = max(
        candidates,
        key=lambda item: item[0],
    )

    scores_path = (
        ROOT
        / metadata[
            "selected_scores_parquet"
        ]
    )

    if not scores_path.exists():
        raise FileNotFoundError(
            scores_path
        )

    pc_columns = list(
        metadata["pca"][
            "selected_components"
        ]
    )

    expected_rows = int(
        metadata["pca_qa"]["rows"]
    )

    variance_retained = float(
        metadata["pca"][
            "cumulative_variance_selected"
        ]
    )

    return {
        "metadata_path": metadata_path,
        "metadata": metadata,
        "source_run": metadata["run_id"],
        "scores_path": scores_path,
        "pc_columns": pc_columns,
        "expected_rows": expected_rows,
        "variance_retained": (
            variance_retained
        ),
    }


# ============================================================
# CARGA + QA
# ============================================================

def load_scores(source):
    data = pd.read_parquet(
        source["scores_path"]
    )

    required = {
        "pixel_id",
        *source["pc_columns"],
    }

    missing = (
        required
        - set(data.columns)
    )

    if missing:
        raise RuntimeError(
            "Faltan columnas PCA: "
            f"{sorted(missing)}"
        )

    return data


def validate_input(
    data,
    source,
):
    pc_columns = (
        source["pc_columns"]
    )

    expected_rows = (
        source["expected_rows"]
    )

    values = data[
        pc_columns
    ]

    qa = {
        "rows": int(len(data)),
        "unique_pixels": int(
            data["pixel_id"].nunique()
        ),
        "dimensions": int(
            len(pc_columns)
        ),
        "missing_values": int(
            values.isna().sum().sum()
        ),
        "infinite_values": int(
            np.isinf(
                values.to_numpy()
            ).sum()
        ),
        "duplicated_pixels": int(
            data[
                "pixel_id"
            ].duplicated().sum()
        ),
    }

    if qa["rows"] != expected_rows:
        raise RuntimeError(
            "HAC no recibió todas las "
            "celdas provenientes del PCA."
        )

    if (
        qa["unique_pixels"]
        != expected_rows
    ):
        raise RuntimeError(
            "HAC no recibió todos los "
            "pixel_id del PCA."
        )

    if qa["missing_values"]:
        raise RuntimeError(
            "Existen missing values."
        )

    if qa["infinite_values"]:
        raise RuntimeError(
            "Existen valores infinitos."
        )

    if qa["duplicated_pixels"]:
        raise RuntimeError(
            "Existen pixel_id duplicados."
        )

    return qa


# ============================================================
# MÉTRICAS
# ============================================================

def calculate_wss(
    x,
    labels,
):
    total = 0.0

    for cluster in np.unique(
        labels
    ):
        points = x[
            labels == cluster
        ]

        centroid = points.mean(
            axis=0
        )

        total += float(
            np.sum(
                (
                    points
                    - centroid
                )
                ** 2
            )
        )

    return total


# ============================================================
# HAC WARD
# ============================================================

def evaluate_hac(
    data,
    source,
):
    pc_columns = (
        source["pc_columns"]
    )

    x = data[
        pc_columns
    ].to_numpy()

    linkage_matrix = linkage(
        x,
        method="ward",
        metric="euclidean",
    )

    labels_table = data[
        ["pixel_id"]
    ].copy()

    metric_rows = []

    valid_k_values = [
        int(k)
        for k in CLUSTER_K_VALUES
        if 1 < int(k) < len(data)
    ]

    if not valid_k_values:
        raise RuntimeError(
            "No existen valores K válidos."
        )

    for k in valid_k_values:
        labels = (
            cut_tree(
                linkage_matrix,
                n_clusters=k,
            )
            .reshape(-1)
            .astype(int)
            + 1
        )

        actual_k = int(
            np.unique(
                labels
            ).size
        )

        if actual_k != k:
            raise RuntimeError(
                f"K={k}: HAC produjo "
                f"{actual_k} clusters."
            )

        silhouette = float(
            silhouette_score(
                x,
                labels,
                metric="euclidean",
            )
        )

        davies_bouldin = float(
            davies_bouldin_score(
                x,
                labels,
            )
        )

        wss = calculate_wss(
            x=x,
            labels=labels,
        )

        sizes = (
            pd.Series(labels)
            .value_counts()
        )

        labels_table[
            f"hac_k{k}"
        ] = labels

        metric_rows.append(
            {
                "k": k,
                "silhouette": (
                    silhouette
                ),
                "davies_bouldin": (
                    davies_bouldin
                ),
                "wss": wss,
                "min_cluster_size": int(
                    sizes.min()
                ),
                "max_cluster_size": int(
                    sizes.max()
                ),
                "singleton_clusters": int(
                    (sizes == 1).sum()
                ),
            }
        )

    metrics = pd.DataFrame(
        metric_rows
    )

    return (
        linkage_matrix,
        labels_table,
        metrics,
        valid_k_values,
    )


# ============================================================
# PRODUCTO ESPACIAL
# ============================================================

def build_spatial_labels(
    labels_table,
    expected_rows,
):
    if not GRID_PATH.exists():
        raise FileNotFoundError(
            GRID_PATH
        )

    grid = gpd.read_file(
        GRID_PATH
    )

    if "pixel_id" not in grid.columns:
        raise RuntimeError(
            "La grilla no contiene pixel_id."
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
        .copy()
    )

    spatial = grid.merge(
        labels_table,
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    spatial = spatial.sort_values(
        "pixel_id"
    ).reset_index(
        drop=True
    )

    if len(spatial) != expected_rows:
        raise RuntimeError(
            "El join espacial HAC no "
            "conservó el dominio PCA."
        )

    invalid = int(
        (
            ~spatial.geometry.is_valid
        ).sum()
    )

    if invalid:
        raise RuntimeError(
            f"Geometrías inválidas: "
            f"{invalid}"
        )

    return spatial


# ============================================================
# FIGURAS
# ============================================================

def save_dendrogram(
    linkage_matrix,
    output_path,
):
    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    dendrogram(
        linkage_matrix,
        no_labels=True,
        ax=ax,
    )

    ax.set_title(
        "HAC-Ward — dendrograma"
    )

    ax.set_xlabel(
        "Celdas"
    )

    ax.set_ylabel(
        "Distancia Ward"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_metric_plot(
    metrics,
    column,
    ylabel,
    title,
    output_path,
):
    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        metrics["k"],
        metrics[column],
        marker="o",
    )

    ax.set_xticks(
        metrics["k"]
    )

    ax.set_xlabel(
        "Número de clusters K"
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_title(
        title
    )

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_cluster_maps(
    spatial,
    maps_dir,
    k_values,
):
    maps_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    generated = []

    for k in k_values:
        column = f"hac_k{k}"

        path = (
            maps_dir
            / f"hac_k{k}.png"
        )

        fig, ax = plt.subplots(
            figsize=(8, 9)
        )

        spatial.plot(
            column=column,
            categorical=True,
            legend=True,
            edgecolor="black",
            linewidth=0.25,
            ax=ax,
        )

        ax.set_title(
            f"HAC-Ward\nK = {k}"
        )

        ax.set_axis_off()

        fig.tight_layout()

        fig.savefig(
            path,
            dpi=220,
            bbox_inches="tight",
        )

        plt.close(fig)

        generated.append(
            path
        )

    return generated


# ============================================================
# REPORTE
# ============================================================

def write_report(
    path,
    run_id,
    source,
    input_qa,
    metrics,
):
    best_silhouette = (
        metrics.loc[
            metrics[
                "silhouette"
            ].idxmax()
        ]
    )

    best_db = (
        metrics.loc[
            metrics[
                "davies_bouldin"
            ].idxmin()
        ]
    )

    lines = [
        "# OE2 - Actividad 2.3",
        "",
        "# HAC-Ward",
        "",
        f"Run: `{run_id}`",
        "",
        "## Fuente",
        "",
        (
            f"- PCA: "
            f"`{source['source_run']}`"
        ),
        (
            f"- Celdas: "
            f"{input_qa['rows']}"
        ),
        (
            f"- Componentes PCA: "
            + ", ".join(
                source[
                    "pc_columns"
                ]
            )
        ),
        (
            "- Varianza PCA retenida: "
            f"{source['variance_retained'] * 100:.2f}%"
        ),
        "",
        "## Método",
        "",
        "- Clustering jerárquico aglomerativo.",
        "- Linkage Ward.",
        "- Distancia euclidiana.",
        "- K no seleccionado en esta actividad.",
        "",
        "## Métricas por K",
        "",
        (
            "| K | Silhouette | "
            "Davies-Bouldin | WSS |"
        ),
        "|---:|---:|---:|---:|",
    ]

    for row in metrics.itertuples(
        index=False
    ):
        lines.append(
            f"| {row.k} "
            f"| {row.silhouette:.4f} "
            f"| {row.davies_bouldin:.4f} "
            f"| {row.wss:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Óptimos individuales",
            "",
            (
                "- Mejor Silhouette: "
                f"K={int(best_silhouette['k'])}, "
                f"{best_silhouette['silhouette']:.4f}."
            ),
            (
                "- Mejor Davies-Bouldin: "
                f"K={int(best_db['k'])}, "
                f"{best_db['davies_bouldin']:.4f}."
            ),
            "",
            (
                "Estos óptimos no constituyen "
                "la selección final de K."
            ),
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
    print("OE2 - ACTIVIDAD 2.3")
    print("HAC-WARD")
    print("========")

    git_info = get_git_info()

    short_commit = (
        git_info["commit"][:7]
        if git_info["commit"]
        else "unknown"
    )

    run_id = (
        f"m0_hac_{short_commit}"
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

    maps_dir = (
        figures_dir
        / "maps"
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

    source = resolve_pca_source()

    print()
    print("FUENTE")
    print("======")

    print(
        f"PCA: "
        f"{source['source_run']}"
    )

    print(
        f"Scores: "
        f"{source['scores_path']}"
    )

    print(
        f"Celdas esperadas: "
        f"{source['expected_rows']}"
    )

    print(
        "PCs: "
        + ", ".join(
            source[
                "pc_columns"
            ]
        )
    )

    print(
        "Varianza retenida: "
        f"{source['variance_retained'] * 100:.2f}%"
    )

    data = load_scores(
        source
    )

    input_qa = validate_input(
        data,
        source,
    )

    print()
    print("QA ENTRADA")
    print("==========")

    for key, value in (
        input_qa.items()
    ):
        print(
            f"{key}: {value}"
        )

    print()
    print("EVALUANDO HAC")
    print("=============")

    (
        linkage_matrix,
        labels_table,
        metrics,
        k_values,
    ) = evaluate_hac(
        data,
        source,
    )

    print()
    print("MÉTRICAS HAC")
    print("============")

    print(
        metrics.to_string(
            index=False
        )
    )

    best_silhouette = (
        metrics.loc[
            metrics[
                "silhouette"
            ].idxmax()
        ]
    )

    best_db = (
        metrics.loc[
            metrics[
                "davies_bouldin"
            ].idxmin()
        ]
    )

    print()
    print("ÓPTIMOS INDIVIDUALES")
    print("====================")

    print(
        "Silhouette: "
        f"K={int(best_silhouette['k'])}, "
        f"{best_silhouette['silhouette']:.6f}"
    )

    print(
        "Davies-Bouldin: "
        f"K={int(best_db['k'])}, "
        f"{best_db['davies_bouldin']:.6f}"
    )

    labels_parquet_path = (
        data_dir
        / "hac_labels.parquet"
    )

    labels_csv_path = (
        data_dir
        / "hac_labels.csv"
    )

    labels_gpkg_path = (
        data_dir
        / "hac_labels.gpkg"
    )

    metrics_path = (
        run_dir
        / "hac_metrics.csv"
    )

    linkage_path = (
        run_dir
        / "linkage_matrix.npy"
    )

    dendrogram_path = (
        figures_dir
        / "dendrogram.png"
    )

    silhouette_path = (
        figures_dir
        / "silhouette_vs_k.png"
    )

    db_path = (
        figures_dir
        / "davies_bouldin_vs_k.png"
    )

    wss_path = (
        figures_dir
        / "wss_vs_k.png"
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

    labels_table.to_parquet(
        labels_parquet_path,
        index=False,
    )

    labels_table.to_csv(
        labels_csv_path,
        index=False,
    )

    metrics.to_csv(
        metrics_path,
        index=False,
    )

    np.save(
        linkage_path,
        linkage_matrix,
    )

    save_dendrogram(
        linkage_matrix,
        dendrogram_path,
    )

    save_metric_plot(
        metrics,
        "silhouette",
        "Silhouette",
        "HAC-Ward — Silhouette",
        silhouette_path,
    )

    save_metric_plot(
        metrics,
        "davies_bouldin",
        "Davies-Bouldin",
        "HAC-Ward — Davies-Bouldin",
        db_path,
    )

    save_metric_plot(
        metrics,
        "wss",
        "Within-cluster sum of squares",
        "HAC-Ward — WSS",
        wss_path,
    )

    print()
    print("GENERANDO PRODUCTO ESPACIAL")
    print("===========================")

    spatial = build_spatial_labels(
        labels_table,
        source["expected_rows"],
    )

    if labels_gpkg_path.exists():
        labels_gpkg_path.unlink()

    spatial.to_file(
        labels_gpkg_path,
        driver="GPKG",
    )

    generated_maps = (
        save_cluster_maps(
            spatial,
            maps_dir,
            k_values,
        )
    )

    print(
        f"Mapas generados: "
        f"{len(generated_maps)}"
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.3",
        "created_utc": (
            datetime.now(UTC).isoformat()
        ),
        "source_run": (
            source["source_run"]
        ),
        "source_file": (
            relative_path(
                source["scores_path"]
            )
        ),
        "method": {
            "algorithm": (
                "Hierarchical "
                "Agglomerative Clustering"
            ),
            "linkage": "ward",
            "metric": "euclidean",
            "pca_components": (
                source[
                    "pc_columns"
                ]
            ),
            "pca_variance_retained": (
                source[
                    "variance_retained"
                ]
            ),
            "k_values": (
                k_values
            ),
            "automatic_k_selection": False,
        },
        "input_qa": (
            input_qa
        ),
        "best_individual_metrics": {
            "silhouette": {
                "k": int(
                    best_silhouette[
                        "k"
                    ]
                ),
                "value": float(
                    best_silhouette[
                        "silhouette"
                    ]
                ),
            },
            "davies_bouldin": {
                "k": int(
                    best_db[
                        "k"
                    ]
                ),
                "value": float(
                    best_db[
                        "davies_bouldin"
                    ]
                ),
            },
        },
        "status": "PASS",
        "git": git_info,
        "labels_parquet": (
            relative_path(
                labels_parquet_path
            )
        ),
        "labels_gpkg": (
            relative_path(
                labels_gpkg_path
            )
        ),
        "metrics_file": (
            relative_path(
                metrics_path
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
        input_qa,
        metrics,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.3",
        "title": "HAC-Ward climático",
        "status": "PASS",
        "git_commit": (
            git_info["commit"]
        ),
        "git_branch": (
            git_info["branch"]
        ),
        "source_run": (
            source["source_run"]
        ),
        "artifacts": {
            "labels_parquet": (
                relative_path(
                    labels_parquet_path
                )
            ),
            "labels_csv": (
                relative_path(
                    labels_csv_path
                )
            ),
            "labels_gpkg": (
                relative_path(
                    labels_gpkg_path
                )
            ),
            "metrics": (
                relative_path(
                    metrics_path
                )
            ),
            "linkage_matrix": (
                relative_path(
                    linkage_path
                )
            ),
            "dendrogram": (
                relative_path(
                    dendrogram_path
                )
            ),
            "silhouette_plot": (
                relative_path(
                    silhouette_path
                )
            ),
            "davies_bouldin_plot": (
                relative_path(
                    db_path
                )
            ),
            "wss_plot": (
                relative_path(
                    wss_path
                )
            ),
            "maps_directory": (
                relative_path(
                    maps_dir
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
    print("RESULTADO")
    print("=========")

    print("Estado: PASS")

    print(
        f"Celdas: "
        f"{len(labels_table)}"
    )

    print(
        f"PCs: "
        f"{len(source['pc_columns'])}"
    )

    print(
        f"K evaluados: "
        f"{len(k_values)}"
    )

    print(
        "K final seleccionado: NO"
    )

    print()
    print("RUN REGISTRADO")
    print("==============")

    print(
        f"Run ID: {run_id}"
    )

    print(
        f"Labels: "
        f"{labels_parquet_path}"
    )

    print(
        f"GeoPackage: "
        f"{labels_gpkg_path}"
    )

    print(
        f"Métricas: "
        f"{metrics_path}"
    )

    print(
        f"Metadata: "
        f"{metadata_path}"
    )

    print(
        f"Reporte: "
        f"{report_path}"
    )


if __name__ == "__main__":
    main()
