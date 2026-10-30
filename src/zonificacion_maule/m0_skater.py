import json
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from libpysal.weights import Rook

from sklearn.metrics import (
    davies_bouldin_score,
    silhouette_score,
)

from spopt.region import Skater

from zonificacion_maule.config import (
    CLUSTER_K_VALUES,
    SKATER_FLOOR,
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

# Ruta canónica del producto espacial de Act. 1.1.
# No contiene run id, cardinalidad ni supuestos del dominio climático.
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
    / "act_2_4"
)

RUNS_ROOT = (
    ROOT
    / "outputs"
    / "runs"
    / "oe2"
    / "act_2_4"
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
        metadata["pca_qa"][
            "rows"
        ]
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
# CARGA ESPACIAL + PCA
# ============================================================

def load_spatial_pca(source):
    if not GRID_PATH.exists():
        raise FileNotFoundError(
            GRID_PATH
        )

    scores = pd.read_parquet(
        source["scores_path"]
    )

    pc_columns = (
        source["pc_columns"]
    )

    required = {
        "pixel_id",
        *pc_columns,
    }

    missing = (
        required
        - set(scores.columns)
    )

    if missing:
        raise RuntimeError(
            "Faltan columnas PCA: "
            f"{sorted(missing)}"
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
        scores[
            [
                "pixel_id",
                *pc_columns,
            ]
        ],
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    spatial = (
        spatial
        .sort_values("pixel_id")
        .reset_index(drop=True)
    )

    return spatial


def validate_input(
    spatial,
    source,
):
    pc_columns = (
        source["pc_columns"]
    )

    expected_rows = (
        source["expected_rows"]
    )

    values = spatial[
        pc_columns
    ]

    qa = {
        "rows": int(
            len(spatial)
        ),
        "unique_pixels": int(
            spatial[
                "pixel_id"
            ].nunique()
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
            spatial[
                "pixel_id"
            ].duplicated().sum()
        ),
        "invalid_geometries": int(
            (
                ~spatial.geometry.is_valid
            ).sum()
        ),
    }

    if qa["rows"] != expected_rows:
        raise RuntimeError(
            "El join espacial SKATER no "
            "conservó el dominio PCA."
        )

    if (
        qa["unique_pixels"]
        != expected_rows
    ):
        raise RuntimeError(
            "SKATER no conserva todos "
            "los pixel_id del PCA."
        )

    if qa["missing_values"]:
        raise RuntimeError(
            "Hay missing values."
        )

    if qa["infinite_values"]:
        raise RuntimeError(
            "Hay infinitos."
        )

    if qa["duplicated_pixels"]:
        raise RuntimeError(
            "Hay pixel_id duplicados."
        )

    if qa["invalid_geometries"]:
        raise RuntimeError(
            "Hay geometrías inválidas."
        )

    return qa


# ============================================================
# GRAFO ROOK
# ============================================================

def build_rook_weights(
    spatial,
    expected_rows,
):
    weights = Rook.from_dataframe(
        spatial,
        use_index=False,
    )

    islands = list(
        weights.islands
    )

    components = int(
        weights.n_components
    )

    neighbor_counts = [
        len(neighbors)
        for neighbors in (
            weights.neighbors.values()
        )
    ]

    qa = {
        "n": int(weights.n),
        "components": components,
        "islands": int(
            len(islands)
        ),
        "island_ids": [
            int(value)
            for value in islands
        ],
        "min_neighbors": int(
            min(neighbor_counts)
        ),
        "max_neighbors": int(
            max(neighbor_counts)
        ),
        "mean_neighbors": float(
            np.mean(
                neighbor_counts
            )
        ),
    }

    if qa["n"] != expected_rows:
        raise RuntimeError(
            "El grafo Rook no contiene "
            "todas las celdas PCA."
        )

    if components != 1:
        raise RuntimeError(
            "El dominio climático Rook "
            f"no es conexo: "
            f"{components} componentes."
        )

    if islands:
        raise RuntimeError(
            "Se detectaron islas Rook: "
            f"{islands}"
        )

    return (
        weights,
        qa,
    )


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


def count_components_for_cluster(
    nodes,
    neighbors,
):
    remaining = {
        int(node)
        for node in nodes
    }

    components = 0

    while remaining:
        components += 1

        start = next(
            iter(remaining)
        )

        stack = [start]

        remaining.remove(
            start
        )

        while stack:
            current = (
                stack.pop()
            )

            for neighbor in (
                neighbors[current]
            ):
                neighbor = int(
                    neighbor
                )

                if neighbor in remaining:
                    remaining.remove(
                        neighbor
                    )

                    stack.append(
                        neighbor
                    )

    return components


def spatial_connectivity_qa(
    labels,
    weights,
):
    components_by_cluster = {}

    for cluster in np.unique(
        labels
    ):
        nodes = np.where(
            labels == cluster
        )[0]

        n_components = (
            count_components_for_cluster(
                nodes=nodes,
                neighbors=(
                    weights.neighbors
                ),
            )
        )

        components_by_cluster[
            int(cluster)
        ] = int(
            n_components
        )

    fragmentation_excess = int(
        sum(
            components - 1
            for components in (
                components_by_cluster
                .values()
            )
        )
    )

    disconnected_clusters = int(
        sum(
            components > 1
            for components in (
                components_by_cluster
                .values()
            )
        )
    )

    return {
        "components_by_cluster": (
            components_by_cluster
        ),
        "fragmentation_excess": (
            fragmentation_excess
        ),
        "disconnected_clusters": (
            disconnected_clusters
        ),
    }


# ============================================================
# SKATER
# ============================================================

def evaluate_skater(
    spatial,
    weights,
    source,
):
    pc_columns = (
        source["pc_columns"]
    )

    x = spatial[
        pc_columns
    ].to_numpy()

    labels_table = spatial[
        ["pixel_id"]
    ].copy()

    metrics_rows = []

    connectivity_records = {}

    valid_k_values = [
        int(k)
        for k in CLUSTER_K_VALUES
        if 1 < int(k) < len(spatial)
    ]

    if not valid_k_values:
        raise RuntimeError(
            "No existen valores K válidos."
        )

    for k in valid_k_values:
        print(
            f"SKATER K={k}"
        )

        model = Skater(
            spatial,
            weights,
            attrs_name=pc_columns,
            n_clusters=k,
            floor=SKATER_FLOOR,
            trace=False,
        )

        model.solve()

        labels = (
            np.asarray(
                model.labels_,
                dtype=int,
            )
            + 1
        )

        actual_k = int(
            np.unique(
                labels
            ).size
        )

        if actual_k != k:
            raise RuntimeError(
                f"K={k}: SKATER produjo "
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
            .sort_index()
        )

        connectivity = (
            spatial_connectivity_qa(
                labels=labels,
                weights=weights,
            )
        )

        if (
            connectivity[
                "disconnected_clusters"
            ]
            != 0
        ):
            raise RuntimeError(
                f"K={k}: SKATER produjo "
                "clusters espacialmente "
                "desconectados."
            )

        connectivity_records[
            str(k)
        ] = connectivity

        labels_table[
            f"skater_k{k}"
        ] = labels

        metrics_rows.append(
            {
                "k": k,
                "silhouette": (
                    silhouette
                ),
                "davies_bouldin": (
                    davies_bouldin
                ),
                "wss": float(wss),
                "min_cluster_size": int(
                    sizes.min()
                ),
                "max_cluster_size": int(
                    sizes.max()
                ),
                "singleton_clusters": int(
                    (sizes == 1).sum()
                ),
                "fragmentation_excess": int(
                    connectivity[
                        "fragmentation_excess"
                    ]
                ),
                "disconnected_clusters": int(
                    connectivity[
                        "disconnected_clusters"
                    ]
                ),
            }
        )

    metrics = pd.DataFrame(
        metrics_rows
    )

    return (
        labels_table,
        metrics,
        connectivity_records,
        valid_k_values,
    )


# ============================================================
# FIGURAS
# ============================================================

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


def save_maps(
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
        column = (
            f"skater_k{k}"
        )

        path = (
            maps_dir
            / f"skater_k{k}.png"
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
            f"SKATER\nK = {k}"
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
    rook_qa,
    metrics,
    k_values,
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
        "# OE2 - Actividad 2.4",
        "",
        "# SKATER",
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
            "- Componentes PCA: "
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
        "## Configuración",
        "",
        "- Método: SKATER.",
        "- Contigüidad: Rook.",
        (
            f"- Floor: {SKATER_FLOOR}."
        ),
        (
            "- K evaluados: "
            + ", ".join(
                str(k)
                for k in k_values
            )
            + "."
        ),
        "- K final no se selecciona en esta actividad.",
        "",
        "## Grafo Rook",
        "",
        (
            f"- Nodos: "
            f"{rook_qa['n']}"
        ),
        (
            f"- Componentes: "
            f"{rook_qa['components']}"
        ),
        (
            f"- Islas: "
            f"{rook_qa['islands']}"
        ),
        (
            "- Vecinos promedio: "
            f"{rook_qa['mean_neighbors']:.2f}"
        ),
        "",
        "## Métricas",
        "",
        (
            "| K | Silhouette | "
            "Davies-Bouldin | WSS | "
            "Min | Max | Singletons | F |"
        ),
        (
            "|---:|---:|---:|---:|"
            "---:|---:|---:|---:|"
        ),
    ]

    for row in metrics.itertuples(
        index=False
    ):
        lines.append(
            f"| {row.k} "
            f"| {row.silhouette:.4f} "
            f"| {row.davies_bouldin:.4f} "
            f"| {row.wss:.4f} "
            f"| {row.min_cluster_size} "
            f"| {row.max_cluster_size} "
            f"| {row.singleton_clusters} "
            f"| {row.fragmentation_excess} |"
        )

    lines.extend(
        [
            "",
            "## Óptimos individuales",
            "",
            (
                "- Mayor Silhouette: "
                f"K={int(best_silhouette['k'])}, "
                f"{best_silhouette['silhouette']:.4f}."
            ),
            (
                "- Menor Davies-Bouldin: "
                f"K={int(best_db['k'])}, "
                f"{best_db['davies_bouldin']:.4f}."
            ),
            "",
            "## Coherencia espacial",
            "",
            (
                "Cada cluster fue verificado sobre "
                "el subgrafo Rook inducido por sus "
                "celdas."
            ),
            (
                "`fragmentation_excess = 0` "
                "indica un único componente "
                "espacial por cluster."
            ),
            "",
            "## Selección de K",
            "",
            (
                "No se selecciona K final aquí. "
                "La decisión se realiza en la "
                "Actividad 2.5 integrando HAC, "
                "SKATER, métricas internas, "
                "coherencia espacial y tamaños."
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
    print("OE2 - ACTIVIDAD 2.4")
    print("SKATER")
    print("======")

    git_info = get_git_info()

    short_commit = (
        git_info["commit"][:7]
        if git_info["commit"]
        else "unknown"
    )

    run_id = (
        f"m0_skater_{short_commit}"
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

    spatial = load_spatial_pca(
        source
    )

    input_qa = validate_input(
        spatial,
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
    print("CONSTRUYENDO GRAFO ROOK")
    print("=======================")

    (
        weights,
        rook_qa,
    ) = build_rook_weights(
        spatial,
        source["expected_rows"],
    )

    for key, value in (
        rook_qa.items()
    ):
        print(
            f"{key}: {value}"
        )

    print()
    print("EVALUANDO SKATER")
    print("================")

    (
        labels_table,
        metrics,
        connectivity_records,
        k_values,
    ) = evaluate_skater(
        spatial=spatial,
        weights=weights,
        source=source,
    )

    print()
    print("MÉTRICAS SKATER")
    print("===============")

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

    for k in k_values:
        spatial[
            f"skater_k{k}"
        ] = labels_table[
            f"skater_k{k}"
        ].to_numpy()

    labels_parquet = (
        data_dir
        / "skater_labels.parquet"
    )

    labels_csv = (
        data_dir
        / "skater_labels.csv"
    )

    labels_gpkg = (
        data_dir
        / "skater_labels.gpkg"
    )

    metrics_path = (
        run_dir
        / "skater_metrics.csv"
    )

    connectivity_path = (
        run_dir
        / "connectivity_qa.json"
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
        labels_parquet,
        index=False,
    )

    labels_table.to_csv(
        labels_csv,
        index=False,
    )

    if labels_gpkg.exists():
        labels_gpkg.unlink()

    spatial.to_file(
        labels_gpkg,
        driver="GPKG",
    )

    metrics.to_csv(
        metrics_path,
        index=False,
    )

    write_json(
        connectivity_path,
        connectivity_records,
    )

    save_metric_plot(
        metrics,
        "silhouette",
        "Silhouette",
        "SKATER — Silhouette",
        silhouette_path,
    )

    save_metric_plot(
        metrics,
        "davies_bouldin",
        "Davies-Bouldin",
        "SKATER — Davies-Bouldin",
        db_path,
    )

    save_metric_plot(
        metrics,
        "wss",
        "Within-cluster sum of squares",
        "SKATER — WSS",
        wss_path,
    )

    generated_maps = save_maps(
        spatial,
        maps_dir,
        k_values,
    )

    print()
    print(
        f"Mapas generados: "
        f"{len(generated_maps)}"
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.4",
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
            "algorithm": "SKATER",
            "weights": "Rook",
            "features": (
                source["pc_columns"]
            ),
            "pca_variance_retained": (
                source[
                    "variance_retained"
                ]
            ),
            "floor": SKATER_FLOOR,
            "k_values": k_values,
            "automatic_k_selection": False,
        },
        "input_qa": input_qa,
        "rook_qa": rook_qa,
        "connectivity_qa": {
            "max_fragmentation_excess": int(
                metrics[
                    "fragmentation_excess"
                ].max()
            ),
            "max_disconnected_clusters": int(
                metrics[
                    "disconnected_clusters"
                ].max()
            ),
        },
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
                    best_db["k"]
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
                labels_parquet
            )
        ),
        "labels_gpkg": (
            relative_path(
                labels_gpkg
            )
        ),
        "metrics_file": (
            relative_path(
                metrics_path
            )
        ),
        "connectivity_file": (
            relative_path(
                connectivity_path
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
        rook_qa,
        metrics,
        k_values,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.4",
        "title": "SKATER climático",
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
            "metrics": (
                relative_path(
                    metrics_path
                )
            ),
            "connectivity_qa": (
                relative_path(
                    connectivity_path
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
    print("QA FINAL SKATER")
    print("===============")

    print(
        f"Celdas: "
        f"{len(spatial)}"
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
        "Máximo fragmentation_excess: "
        f"{int(metrics['fragmentation_excess'].max())}"
    )

    print(
        "Máximo disconnected_clusters: "
        f"{int(metrics['disconnected_clusters'].max())}"
    )

    print()
    print("RESULTADO")
    print("=========")

    print("Estado: PASS")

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
        f"{labels_parquet}"
    )

    print(
        f"GeoPackage: "
        f"{labels_gpkg}"
    )

    print(
        f"Métricas: "
        f"{metrics_path}"
    )

    print(
        f"Conectividad: "
        f"{connectivity_path}"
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
