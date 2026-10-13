import json
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from libpysal.weights import Rook
from sklearn.metrics import davies_bouldin_score, silhouette_score
from spopt.region import Skater

from zonificacion_maule.era5 import get_git_info

# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

SOURCE_RUN_ID = "m1_pca_2b041d5"

SOURCE_PATH = (
    ROOT
    / "data"
    / "processed"
    / "m1"
    / "act_2_2"
    / SOURCE_RUN_ID
    / "m1_pca_scores.parquet"
)

GRID_PATH = ROOT / "data" / "processed" / "grid_era5.gpkg"

PROCESSED_ROOT = ROOT / "data" / "processed" / "m1" / "act_2_4"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_4"

PC_COLUMNS = [
    "PC1",
    "PC2",
    "PC3",
]

K_VALUES = list(range(2, 11))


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
    return str(path.relative_to(ROOT))


# ============================================================
# CARGA
# ============================================================


def load_spatial_pca():
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"No existe PCA M1: {SOURCE_PATH}")

    if not GRID_PATH.exists():
        raise FileNotFoundError(f"No existe grilla: {GRID_PATH}")

    scores = pd.read_parquet(SOURCE_PATH)

    required = [
        "pixel_id",
        *PC_COLUMNS,
    ]

    missing = set(required) - set(scores.columns)

    if missing:
        raise RuntimeError(f"Faltan columnas PCA: {sorted(missing)}")

    grid = gpd.read_file(GRID_PATH)

    if "pixel_id" not in grid.columns:
        raise RuntimeError("La grilla no contiene pixel_id")

    grid = (
        grid[
            [
                "pixel_id",
                "geometry",
            ]
        ]
        .drop_duplicates(subset="pixel_id")
        .copy()
    )

    spatial = grid.merge(
        scores[
            [
                "pixel_id",
                *PC_COLUMNS,
            ]
        ],
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    spatial = spatial.sort_values("pixel_id").reset_index(drop=True)

    return spatial


def validate_input(spatial):
    values = spatial[PC_COLUMNS]

    qa = {
        "rows": len(spatial),
        "unique_pixels": int(spatial["pixel_id"].nunique()),
        "dimensions": len(PC_COLUMNS),
        "missing_values": int(values.isna().sum().sum()),
        "infinite_values": int(np.isinf(values.to_numpy()).sum()),
        "invalid_geometries": int((~spatial.geometry.is_valid).sum()),
    }

    if qa["rows"] != 300:
        raise RuntimeError(f"Se esperaban 300 celdas; hay {qa['rows']}")

    if qa["unique_pixels"] != 300:
        raise RuntimeError("Se esperaban 300 pixel_id únicos")

    if qa["missing_values"] != 0:
        raise RuntimeError("Hay missing values")

    if qa["infinite_values"] != 0:
        raise RuntimeError("Hay infinitos")

    if qa["invalid_geometries"] != 0:
        raise RuntimeError("Hay geometrías inválidas")

    return qa


# ============================================================
# ROOK
# ============================================================


def build_rook_weights(spatial):
    weights = Rook.from_dataframe(
        spatial,
        use_index=False,
    )

    islands = list(weights.islands)

    components = int(weights.n_components)

    qa = {
        "n": int(weights.n),
        "components": components,
        "islands": len(islands),
        "island_ids": [int(value) for value in islands],
        "min_neighbors": int(
            min(len(neighbors) for neighbors in (weights.neighbors.values()))
        ),
        "max_neighbors": int(
            max(len(neighbors) for neighbors in (weights.neighbors.values()))
        ),
        "mean_neighbors": float(
            np.mean([len(neighbors) for neighbors in (weights.neighbors.values())])
        ),
    }

    if components != 1:
        raise RuntimeError(
            f"El dominio climático Rook no es conexo: {components} componentes"
        )

    if islands:
        raise RuntimeError(f"Se detectaron islas Rook: {islands}")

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

    for cluster in np.unique(labels):
        points = x[labels == cluster]

        centroid = points.mean(axis=0)

        total += float(np.sum((points - centroid) ** 2))

    return total


def count_components_for_cluster(
    nodes,
    neighbors,
):
    nodes = {int(node) for node in nodes}

    components = 0

    while nodes:
        components += 1

        start = next(iter(nodes))

        stack = [start]

        nodes.remove(start)

        while stack:
            current = stack.pop()

            for neighbor in neighbors[current]:
                neighbor = int(neighbor)

                if neighbor in nodes:
                    nodes.remove(neighbor)

                    stack.append(neighbor)

    return components


def spatial_connectivity_qa(
    labels,
    weights,
):
    components_by_cluster = {}

    for cluster in np.unique(labels):
        nodes = np.where(labels == cluster)[0]

        n_components = count_components_for_cluster(
            nodes=nodes,
            neighbors=weights.neighbors,
        )

        components_by_cluster[int(cluster)] = int(n_components)

    fragmentation_excess = int(
        sum(components - 1 for components in (components_by_cluster.values()))
    )

    disconnected_clusters = int(
        sum(components > 1 for components in (components_by_cluster.values()))
    )

    return {
        "components_by_cluster": (components_by_cluster),
        "fragmentation_excess": (fragmentation_excess),
        "disconnected_clusters": (disconnected_clusters),
    }


# ============================================================
# SKATER
# ============================================================


def evaluate_skater(
    spatial,
    weights,
):
    x = spatial[PC_COLUMNS].to_numpy()

    labels_table = spatial[
        [
            "pixel_id",
        ]
    ].copy()

    metrics_rows = []
    connectivity_records = {}

    for k in K_VALUES:
        print(f"SKATER K={k}")

        model = Skater(
            spatial,
            weights,
            attrs_name=PC_COLUMNS,
            n_clusters=k,
            floor=1,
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

        actual_k = int(np.unique(labels).size)

        if actual_k != k:
            raise RuntimeError(f"K={k}: SKATER produjo {actual_k} clusters")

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

        sizes = pd.Series(labels).value_counts().sort_index()

        connectivity = spatial_connectivity_qa(
            labels=labels,
            weights=weights,
        )

        connectivity_records[str(k)] = connectivity

        labels_table[f"skater_k{k}"] = labels

        metrics_rows.append(
            {
                "k": int(k),
                "silhouette": silhouette,
                "davies_bouldin": (davies_bouldin),
                "wss": float(wss),
                "min_cluster_size": int(sizes.min()),
                "max_cluster_size": int(sizes.max()),
                "singleton_clusters": int((sizes == 1).sum()),
                "fragmentation_excess": (connectivity["fragmentation_excess"]),
                "disconnected_clusters": (connectivity["disconnected_clusters"]),
            }
        )

    metrics = pd.DataFrame(metrics_rows)

    return (
        labels_table,
        metrics,
        connectivity_records,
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
    figure, axis = plt.subplots(figsize=(8, 5))

    axis.plot(
        metrics["k"],
        metrics[column],
        marker="o",
    )

    axis.set_xticks(K_VALUES)

    axis.set_xlabel("Número de clusters K")

    axis.set_ylabel(ylabel)

    axis.set_title(title)

    axis.grid(alpha=0.25)

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_maps(
    spatial,
    maps_dir,
):
    maps_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for k in K_VALUES:
        column = f"skater_k{k}"

        path = maps_dir / f"skater_k{k}.png"

        figure, axis = plt.subplots(figsize=(8, 9))

        spatial.plot(
            column=column,
            categorical=True,
            legend=True,
            edgecolor="black",
            linewidth=0.25,
            ax=axis,
        )

        axis.set_title(f"SKATER M1 clima + topografía\nK = {k}")

        axis.set_axis_off()

        figure.tight_layout()

        figure.savefig(
            path,
            dpi=220,
            bbox_inches="tight",
        )

        plt.close(figure)


# ============================================================
# REPORTE
# ============================================================


def write_report(
    path,
    run_id,
    git_info,
    input_qa,
    rook_qa,
    metrics,
):
    best_silhouette = metrics.loc[metrics["silhouette"].idxmax()]

    best_db = metrics.loc[metrics["davies_bouldin"].idxmin()]

    lines = [
        "# OE2 - Actividad 2.4",
        "",
        "# SKATER sobre M1 clima + topografía",
        "",
        f"Run: `{run_id}`",
        "",
        "## Fuente",
        "",
        f"- PCA: `{SOURCE_RUN_ID}`",
        "- 300 celdas del escenario M1.",
        "- Espacio: PC1, PC2 y PC3.",
        "- Varianza PCA retenida: 93.70%.",
        "",
        "## Configuración",
        "",
        "- Método: SKATER.",
        "- Contigüidad: Rook.",
        "- K explorado: 2 a 10.",
        "- Variables de clustering: PC1-PC3.",
        "",
        "## Grafo Rook",
        "",
        f"- Nodos: {rook_qa['n']}",
        f"- Componentes: {rook_qa['components']}",
        f"- Islas: {rook_qa['islands']}",
        (f"- Vecinos promedio: {rook_qa['mean_neighbors']:.2f}"),
        "",
        "## Métricas",
        "",
        ("| K | Silhouette | Davies-Bouldin | WSS | Min | Max | Singletons | F |"),
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in metrics.itertuples(index=False):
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
                "Para cada K se verifica la conectividad "
                "del subgrafo Rook inducido por cada cluster."
            ),
            "",
            (
                "`fragmentation_excess = 0` indica que todos "
                "los clusters poseen un único componente "
                "espacial conectado."
            ),
            "",
            "## Selección de K",
            "",
            (
                "No se selecciona automáticamente un K final "
                "en esta actividad. La decisión se realizará "
                "en A2.5 integrando métricas internas, "
                "tamaños, coherencia espacial, mapas e "
                "interpretación climática y topográfica."
            ),
            "",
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
    print("OE2 - ACTIVIDAD 2.4")
    print("SKATER M1 CLIMA + TOPOGRAFÍA")
    print("===================")

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"m1_skater_{short_commit}"

    data_dir = PROCESSED_ROOT / run_id

    run_dir = RUNS_ROOT / run_id

    figures_dir = run_dir / "figures"

    maps_dir = figures_dir / "maps"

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

    print()
    print(f"Run ID: {run_id}")
    print(f"Commit: {git_info['commit']}")
    print(f"Branch: {git_info['branch']}")

    spatial = load_spatial_pca()

    input_qa = validate_input(spatial)

    print()
    print("QA ENTRADA")
    print("==========")

    for key, value in input_qa.items():
        print(f"{key}: {value}")

    print()
    print("CONSTRUYENDO GRAFO ROOK")
    print("=======================")

    (
        weights,
        rook_qa,
    ) = build_rook_weights(spatial)

    for key, value in rook_qa.items():
        print(f"{key}: {value}")

    print()
    print("EVALUANDO K = 2..10")
    print("===================")

    (
        labels_table,
        metrics,
        connectivity_records,
    ) = evaluate_skater(
        spatial=spatial,
        weights=weights,
    )

    print()
    print("MÉTRICAS SKATER")
    print("===============")

    print(metrics.to_string(index=False))

    best_silhouette = metrics.loc[metrics["silhouette"].idxmax()]

    best_db = metrics.loc[metrics["davies_bouldin"].idxmin()]

    print()
    print("ÓPTIMOS INDIVIDUALES")
    print("====================")

    print(
        "Mejor Silhouette: "
        f"K={int(best_silhouette['k'])}, "
        f"{best_silhouette['silhouette']:.6f}"
    )

    print(
        f"Mejor Davies-Bouldin: K={int(best_db['k'])}, {best_db['davies_bouldin']:.6f}"
    )

    # Añadir labels al GeoDataFrame
    for k in K_VALUES:
        spatial[f"skater_k{k}"] = labels_table[f"skater_k{k}"].to_numpy()

    labels_parquet = data_dir / "skater_labels.parquet"

    labels_csv = data_dir / "skater_labels.csv"

    labels_gpkg = data_dir / "skater_labels.gpkg"

    metrics_path = run_dir / "skater_metrics.csv"

    connectivity_path = run_dir / "connectivity_qa.json"

    silhouette_path = figures_dir / "silhouette_vs_k.png"

    db_path = figures_dir / "davies_bouldin_vs_k.png"

    wss_path = figures_dir / "wss_vs_k.png"

    metadata_path = run_dir / "metadata.json"

    manifest_path = run_dir / "manifest.json"

    report_path = run_dir / "report.md"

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
        "SKATER M1 - Silhouette",
        silhouette_path,
    )

    save_metric_plot(
        metrics,
        "davies_bouldin",
        "Davies-Bouldin",
        "SKATER M1 - Davies-Bouldin",
        db_path,
    )

    save_metric_plot(
        metrics,
        "wss",
        "Within-cluster sum of squares",
        "SKATER M1 - WSS",
        wss_path,
    )

    save_maps(
        spatial=spatial,
        maps_dir=maps_dir,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.4",
        "created_utc": (datetime.now(UTC).isoformat()),
        "source_run": (SOURCE_RUN_ID),
        "source_file": (relative_path(SOURCE_PATH)),
        "method": {
            "algorithm": "SKATER",
            "weights": "Rook",
            "features": PC_COLUMNS,
            "k_values": K_VALUES,
            "automatic_k_selection": False,
        },
        "input_qa": input_qa,
        "rook_qa": rook_qa,
        "best_individual_metrics": {
            "silhouette": {
                "k": int(best_silhouette["k"]),
                "value": float(best_silhouette["silhouette"]),
            },
            "davies_bouldin": {
                "k": int(best_db["k"]),
                "value": float(best_db["davies_bouldin"]),
            },
        },
        "status": "PASS",
        "git": git_info,
    }

    write_json(
        metadata_path,
        metadata,
    )

    write_report(
        path=report_path,
        run_id=run_id,
        git_info=git_info,
        input_qa=input_qa,
        rook_qa=rook_qa,
        metrics=metrics,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.4",
        "title": "SKATER M1 clima + topografía",
        "status": "PASS",
        "git_commit": (git_info["commit"]),
        "git_branch": (git_info["branch"]),
        "source_run": (SOURCE_RUN_ID),
        "artifacts": {
            "labels_parquet": (relative_path(labels_parquet)),
            "labels_csv": (relative_path(labels_csv)),
            "labels_gpkg": (relative_path(labels_gpkg)),
            "metrics": (relative_path(metrics_path)),
            "connectivity_qa": (relative_path(connectivity_path)),
            "maps": (relative_path(maps_dir)),
            "metadata": (relative_path(metadata_path)),
            "report": (relative_path(report_path)),
        },
    }

    write_json(
        manifest_path,
        manifest,
    )

    print()
    print("QA FINAL SKATER")
    print("===============")

    print(f"Celdas: {len(spatial)}")

    print(f"K evaluados: {len(K_VALUES)}")

    print(f"Máximo fragmentation_excess: {int(metrics['fragmentation_excess'].max())}")

    print()
    print("RESULTADO")
    print("=========")
    print("Estado: PASS")
    print("K final seleccionado: NO")

    print()
    print("RUN REGISTRADO")
    print("==============")
    print(f"Run ID: {run_id}")
    print(f"Labels: {labels_parquet}")
    print(f"GeoPackage: {labels_gpkg}")
    print(f"Métricas: {metrics_path}")
    print(f"Mapas: {maps_dir}")
    print(f"Metadata: {metadata_path}")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
