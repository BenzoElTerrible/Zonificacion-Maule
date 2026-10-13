import json
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from sklearn.metrics import davies_bouldin_score, silhouette_score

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

PROCESSED_ROOT = ROOT / "data" / "processed" / "m1" / "act_2_3"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_3"

PC_COLUMNS = [
    "PC1",
    "PC2",
    "PC3",
]

K_VALUES = list(
    range(
        2,
        11,
    )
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
    return str(path.relative_to(ROOT))


# ============================================================
# CARGA Y QA
# ============================================================


def load_pca_scores():
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"No existe el dataset PCA esperado: {SOURCE_PATH}")

    print()
    print("CARGANDO SCORES PCA")
    print("===================")
    print(SOURCE_PATH)

    data = pd.read_parquet(SOURCE_PATH)

    required = [
        "pixel_id",
        "longitude",
        "latitude",
        *PC_COLUMNS,
    ]

    missing = set(required) - set(data.columns)

    if missing:
        raise RuntimeError(f"Faltan columnas requeridas: {sorted(missing)}")

    return data


def validate_input(data):
    values = data[PC_COLUMNS]

    qa = {
        "rows": len(data),
        "unique_pixels": int(data["pixel_id"].nunique()),
        "dimensions": len(PC_COLUMNS),
        "missing_values": int(values.isna().sum().sum()),
        "infinite_values": int(np.isinf(values.to_numpy()).sum()),
        "duplicated_pixels": int(data["pixel_id"].duplicated().sum()),
    }

    if qa["rows"] != 300:
        raise RuntimeError("Se esperaban 300 celdas")

    if qa["unique_pixels"] != 300:
        raise RuntimeError("Se esperaban 300 pixel_id únicos")

    if qa["missing_values"] != 0:
        raise RuntimeError("Existen valores faltantes")

    if qa["infinite_values"] != 0:
        raise RuntimeError("Existen valores infinitos")

    if qa["duplicated_pixels"] != 0:
        raise RuntimeError("Existen pixel_id duplicados")

    return qa


# ============================================================
# HAC-WARD
# ============================================================


def fit_hac(data):
    x = data[PC_COLUMNS].to_numpy()

    linkage_matrix = linkage(
        x,
        method="ward",
        metric="euclidean",
        optimal_ordering=True,
    )

    return (
        x,
        linkage_matrix,
    )


def calculate_wss(
    x,
    labels,
):
    wss = 0.0

    for cluster in np.unique(labels):
        cluster_points = x[labels == cluster]

        centroid = cluster_points.mean(axis=0)

        differences = cluster_points - centroid

        wss += float(np.sum(differences**2))

    return wss


def evaluate_partitions(
    data,
    x,
    linkage_matrix,
):
    labels_table = data[
        [
            "pixel_id",
            "longitude",
            "latitude",
        ]
    ].copy()

    rows = []

    for k in K_VALUES:
        labels_zero_based = cut_tree(
            linkage_matrix,
            n_clusters=k,
        ).reshape(-1)

        labels = labels_zero_based + 1

        unique_clusters = np.unique(labels)

        actual_k = len(unique_clusters)

        if actual_k != k:
            raise RuntimeError(f"Número inesperado de clusters para K={k}: {actual_k}")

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

        cluster_sizes = pd.Series(labels).value_counts().sort_index()

        min_cluster_size = int(cluster_sizes.min())

        max_cluster_size = int(cluster_sizes.max())

        singleton_clusters = int((cluster_sizes == 1).sum())

        labels_table[f"hac_k{k}"] = labels

        rows.append(
            {
                "k": int(k),
                "silhouette": (silhouette),
                "davies_bouldin": (davies_bouldin),
                "wss": float(wss),
                "min_cluster_size": (min_cluster_size),
                "max_cluster_size": (max_cluster_size),
                "singleton_clusters": (singleton_clusters),
            }
        )

    metrics = pd.DataFrame(rows)

    return (
        labels_table,
        metrics,
    )


# ============================================================
# LINKAGE COMO TABLA
# ============================================================


def build_linkage_table(
    linkage_matrix,
):
    return pd.DataFrame(
        linkage_matrix,
        columns=[
            "child_1",
            "child_2",
            "distance",
            "sample_count",
        ],
    )


# ============================================================
# FIGURAS
# ============================================================


def save_dendrogram(
    linkage_matrix,
    output_path,
):
    figure, axis = plt.subplots(figsize=(14, 7))

    dendrogram(
        linkage_matrix,
        no_labels=True,
        ax=axis,
    )

    axis.set_title("HAC-Ward - M1 clima + topografía")

    axis.set_xlabel("Celdas ERA5-Land")

    axis.set_ylabel("Distancia Ward")

    axis.grid(
        axis="y",
        alpha=0.2,
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(figure)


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


# ============================================================
# MAPAS
# ============================================================


def build_spatial_labels(
    labels_table,
):
    if not GRID_PATH.exists():
        raise FileNotFoundError(f"No existe la grilla espacial: {GRID_PATH}")

    grid = gpd.read_file(GRID_PATH)

    if "pixel_id" not in grid.columns:
        raise RuntimeError("grid_era5.gpkg no contiene pixel_id")

    grid = grid.drop_duplicates(
        subset=[
            "pixel_id",
        ]
    )

    label_columns = [
        "pixel_id",
        *[f"hac_k{k}" for k in K_VALUES],
    ]

    spatial = grid.merge(
        labels_table[label_columns],
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    if len(spatial) != 300:
        raise RuntimeError(
            f"El join espacial HAC no produjo 300 celdas. Obtenidas={len(spatial)}"
        )

    return spatial


def save_cluster_maps(
    spatial,
    maps_dir,
):
    maps_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    generated = []

    for k in K_VALUES:
        column = f"hac_k{k}"

        path = maps_dir / f"hac_k{k}.png"

        figure, axis = plt.subplots(figsize=(8, 9))

        spatial.plot(
            column=column,
            categorical=True,
            legend=True,
            edgecolor="black",
            linewidth=0.25,
            ax=axis,
        )

        axis.set_title(f"HAC-Ward M1 clima + topografía\nK = {k}")

        axis.set_axis_off()

        figure.tight_layout()

        figure.savefig(
            path,
            dpi=220,
            bbox_inches="tight",
        )

        plt.close(figure)

        generated.append(path)

    return generated


# ============================================================
# REPORTE
# ============================================================


def write_report(
    path,
    run_id,
    git_info,
    input_qa,
    metrics,
):
    best_silhouette_row = metrics.loc[metrics["silhouette"].idxmax()]

    best_db_row = metrics.loc[metrics["davies_bouldin"].idxmin()]

    lines = [
        "# OE2 - Actividad 2.3",
        "",
        "# HAC-Ward sobre M1 clima + topografía",
        "",
        f"Run: `{run_id}`",
        "",
        "## Fuente",
        "",
        f"- Run PCA: `{SOURCE_RUN_ID}`",
        "- Escenario: M1 clima + topografía.",
        "- Celdas: 300.",
        "- Espacio de clustering: PC1, PC2 y PC3.",
        "- Varianza PCA retenida: 93.70%.",
        "",
        "## Configuración",
        "",
        "- Método: Hierarchical Agglomerative Clustering.",
        "- Linkage: Ward.",
        "- Distancia: Euclidiana.",
        "- K explorado: 2 a 10.",
        (
            "- Se construye una única jerarquía HAC y "
            "posteriormente se corta para cada K."
        ),
        "",
        "## Importante",
        "",
        (
            "Los scores PCA no se reestandarizan. "
            "De esta manera se conserva la geometría "
            "del espacio PCA retenido y la contribución "
            "relativa de cada componente."
        ),
        "",
        "## QA entrada",
        "",
        f"- Filas: {input_qa['rows']}",
        (f"- Pixel ID únicos: {input_qa['unique_pixels']}"),
        (f"- Dimensiones PCA: {input_qa['dimensions']}"),
        (f"- Missing values: {input_qa['missing_values']}"),
        "",
        "## Métricas K=2..10",
        "",
        (
            "| K | Silhouette | Davies-Bouldin | "
            "WSS | Min cluster | Max cluster | Singletons |"
        ),
        ("|---:|---:|---:|---:|---:|---:|---:|"),
    ]

    for row in metrics.itertuples(index=False):
        lines.append(
            f"| {row.k} "
            f"| {row.silhouette:.4f} "
            f"| {row.davies_bouldin:.4f} "
            f"| {row.wss:.4f} "
            f"| {row.min_cluster_size} "
            f"| {row.max_cluster_size} "
            f"| {row.singleton_clusters} |"
        )

    lines.extend(
        [
            "",
            "## Óptimos individuales",
            "",
            (
                "- Mayor Silhouette: "
                f"K={int(best_silhouette_row['k'])} "
                f"({best_silhouette_row['silhouette']:.4f})."
            ),
            (
                "- Menor Davies-Bouldin: "
                f"K={int(best_db_row['k'])} "
                f"({best_db_row['davies_bouldin']:.4f})."
            ),
            "",
            "## Selección de K",
            "",
            ("En esta actividad NO se fija automáticamente un K final."),
            "",
            (
                "La selección debe integrar las métricas "
                "internas, el comportamiento de WSS, "
                "la distribución de tamaños, los mapas, "
                "la coherencia espacial y la interpretación "
                "climática. Posteriormente se contrastará "
                "también con SKATER."
            ),
            "",
            "## Nota espacial",
            "",
            (
                "HAC-Ward no incorpora restricciones "
                "de contigüidad espacial. Por lo tanto, "
                "un mismo cluster puede aparecer en varios "
                "componentes espaciales separados. Esto no "
                "constituye por sí solo un error, sino una "
                "propiedad relevante para la comparación "
                "posterior con SKATER."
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
    print("OE2 - ACTIVIDAD 2.3")
    print("HAC-WARD M1 CLIMA + TOPOGRAFÍA")
    print("=====================")

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"m1_hac_{short_commit}"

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

    data = load_pca_scores()

    input_qa = validate_input(data)

    print()
    print("QA ENTRADA")
    print("==========")

    for key, value in input_qa.items():
        print(f"{key}: {value}")

    print()
    print("CONSTRUYENDO JERARQUÍA WARD")
    print("===========================")

    (
        x,
        linkage_matrix,
    ) = fit_hac(data)

    print(f"Fusiones jerárquicas: {len(linkage_matrix)}")

    print()
    print("EVALUANDO K = 2..10")
    print("===================")

    (
        labels_table,
        metrics,
    ) = evaluate_partitions(
        data=data,
        x=x,
        linkage_matrix=(linkage_matrix),
    )

    print()
    print("MÉTRICAS HAC")
    print("============")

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

    # --------------------------------------------------------
    # Rutas
    # --------------------------------------------------------

    labels_parquet_path = data_dir / "hac_labels.parquet"

    labels_csv_path = data_dir / "hac_labels.csv"

    labels_gpkg_path = data_dir / "hac_labels.gpkg"

    metrics_path = run_dir / "hac_metrics.csv"

    linkage_path = run_dir / "linkage_matrix.csv"

    dendrogram_path = figures_dir / "dendrogram.png"

    silhouette_path = figures_dir / "silhouette_vs_k.png"

    db_path = figures_dir / "davies_bouldin_vs_k.png"

    wss_path = figures_dir / "wss_vs_k.png"

    metadata_path = run_dir / "metadata.json"

    manifest_path = run_dir / "manifest.json"

    report_path = run_dir / "report.md"

    # --------------------------------------------------------
    # Guardar tablas
    # --------------------------------------------------------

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

    linkage_table = build_linkage_table(linkage_matrix)

    linkage_table.to_csv(
        linkage_path,
        index=False,
    )

    # --------------------------------------------------------
    # Figuras
    # --------------------------------------------------------

    save_dendrogram(
        linkage_matrix=(linkage_matrix),
        output_path=(dendrogram_path),
    )

    save_metric_plot(
        metrics=metrics,
        column="silhouette",
        ylabel="Silhouette",
        title=("HAC-Ward M1 - Silhouette"),
        output_path=(silhouette_path),
    )

    save_metric_plot(
        metrics=metrics,
        column="davies_bouldin",
        ylabel="Davies-Bouldin",
        title=("HAC-Ward M1 - Davies-Bouldin"),
        output_path=(db_path),
    )

    save_metric_plot(
        metrics=metrics,
        column="wss",
        ylabel=("Within-cluster sum of squares"),
        title=("HAC-Ward M1 - WSS"),
        output_path=(wss_path),
    )

    # --------------------------------------------------------
    # Producto espacial
    # --------------------------------------------------------

    print()
    print("GENERANDO PRODUCTO ESPACIAL")
    print("===========================")

    spatial = build_spatial_labels(labels_table)

    if labels_gpkg_path.exists():
        labels_gpkg_path.unlink()

    spatial.to_file(
        labels_gpkg_path,
        driver="GPKG",
    )

    generated_maps = save_cluster_maps(
        spatial=spatial,
        maps_dir=maps_dir,
    )

    print(f"Mapas generados: {len(generated_maps)}")

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.3",
        "experiment": ("HAC-Ward on retained M1 PCA scores"),
        "created_utc": (datetime.now(UTC).isoformat()),
        "source_run": (SOURCE_RUN_ID),
        "source_file": (relative_path(SOURCE_PATH)),
        "method": {
            "algorithm": ("Hierarchical Agglomerative Clustering"),
            "linkage": "ward",
            "metric": "euclidean",
            "pca_components": (PC_COLUMNS),
            "pca_variance_retained": (0.9370054742921898),
            "k_values": (K_VALUES),
            "automatic_k_selection": (False),
        },
        "input_qa": (input_qa),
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

    # --------------------------------------------------------
    # Reporte
    # --------------------------------------------------------

    write_report(
        path=report_path,
        run_id=run_id,
        git_info=git_info,
        input_qa=input_qa,
        metrics=metrics,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.3",
        "title": ("HAC-Ward M1 clima + topografía"),
        "status": "PASS",
        "git_commit": (git_info["commit"]),
        "git_branch": (git_info["branch"]),
        "source_run": (SOURCE_RUN_ID),
        "artifacts": {
            "labels_parquet": (relative_path(labels_parquet_path)),
            "labels_csv": (relative_path(labels_csv_path)),
            "labels_gpkg": (relative_path(labels_gpkg_path)),
            "metrics": (relative_path(metrics_path)),
            "linkage_matrix": (relative_path(linkage_path)),
            "dendrogram": (relative_path(dendrogram_path)),
            "silhouette_plot": (relative_path(silhouette_path)),
            "davies_bouldin_plot": (relative_path(db_path)),
            "wss_plot": (relative_path(wss_path)),
            "maps_directory": (relative_path(maps_dir)),
            "metadata": (relative_path(metadata_path)),
            "report": (relative_path(report_path)),
        },
    }

    write_json(
        manifest_path,
        manifest,
    )

    # --------------------------------------------------------
    # FINAL
    # --------------------------------------------------------

    print()
    print("QA FINAL HAC")
    print("============")

    print(f"Celdas: {len(labels_table)}")

    print(f"K evaluados: {len(K_VALUES)}")

    print(f"Missing labels: {int(labels_table.isna().sum().sum())}")

    print()
    print("RESULTADO")
    print("=========")

    print("Estado: PASS")

    print("K final seleccionado: NO")

    print(
        "La selección se realizará "
        "después de revisar métricas, "
        "mapas y comparación con SKATER."
    )

    print()
    print("RUN REGISTRADO")
    print("==============")

    print(f"Run ID: {run_id}")

    print(f"Labels: {labels_parquet_path}")

    print(f"GeoPackage: {labels_gpkg_path}")

    print(f"Métricas: {metrics_path}")

    print(f"Dendrograma: {dendrogram_path}")

    print(f"Mapas: {maps_dir}")

    print(f"Metadata: {metadata_path}")

    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
