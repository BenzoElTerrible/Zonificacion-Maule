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

from zonificacion_maule.era5 import get_git_info


ROOT = Path(__file__).resolve().parents[2]

ACT31_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe3" / "act_3_1"
)

PROCESSED_ROOT = (
    ROOT / "data" / "processed" / "m0" / "act_3_2"
)

RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe3" / "act_3_2"
)

GRID_PATH = (
    ROOT / "data" / "processed" / "grid_era5.gpkg"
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
# FUENTE: ÚLTIMO RUN PASS DE 3.1
# ============================================================

def resolve_source():
    candidates = []

    for metadata_path in (
        ACT31_RUNS_ROOT.glob(
            "m0_method_evaluation_*/metadata.json"
        )
    ):
        with open(
            metadata_path,
            encoding="utf-8",
        ) as file:
            metadata = json.load(file)

        if metadata.get("status") != "PASS":
            continue

        if metadata.get("activity") != "3.1":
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
            "No existe run PASS de Actividad 3.1."
        )

    (
        _mtime,
        metadata_path,
        metadata,
    ) = max(
        candidates,
        key=lambda item: item[0],
    )

    labels_path = (
        ROOT / metadata["comparison_labels"]
    )

    if not labels_path.exists():
        raise FileNotFoundError(
            labels_path
        )

    return {
        "metadata_path": metadata_path,
        "metadata": metadata,
        "run_id": metadata["run_id"],
        "selected_k": int(
            metadata["selected_k"]
        ),
        "expected_rows": int(
            metadata["expected_rows"]
        ),
        "labels_path": labels_path,
        "source_runs": (
            metadata["source_runs"]
        ),
    }


# ============================================================
# CARGA ESPACIAL
# ============================================================

def load_spatial(source):
    labels = pd.read_parquet(
        source["labels_path"],
        columns=[
            "pixel_id",
            "hac_label",
            "skater_label",
        ],
    )

    labels["pixel_id"] = (
        labels["pixel_id"].astype(str)
    )

    if labels["pixel_id"].duplicated().any():
        raise RuntimeError(
            "3.1 contiene pixel_id duplicados."
        )

    if labels.isna().any().any():
        raise RuntimeError(
            "3.1 contiene valores faltantes."
        )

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
        .copy()
    )

    spatial = grid.merge(
        labels,
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    spatial = (
        spatial
        .sort_values("pixel_id")
        .reset_index(drop=True)
    )

    expected_rows = (
        source["expected_rows"]
    )

    if len(spatial) != expected_rows:
        raise RuntimeError(
            "El join espacial no conserva "
            "el dominio de 3.1."
        )

    if (
        spatial["pixel_id"].nunique()
        != expected_rows
    ):
        raise RuntimeError(
            "El dominio espacial no conserva "
            "todos los pixel_id."
        )

    invalid = int(
        (
            ~spatial.geometry.is_valid
        ).sum()
    )

    if invalid:
        raise RuntimeError(
            f"Geometrías inválidas: {invalid}"
        )

    k = source["selected_k"]

    if (
        spatial["hac_label"].nunique()
        != k
    ):
        raise RuntimeError(
            "HAC no contiene K* zonas."
        )

    if (
        spatial["skater_label"].nunique()
        != k
    ):
        raise RuntimeError(
            "SKATER no contiene K* zonas."
        )

    return spatial


# ============================================================
# GRAFO ROOK
# ============================================================

def build_rook_graph(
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
        for neighbors
        in weights.neighbors.values()
    ]

    edges = []

    for node, neighbors in (
        weights.neighbors.items()
    ):
        for neighbor in neighbors:
            a = int(node)
            b = int(neighbor)

            if a < b:
                edges.append(
                    (a, b)
                )

    qa = {
        "nodes": int(
            weights.n
        ),
        "edges": int(
            len(edges)
        ),
        "components": (
            components
        ),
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

    if qa["nodes"] != expected_rows:
        raise RuntimeError(
            "El grafo Rook no conserva "
            "el dominio de 3.1."
        )

    if components != 1:
        raise RuntimeError(
            "El dominio completo no es conexo."
        )

    if islands:
        raise RuntimeError(
            f"El dominio contiene islas: "
            f"{islands}"
        )

    return (
        weights,
        edges,
        qa,
    )


# ============================================================
# COMPONENTES CONECTADOS
# ============================================================

def connected_components(
    nodes,
    neighbors,
):
    remaining = {
        int(node)
        for node in nodes
    }

    components = []

    while remaining:
        start = next(
            iter(remaining)
        )

        remaining.remove(
            start
        )

        stack = [start]

        component = {
            start
        }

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

                    component.add(
                        neighbor
                    )

                    stack.append(
                        neighbor
                    )

        components.append(
            sorted(component)
        )

    components.sort(
        key=len,
        reverse=True,
    )

    return components


# ============================================================
# EVALUAR UN MÉTODO
# ============================================================

def evaluate_method(
    spatial,
    weights,
    edges,
    label_column,
    method,
):
    labels = spatial[
        label_column
    ].to_numpy(
        dtype=int
    )

    cluster_records = []
    fragment_records = []

    component_ids = np.zeros(
        len(spatial),
        dtype=int,
    )

    global_component_id = 0

    for cluster in sorted(
        np.unique(labels)
    ):
        nodes = np.where(
            labels == cluster
        )[0]

        components = (
            connected_components(
                nodes=nodes,
                neighbors=(
                    weights.neighbors
                ),
            )
        )

        sizes = [
            len(component)
            for component in components
        ]

        for component_number, component in enumerate(
            components,
            start=1,
        ):
            global_component_id += 1

            for node in component:
                component_ids[
                    node
                ] = global_component_id

            fragment_records.append(
                {
                    "method": method,
                    "cluster": int(
                        cluster
                    ),
                    "fragment": int(
                        component_number
                    ),
                    "component_id": int(
                        global_component_id
                    ),
                    "size_cells": int(
                        len(component)
                    ),
                    "is_singleton": bool(
                        len(component) == 1
                    ),
                }
            )

        cluster_records.append(
            {
                "method": method,
                "cluster": int(
                    cluster
                ),
                "n_cells": int(
                    len(nodes)
                ),
                "n_components": int(
                    len(components)
                ),
                "fragmentation_excess": int(
                    len(components) - 1
                ),
                "largest_fragment_cells": int(
                    max(sizes)
                ),
                "smallest_fragment_cells": int(
                    min(sizes)
                ),
                "singleton_fragments": int(
                    sum(
                        size == 1
                        for size in sizes
                    )
                ),
            }
        )

    cluster_table = pd.DataFrame(
        cluster_records
    )

    fragment_table = pd.DataFrame(
        fragment_records
    )

    boundary_edges = int(
        sum(
            labels[a]
            != labels[b]
            for a, b in edges
        )
    )

    total_edges = int(
        len(edges)
    )

    within_edges = int(
        total_edges
        - boundary_edges
    )

    boundary_ratio = float(
        boundary_edges
        / total_edges
    )

    summary = {
        "method": method,
        "k": int(
            len(
                np.unique(labels)
            )
        ),
        "n_cells": int(
            len(spatial)
        ),
        "total_components": int(
            cluster_table[
                "n_components"
            ].sum()
        ),
        "fragmentation_excess": int(
            cluster_table[
                "fragmentation_excess"
            ].sum()
        ),
        "disconnected_clusters": int(
            (
                cluster_table[
                    "n_components"
                ]
                > 1
            ).sum()
        ),
        "singleton_fragments": int(
            cluster_table[
                "singleton_fragments"
            ].sum()
        ),
        "min_cluster_size": int(
            cluster_table[
                "n_cells"
            ].min()
        ),
        "max_cluster_size": int(
            cluster_table[
                "n_cells"
            ].max()
        ),
        "total_rook_edges": (
            total_edges
        ),
        "within_cluster_edges": (
            within_edges
        ),
        "boundary_edges": (
            boundary_edges
        ),
        "boundary_ratio": (
            boundary_ratio
        ),
    }

    return (
        summary,
        cluster_table,
        fragment_table,
        component_ids,
    )


# ============================================================
# FIGURA
# ============================================================

def save_spatial_figure(
    spatial,
    output_path,
):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 14),
    )

    spatial.plot(
        column="hac_label",
        categorical=True,
        legend=True,
        edgecolor="black",
        linewidth=0.2,
        ax=axes[0, 0],
    )

    axes[0, 0].set_title(
        "HAC-Ward — zonas"
    )

    axes[0, 0].set_axis_off()

    spatial.plot(
        column="hac_component_id",
        categorical=True,
        legend=False,
        edgecolor="black",
        linewidth=0.2,
        ax=axes[0, 1],
    )

    axes[0, 1].set_title(
        "HAC-Ward — componentes espaciales"
    )

    axes[0, 1].set_axis_off()

    spatial.plot(
        column="skater_label",
        categorical=True,
        legend=True,
        edgecolor="black",
        linewidth=0.2,
        ax=axes[1, 0],
    )

    axes[1, 0].set_title(
        "SKATER — zonas"
    )

    axes[1, 0].set_axis_off()

    spatial.plot(
        column="skater_component_id",
        categorical=True,
        legend=False,
        edgecolor="black",
        linewidth=0.2,
        ax=axes[1, 1],
    )

    axes[1, 1].set_title(
        "SKATER — componentes espaciales"
    )

    axes[1, 1].set_axis_off()

    fig.suptitle(
        "Coherencia y fragmentación espacial"
    )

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
    graph_qa,
    summary_table,
    cluster_table,
):
    hac = (
        summary_table[
            summary_table["method"]
            == "HAC"
        ]
        .iloc[0]
    )

    skater = (
        summary_table[
            summary_table["method"]
            == "SKATER"
        ]
        .iloc[0]
    )

    lines = [
        "# OE3 - Actividad 3.2",
        "",
        "# Coherencia y fragmentación espacial",
        "",
        f"Run: `{run_id}`",
        "",
        "## Fuente",
        "",
        (
            f"- Actividad 3.1: "
            f"`{source['run_id']}`"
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
        "## Grafo Rook",
        "",
        (
            f"- Nodos: "
            f"{graph_qa['nodes']}"
        ),
        (
            f"- Aristas: "
            f"{graph_qa['edges']}"
        ),
        (
            f"- Componentes del dominio: "
            f"{graph_qa['components']}"
        ),
        (
            f"- Islas: "
            f"{graph_qa['islands']}"
        ),
        (
            f"- Vecinos promedio: "
            f"{graph_qa['mean_neighbors']:.3f}"
        ),
        "",
        "## Resumen por método",
        "",
        (
            "| Método | F | Clusters desconectados | "
            "Fragmentos singleton | Aristas frontera | RB |"
        ),
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| HAC-Ward "
            f"| {int(hac['fragmentation_excess'])} "
            f"| {int(hac['disconnected_clusters'])} "
            f"| {int(hac['singleton_fragments'])} "
            f"| {int(hac['boundary_edges'])} "
            f"| {hac['boundary_ratio']:.4f} |"
        ),
        (
            f"| SKATER "
            f"| {int(skater['fragmentation_excess'])} "
            f"| {int(skater['disconnected_clusters'])} "
            f"| {int(skater['singleton_fragments'])} "
            f"| {int(skater['boundary_edges'])} "
            f"| {skater['boundary_ratio']:.4f} |"
        ),
        "",
        "## Fragmentación por cluster",
        "",
    ]

    for row in (
        cluster_table
        .sort_values(
            [
                "method",
                "cluster",
            ]
        )
        .itertuples(index=False)
    ):
        lines.append(
            f"- {row.method} cluster {row.cluster}: "
            f"{row.n_cells} celdas, "
            f"{row.n_components} componentes, "
            f"F={row.fragmentation_excess}, "
            f"fragmento mayor="
            f"{row.largest_fragment_cells}."
        )

    lines.extend(
        [
            "",
            "## Interpretación metodológica",
            "",
            (
                "`F = 0` significa que cada zona "
                "forma un único componente conectado "
                "en el grafo Rook."
            ),
            (
                "`RB` corresponde a la proporción "
                "de aristas Rook que conectan "
                "celdas pertenecientes a zonas "
                "distintas."
            ),
            (
                "La evaluación espacial aporta "
                "evidencia para la selección final, "
                "pero la decisión entre HAC-Ward y "
                "SKATER se realiza integrando además "
                "la interpretación climática en 3.3."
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
    print("OE3 - ACTIVIDAD 3.2")
    print("COHERENCIA Y FRAGMENTACIÓN ESPACIAL")
    print("===================================")

    git_info = get_git_info()

    short_commit = (
        git_info["commit"][:7]
        if git_info["commit"]
        else "unknown"
    )

    run_id = (
        f"m0_spatial_validation_"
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

    source = resolve_source()

    print()
    print("FUENTE")
    print("======")

    print(
        f"Act. 3.1: "
        f"{source['run_id']}"
    )

    print(
        f"K*: "
        f"{source['selected_k']}"
    )

    print(
        f"Celdas esperadas: "
        f"{source['expected_rows']}"
    )

    spatial = load_spatial(
        source
    )

    (
        weights,
        edges,
        graph_qa,
    ) = build_rook_graph(
        spatial,
        source["expected_rows"],
    )

    print()
    print("GRAFO ROOK")
    print("==========")

    for key, value in (
        graph_qa.items()
    ):
        print(
            f"{key}: {value}"
        )

    (
        hac_summary,
        hac_clusters,
        hac_fragments,
        hac_components,
    ) = evaluate_method(
        spatial=spatial,
        weights=weights,
        edges=edges,
        label_column="hac_label",
        method="HAC",
    )

    (
        skater_summary,
        skater_clusters,
        skater_fragments,
        skater_components,
    ) = evaluate_method(
        spatial=spatial,
        weights=weights,
        edges=edges,
        label_column="skater_label",
        method="SKATER",
    )

    # SKATER debe conservar conectividad por construcción.
    if (
        skater_summary[
            "fragmentation_excess"
        ]
        != 0
    ):
        raise RuntimeError(
            "SKATER presenta fragmentación "
            "inesperada."
        )

    if (
        skater_summary[
            "disconnected_clusters"
        ]
        != 0
    ):
        raise RuntimeError(
            "SKATER contiene clusters "
            "desconectados."
        )

    spatial[
        "hac_component_id"
    ] = hac_components

    spatial[
        "skater_component_id"
    ] = skater_components

    summary_table = pd.DataFrame(
        [
            hac_summary,
            skater_summary,
        ]
    )

    cluster_table = pd.concat(
        [
            hac_clusters,
            skater_clusters,
        ],
        ignore_index=True,
    )

    fragment_table = pd.concat(
        [
            hac_fragments,
            skater_fragments,
        ],
        ignore_index=True,
    )

    print()
    print("RESUMEN ESPACIAL")
    print("================")

    print(
        summary_table.to_string(
            index=False
        )
    )

    print()
    print("COMPONENTES POR CLUSTER")
    print("=======================")

    print(
        cluster_table.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Productos
    # --------------------------------------------------------

    summary_path = (
        run_dir
        / "spatial_coherence_summary.csv"
    )

    cluster_path = (
        run_dir
        / "cluster_components.csv"
    )

    fragments_path = (
        run_dir
        / "fragment_details.csv"
    )

    graph_path = (
        run_dir
        / "rook_graph_qa.json"
    )

    spatial_path = (
        data_dir
        / "spatial_validation.gpkg"
    )

    figure_path = (
        figures_dir
        / "spatial_fragmentation.png"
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

    summary_table.to_csv(
        summary_path,
        index=False,
    )

    cluster_table.to_csv(
        cluster_path,
        index=False,
    )

    fragment_table.to_csv(
        fragments_path,
        index=False,
    )

    write_json(
        graph_path,
        graph_qa,
    )

    if spatial_path.exists():
        spatial_path.unlink()

    spatial.to_file(
        spatial_path,
        driver="GPKG",
    )

    save_spatial_figure(
        spatial,
        figure_path,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE3",
        "activity": "3.2",
        "created_utc": (
            datetime.now(UTC).isoformat()
        ),
        "source_run": (
            source["run_id"]
        ),
        "selected_k": (
            source["selected_k"]
        ),
        "expected_rows": (
            source["expected_rows"]
        ),
        "source_runs": (
            source["source_runs"]
        ),
        "rook_graph": (
            graph_qa
        ),
        "results": {
            "hac": hac_summary,
            "skater": skater_summary,
        },
        "status": "PASS",
        "git": git_info,
        "summary_file": (
            relative_path(
                summary_path
            )
        ),
        "cluster_components_file": (
            relative_path(
                cluster_path
            )
        ),
        "fragment_details_file": (
            relative_path(
                fragments_path
            )
        ),
        "spatial_file": (
            relative_path(
                spatial_path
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
        graph_qa,
        summary_table,
        cluster_table,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE3",
        "activity": "3.2",
        "title": (
            "Coherencia y "
            "fragmentación espacial"
        ),
        "status": "PASS",
        "git_commit": (
            git_info["commit"]
        ),
        "git_branch": (
            git_info["branch"]
        ),
        "selected_k": (
            source["selected_k"]
        ),
        "artifacts": {
            "summary": (
                relative_path(
                    summary_path
                )
            ),
            "cluster_components": (
                relative_path(
                    cluster_path
                )
            ),
            "fragment_details": (
                relative_path(
                    fragments_path
                )
            ),
            "rook_graph_qa": (
                relative_path(
                    graph_path
                )
            ),
            "spatial_gpkg": (
                relative_path(
                    spatial_path
                )
            ),
            "fragmentation_map": (
                relative_path(
                    figure_path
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

    print()
    print("HAC-WARD")
    print("--------")
    print(
        "F: "
        f"{hac_summary['fragmentation_excess']}"
    )
    print(
        "Clusters desconectados: "
        f"{hac_summary['disconnected_clusters']}"
    )
    print(
        "Fragmentos singleton: "
        f"{hac_summary['singleton_fragments']}"
    )
    print(
        "RB: "
        f"{hac_summary['boundary_ratio']:.6f}"
    )

    print()
    print("SKATER")
    print("------")
    print(
        "F: "
        f"{skater_summary['fragmentation_excess']}"
    )
    print(
        "Clusters desconectados: "
        f"{skater_summary['disconnected_clusters']}"
    )
    print(
        "Fragmentos singleton: "
        f"{skater_summary['singleton_fragments']}"
    )
    print(
        "RB: "
        f"{skater_summary['boundary_ratio']:.6f}"
    )

    print()
    print(
        "MÉTODO FINAL: "
        "TODAVÍA NO SE SELECCIONA"
    )

    print()
    print("RUN REGISTRADO")
    print("==============")
    print(f"Run ID: {run_id}")
    print(f"Resumen: {summary_path}")
    print(f"Clusters: {cluster_path}")
    print(f"Fragmentos: {fragments_path}")
    print(f"GeoPackage: {spatial_path}")
    print(f"Mapa: {figure_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
