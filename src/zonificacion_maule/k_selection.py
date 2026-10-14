import json
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from libpysal.weights import Rook
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from zonificacion_maule.era5 import get_git_info

# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

GRID_PATH = ROOT / "data" / "processed" / "grid_era5.gpkg"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_5"

K_VALUES = list(range(2, 11))

EXPECTED_CELLS = 300


SOURCES = {
    ("m0", "hac"): {
        "run_id": "m0_hac_36a471c",
        "metrics": (
            ROOT
            / "outputs"
            / "runs"
            / "oe2"
            / "act_2_3"
            / "m0_hac_36a471c"
            / "hac_metrics.csv"
        ),
        "labels": (
            ROOT
            / "data"
            / "processed"
            / "m0"
            / "act_2_3"
            / "m0_hac_36a471c"
            / "hac_labels.parquet"
        ),
        "label_prefix": "hac",
    },
    ("m0", "skater"): {
        "run_id": "m0_skater_88370c6",
        "metrics": (
            ROOT
            / "outputs"
            / "runs"
            / "oe2"
            / "act_2_4"
            / "m0_skater_88370c6"
            / "skater_metrics.csv"
        ),
        "labels": (
            ROOT
            / "data"
            / "processed"
            / "m0"
            / "act_2_4"
            / "m0_skater_88370c6"
            / "skater_labels.parquet"
        ),
        "label_prefix": "skater",
    },
    ("m1", "hac"): {
        "run_id": "m1_hac_c7e03fc",
        "metrics": (
            ROOT
            / "outputs"
            / "runs"
            / "oe2"
            / "act_2_3"
            / "m1_hac_c7e03fc"
            / "hac_metrics.csv"
        ),
        "labels": (
            ROOT
            / "data"
            / "processed"
            / "m1"
            / "act_2_3"
            / "m1_hac_c7e03fc"
            / "hac_labels.parquet"
        ),
        "label_prefix": "hac",
    },
    ("m1", "skater"): {
        "run_id": "m1_skater_a498174",
        "metrics": (
            ROOT
            / "outputs"
            / "runs"
            / "oe2"
            / "act_2_4"
            / "m1_skater_a498174"
            / "skater_metrics.csv"
        ),
        "labels": (
            ROOT
            / "data"
            / "processed"
            / "m1"
            / "act_2_4"
            / "m1_skater_a498174"
            / "skater_labels.parquet"
        ),
        "label_prefix": "skater",
    },
}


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
# CARGA DE MÉTRICAS
# ============================================================


def load_metrics():
    required_columns = {
        "k",
        "silhouette",
        "davies_bouldin",
        "wss",
        "min_cluster_size",
        "max_cluster_size",
        "singleton_clusters",
    }

    tables = {}

    for key, source in SOURCES.items():
        path = source["metrics"]

        if not path.exists():
            raise FileNotFoundError(f"No existe archivo de métricas: {path}")

        data = pd.read_csv(path)

        missing = required_columns.difference(data.columns)

        if missing:
            raise RuntimeError(f"{key}: faltan columnas de métricas: {sorted(missing)}")

        observed_k = sorted(data["k"].astype(int).tolist())

        if observed_k != K_VALUES:
            raise RuntimeError(f"{key}: K inesperados: {observed_k}")

        data = data.copy()

        data["k"] = data["k"].astype(int)

        tables[key] = data

    return tables


# ============================================================
# CARGA DE LABELS
# ============================================================


def load_labels():
    tables = {}

    for key, source in SOURCES.items():
        path = source["labels"]

        if not path.exists():
            raise FileNotFoundError(f"No existe archivo de labels: {path}")

        data = pd.read_parquet(path)

        prefix = source["label_prefix"]

        expected_columns = [
            "pixel_id",
            *[f"{prefix}_k{k}" for k in K_VALUES],
        ]

        missing = set(expected_columns).difference(data.columns)

        if missing:
            raise RuntimeError(f"{key}: faltan columnas de labels: {sorted(missing)}")

        data = data[expected_columns].copy()

        data["pixel_id"] = data["pixel_id"].astype(str)

        if len(data) != EXPECTED_CELLS:
            raise RuntimeError(f"{key}: se esperaban {EXPECTED_CELLS} filas")

        if data["pixel_id"].nunique() != EXPECTED_CELLS:
            raise RuntimeError(f"{key}: pixel_id no son únicos")

        if data.isna().sum().sum() != 0:
            raise RuntimeError(f"{key}: labels con missing")

        tables[key] = data.sort_values("pixel_id").reset_index(drop=True)

    reference_ids = set(next(iter(tables.values()))["pixel_id"])

    for key, data in tables.items():
        ids = set(data["pixel_id"])

        if ids != reference_ids:
            raise RuntimeError(f"{key}: dominio pixel_id no coincide")

    return tables


# ============================================================
# GRAFO ROOK COMÚN
# ============================================================


def build_common_rook(labels):
    if not GRID_PATH.exists():
        raise FileNotFoundError(f"No existe grilla: {GRID_PATH}")

    reference = next(iter(labels.values()))

    pixel_ids = set(reference["pixel_id"])

    grid = gpd.read_file(GRID_PATH)

    if "pixel_id" not in grid.columns:
        raise RuntimeError("La grilla no contiene pixel_id")

    grid = grid[
        [
            "pixel_id",
            "geometry",
        ]
    ].drop_duplicates(subset="pixel_id")

    grid["pixel_id"] = grid["pixel_id"].astype(str)

    spatial = grid[grid["pixel_id"].isin(pixel_ids)].copy()

    spatial = spatial.sort_values("pixel_id").reset_index(drop=True)

    if len(spatial) != EXPECTED_CELLS:
        raise RuntimeError(f"La grilla Rook no contiene {EXPECTED_CELLS} celdas")

    if set(spatial["pixel_id"]) != pixel_ids:
        raise RuntimeError(
            "La grilla y los labels no comparten exactamente el mismo dominio"
        )

    invalid = int((~spatial.geometry.is_valid).sum())

    if invalid != 0:
        raise RuntimeError("Existen geometrías inválidas")

    weights = Rook.from_dataframe(
        spatial,
        use_index=False,
    )

    components = int(weights.n_components)

    islands = list(weights.islands)

    if components != 1:
        raise RuntimeError("El dominio Rook no es conexo")

    if islands:
        raise RuntimeError(f"Existen islas Rook: {islands}")

    qa = {
        "n": int(weights.n),
        "components": components,
        "islands": len(islands),
        "min_neighbors": int(
            min(len(neighbors) for neighbors in weights.neighbors.values())
        ),
        "max_neighbors": int(
            max(len(neighbors) for neighbors in weights.neighbors.values())
        ),
        "mean_neighbors": float(
            np.mean([len(neighbors) for neighbors in weights.neighbors.values()])
        ),
    }

    return (
        spatial,
        weights,
        qa,
    )


# ============================================================
# FRAGMENTACIÓN ESPACIAL
# ============================================================


def count_components_for_cluster(
    nodes,
    neighbors,
):
    remaining = {int(node) for node in nodes}

    components = 0

    while remaining:
        components += 1

        start = next(iter(remaining))

        stack = [start]

        remaining.remove(start)

        while stack:
            current = stack.pop()

            for neighbor in neighbors[current]:
                neighbor = int(neighbor)

                if neighbor in remaining:
                    remaining.remove(neighbor)

                    stack.append(neighbor)

    return components


def calculate_connectivity(
    labels_array,
    weights,
):
    components_by_cluster = {}

    for cluster in np.unique(labels_array):
        nodes = np.where(labels_array == cluster)[0]

        components = count_components_for_cluster(
            nodes=nodes,
            neighbors=weights.neighbors,
        )

        components_by_cluster[int(cluster)] = int(components)

    fragmentation_excess = int(
        sum(components - 1 for components in components_by_cluster.values())
    )

    disconnected_clusters = int(
        sum(components > 1 for components in components_by_cluster.values())
    )

    return {
        "fragmentation_excess": (fragmentation_excess),
        "disconnected_clusters": (disconnected_clusters),
    }


def build_connectivity_table(
    label_tables,
    spatial,
    weights,
):
    rows = []

    order = spatial[["pixel_id"]].copy()

    for (
        scenario,
        method,
    ), data in label_tables.items():
        prefix = SOURCES[
            (
                scenario,
                method,
            )
        ]["label_prefix"]

        aligned = order.merge(
            data,
            on="pixel_id",
            how="left",
            validate="one_to_one",
        )

        if aligned.isna().sum().sum() != 0:
            raise RuntimeError(f"{scenario}/{method}: falló alineación espacial")

        for k in K_VALUES:
            column = f"{prefix}_k{k}"

            values = aligned[column].to_numpy(dtype=int)

            qa = calculate_connectivity(
                labels_array=values,
                weights=weights,
            )

            rows.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "k": k,
                    **qa,
                }
            )

    return pd.DataFrame(rows)


# ============================================================
# ESTABILIDAD M0 VS M1
# ============================================================


def build_scenario_stability(
    label_tables,
):
    rows = []

    for method in [
        "hac",
        "skater",
    ]:
        prefix = SOURCES[("m0", method)]["label_prefix"]

        m0 = label_tables[("m0", method)]

        m1 = label_tables[("m1", method)]

        merged = m0.merge(
            m1,
            on="pixel_id",
            how="inner",
            suffixes=(
                "_m0",
                "_m1",
            ),
            validate="one_to_one",
        )

        if len(merged) != EXPECTED_CELLS:
            raise RuntimeError(f"{method}: unión M0-M1 no conserva 300 celdas")

        for k in K_VALUES:
            column = f"{prefix}_k{k}"

            labels_m0 = merged[f"{column}_m0"].to_numpy()

            labels_m1 = merged[f"{column}_m1"].to_numpy()

            ari = float(
                adjusted_rand_score(
                    labels_m0,
                    labels_m1,
                )
            )

            nmi = float(
                normalized_mutual_info_score(
                    labels_m0,
                    labels_m1,
                )
            )

            rows.append(
                {
                    "method": method,
                    "k": k,
                    "ari_m0_m1": ari,
                    "nmi_m0_m1": nmi,
                }
            )

    return pd.DataFrame(rows)


# ============================================================
# WSS Y CODO
# ============================================================


def calculate_elbow(
    metrics,
):
    ordered = metrics.sort_values("k").reset_index(drop=True)

    x = ordered["k"].to_numpy(dtype=float)

    y = ordered["wss"].to_numpy(dtype=float)

    x_range = float(np.ptp(x))

    y_range = float(np.ptp(y))

    if x_range == 0 or y_range == 0:
        raise RuntimeError("No se puede calcular codo WSS con rango cero")

    x_norm = (x - x.min()) / x_range

    y_norm = (y - y.min()) / y_range

    point_a = np.array(
        [
            x_norm[0],
            y_norm[0],
        ]
    )

    point_b = np.array(
        [
            x_norm[-1],
            y_norm[-1],
        ]
    )

    vector = point_b - point_a

    denominator = float(np.linalg.norm(vector))

    distances = []

    for x_value, y_value in zip(
        x_norm,
        y_norm,
        strict=True,
    ):
        point = np.array(
            [
                x_value,
                y_value,
            ]
        )

        difference = point - point_a

        cross_value = abs(vector[0] * difference[1] - vector[1] * difference[0])

        distances.append(float(cross_value / denominator))

    diagnostics = ordered[
        [
            "k",
            "wss",
        ]
    ].copy()

    diagnostics["distance_to_endpoint_chord"] = distances

    diagnostics["wss_reduction_from_previous"] = (
        diagnostics["wss"].shift(1) - diagnostics["wss"]
    )

    diagnostics["wss_relative_reduction_from_previous"] = diagnostics[
        "wss_reduction_from_previous"
    ] / diagnostics["wss"].shift(1)

    elbow_index = int(np.argmax(distances))

    elbow_k = int(diagnostics.iloc[elbow_index]["k"])

    return (
        elbow_k,
        diagnostics,
    )


def build_elbow_tables(
    metrics_tables,
):
    summary_rows = []

    diagnostic_tables = []

    for (
        scenario,
        method,
    ), metrics in metrics_tables.items():
        (
            elbow_k,
            diagnostics,
        ) = calculate_elbow(metrics)

        diagnostics["scenario"] = scenario

        diagnostics["method"] = method

        diagnostic_tables.append(diagnostics)

        max_distance = float(diagnostics["distance_to_endpoint_chord"].max())

        summary_rows.append(
            {
                "scenario": scenario,
                "method": method,
                "elbow_k": elbow_k,
                "max_chord_distance": (max_distance),
            }
        )

    summary = pd.DataFrame(summary_rows)

    diagnostics = pd.concat(
        diagnostic_tables,
        ignore_index=True,
    )

    return (
        summary,
        diagnostics,
    )


# ============================================================
# TABLA INTEGRADA
# ============================================================


def build_long_metrics(
    metrics_tables,
    connectivity,
):
    pieces = []

    for (
        scenario,
        method,
    ), metrics in metrics_tables.items():
        part = metrics.copy()

        # La conectividad espacial se recalcula en esta actividad
        # para HAC y SKATER usando exactamente el mismo grafo Rook.
        # Se eliminan columnas heredadas para evitar colisiones
        # durante el merge con la conectividad recalculada.
        part = part.drop(
            columns=[
                "fragmentation_excess",
                "disconnected_clusters",
            ],
            errors="ignore",
        )

        part["scenario"] = scenario

        part["method"] = method

        pieces.append(part)

    long_metrics = pd.concat(
        pieces,
        ignore_index=True,
    )

    long_metrics = long_metrics.merge(
        connectivity,
        on=[
            "scenario",
            "method",
            "k",
        ],
        how="left",
        validate="one_to_one",
    )

    if (
        long_metrics[
            [
                "fragmentation_excess",
                "disconnected_clusters",
            ]
        ]
        .isna()
        .sum()
        .sum()
        != 0
    ):
        raise RuntimeError("No fue posible añadir conectividad a todas las métricas")

    return long_metrics


def build_selection_table(
    long_metrics,
    stability,
    elbow_summary,
):
    result = pd.DataFrame(
        {
            "k": K_VALUES,
        }
    )

    for method in [
        "hac",
        "skater",
    ]:
        subset = (
            long_metrics[
                (long_metrics["scenario"] == "m0") & (long_metrics["method"] == method)
            ]
            .sort_values("k")
            .set_index("k")
        )

        result[f"m0_{method}_silhouette"] = result["k"].map(subset["silhouette"])

        result[f"m0_{method}_davies_bouldin"] = result["k"].map(
            subset["davies_bouldin"]
        )

        result[f"m0_{method}_wss"] = result["k"].map(subset["wss"])

        result[f"m0_{method}_min_cluster_size"] = result["k"].map(
            subset["min_cluster_size"]
        )

        result[f"m0_{method}_singletons"] = result["k"].map(
            subset["singleton_clusters"]
        )

        result[f"m0_{method}_fragmentation"] = result["k"].map(
            subset["fragmentation_excess"]
        )

    for method in [
        "hac",
        "skater",
    ]:
        subset = (
            long_metrics[
                (long_metrics["scenario"] == "m1") & (long_metrics["method"] == method)
            ]
            .sort_values("k")
            .set_index("k")
        )

        result[f"m1_{method}_silhouette"] = result["k"].map(subset["silhouette"])

        result[f"m1_{method}_davies_bouldin"] = result["k"].map(
            subset["davies_bouldin"]
        )

        result[f"m1_{method}_min_cluster_size"] = result["k"].map(
            subset["min_cluster_size"]
        )

        result[f"m1_{method}_singletons"] = result["k"].map(
            subset["singleton_clusters"]
        )

        result[f"m1_{method}_fragmentation"] = result["k"].map(
            subset["fragmentation_excess"]
        )

    for method in [
        "hac",
        "skater",
    ]:
        subset = stability[stability["method"] == method].set_index("k")

        result[f"{method}_ari_m0_m1"] = result["k"].map(subset["ari_m0_m1"])

        result[f"{method}_nmi_m0_m1"] = result["k"].map(subset["nmi_m0_m1"])

    result["rank_hac_silhouette"] = result["m0_hac_silhouette"].rank(
        ascending=False,
        method="min",
    )

    result["rank_hac_davies_bouldin"] = result["m0_hac_davies_bouldin"].rank(
        ascending=True,
        method="min",
    )

    result["rank_skater_silhouette"] = result["m0_skater_silhouette"].rank(
        ascending=False,
        method="min",
    )

    result["rank_skater_davies_bouldin"] = result["m0_skater_davies_bouldin"].rank(
        ascending=True,
        method="min",
    )

    rank_columns = [
        "rank_hac_silhouette",
        "rank_hac_davies_bouldin",
        "rank_skater_silhouette",
        "rank_skater_davies_bouldin",
    ]

    result["mean_internal_rank_m0"] = result[rank_columns].mean(axis=1)

    result["rank_internal_consensus_m0"] = result["mean_internal_rank_m0"].rank(
        ascending=True,
        method="min",
    )

    result["mean_ari_m0_m1"] = result[
        [
            "hac_ari_m0_m1",
            "skater_ari_m0_m1",
        ]
    ].mean(axis=1)

    result["mean_nmi_m0_m1"] = result[
        [
            "hac_nmi_m0_m1",
            "skater_nmi_m0_m1",
        ]
    ].mean(axis=1)

    result["mean_scenario_stability"] = result[
        [
            "mean_ari_m0_m1",
            "mean_nmi_m0_m1",
        ]
    ].mean(axis=1)

    result["rank_scenario_stability"] = result["mean_scenario_stability"].rank(
        ascending=False,
        method="min",
    )

    elbow_m0 = (
        elbow_summary[elbow_summary["scenario"] == "m0"]
        .set_index("method")["elbow_k"]
        .to_dict()
    )

    hac_elbow = int(elbow_m0["hac"])

    skater_elbow = int(elbow_m0["skater"])

    result["distance_to_hac_elbow"] = (result["k"] - hac_elbow).abs()

    result["distance_to_skater_elbow"] = (result["k"] - skater_elbow).abs()

    result["near_any_m0_elbow"] = (
        result[
            [
                "distance_to_hac_elbow",
                "distance_to_skater_elbow",
            ]
        ].min(axis=1)
        <= 1
    )

    result["all_singletons"] = result[
        [
            "m0_hac_singletons",
            "m0_skater_singletons",
            "m1_hac_singletons",
            "m1_skater_singletons",
        ]
    ].sum(axis=1)

    result["minimum_cluster_size_all_runs"] = result[
        [
            "m0_hac_min_cluster_size",
            "m0_skater_min_cluster_size",
            "m1_hac_min_cluster_size",
            "m1_skater_min_cluster_size",
        ]
    ].min(axis=1)

    result["skater_connected_both_scenarios"] = (
        result["m0_skater_fragmentation"] == 0
    ) & (result["m1_skater_fragmentation"] == 0)

    result["eligible_no_singletons"] = result["all_singletons"] == 0

    result["signal_internal_top3"] = result["rank_internal_consensus_m0"] <= 3

    result["signal_stability_top3"] = result["rank_scenario_stability"] <= 3

    result["signal_elbow_neighborhood"] = result["near_any_m0_elbow"]

    result["evidence_signal_count"] = (
        result[
            [
                "signal_internal_top3",
                "signal_stability_top3",
                "signal_elbow_neighborhood",
            ]
        ]
        .astype(int)
        .sum(axis=1)
    )

    result["review_priority"] = np.where(
        (result["eligible_no_singletons"]) & (result["evidence_signal_count"] >= 2),
        "HIGH",
        "SECONDARY",
    )

    return result


# ============================================================
# FIGURAS
# ============================================================


def save_metric_comparison(
    long_metrics,
    column,
    ylabel,
    title,
    output_path,
):
    figure, axis = plt.subplots(figsize=(9, 6))

    for scenario, method in [
        ("m0", "hac"),
        ("m0", "skater"),
        ("m1", "hac"),
        ("m1", "skater"),
    ]:
        subset = long_metrics[
            (long_metrics["scenario"] == scenario) & (long_metrics["method"] == method)
        ].sort_values("k")

        axis.plot(
            subset["k"],
            subset[column],
            marker="o",
            label=(f"{scenario.upper()} {method.upper()}"),
        )

    axis.set_xticks(K_VALUES)

    axis.set_xlabel("Número de clusters K")

    axis.set_ylabel(ylabel)

    axis.set_title(title)

    axis.grid(alpha=0.25)

    axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_stability_plot(
    stability,
    metric,
    ylabel,
    title,
    output_path,
):
    figure, axis = plt.subplots(figsize=(9, 6))

    for method in [
        "hac",
        "skater",
    ]:
        subset = stability[stability["method"] == method].sort_values("k")

        axis.plot(
            subset["k"],
            subset[metric],
            marker="o",
            label=method.upper(),
        )

    axis.set_xticks(K_VALUES)

    axis.set_ylim(
        -0.05,
        1.05,
    )

    axis.set_xlabel("Número de clusters K")

    axis.set_ylabel(ylabel)

    axis.set_title(title)

    axis.grid(alpha=0.25)

    axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_path,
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
    rook_qa,
    elbow_summary,
    selection_table,
):
    high_priority = selection_table[selection_table["review_priority"] == "HIGH"]

    lines = [
        "# OE2 - Actividad 2.5a",
        "",
        "# Diagnóstico multicriterio para selección de K",
        "",
        f"Run: `{run_id}`",
        "",
        "## Principio metodológico",
        "",
        (
            "M0 se mantiene como escenario principal para "
            "la selección de K. M1 se utiliza como análisis "
            "de sensibilidad y estabilidad."
        ),
        "",
        (
            "No se utiliza una suma ponderada arbitraria de "
            "métricas. Esta etapa integra evidencia interna, "
            "codo WSS, conectividad espacial y estabilidad "
            "M0-M1 para definir una shortlist reproducible."
        ),
        "",
        "## Grafo espacial común",
        "",
        f"- Nodos: {rook_qa['n']}",
        f"- Componentes: {rook_qa['components']}",
        f"- Islas: {rook_qa['islands']}",
        (f"- Vecinos promedio: {rook_qa['mean_neighbors']:.4f}"),
        "",
        "## Codos WSS",
        "",
    ]

    for row in elbow_summary.itertuples(index=False):
        lines.append(
            f"- {row.scenario.upper()} {row.method.upper()}: K={int(row.elbow_k)}"
        )

    lines.extend(
        [
            "",
            "## Prioridad para revisión cartográfica",
            "",
        ]
    )

    if high_priority.empty:
        lines.append("No se identificaron K con al menos dos señales convergentes.")
    else:
        for row in high_priority.sort_values(
            [
                "evidence_signal_count",
                "mean_internal_rank_m0",
            ],
            ascending=[
                False,
                True,
            ],
        ).itertuples(index=False):
            lines.append(
                f"- K={int(row.k)}: "
                f"señales="
                f"{int(row.evidence_signal_count)}, "
                f"rank interno M0="
                f"{row.mean_internal_rank_m0:.2f}, "
                f"estabilidad="
                f"{row.mean_scenario_stability:.4f}, "
                f"F HAC M0="
                f"{int(row.m0_hac_fragmentation)}."
            )

    lines.extend(
        [
            "",
            "## Interpretación",
            "",
            (
                "Silhouette y Davies-Bouldin se evalúan "
                "dentro de cada solución. WSS no se compara "
                "en valor absoluto entre M0 y M1, ya que los "
                "espacios PCA fueron ajustados por separado."
            ),
            "",
            (
                "ARI y NMI comparan M0 y M1 para el mismo "
                "método y K, cuantificando la sensibilidad "
                "de la partición a la incorporación del "
                "descriptor topográfico."
            ),
            "",
            (
                "La fragmentación HAC se calcula sobre el "
                "mismo grafo Rook utilizado por SKATER. "
                "SKATER debe conservar F=0 por construcción."
            ),
            "",
            "## Selección final",
            "",
            (
                "Esta etapa NO fija todavía K final. Los K "
                "de prioridad alta deben revisarse "
                "cartográficamente antes de registrar K*."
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
    print("OE2 - ACTIVIDAD 2.5a")
    print("DIAGNÓSTICO MULTICRITERIO DE K")
    print("==============================")

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"k_diagnostics_{short_commit}"

    run_dir = RUNS_ROOT / run_id

    figures_dir = run_dir / "figures"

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

    metrics_tables = load_metrics()

    label_tables = load_labels()

    (
        spatial,
        weights,
        rook_qa,
    ) = build_common_rook(label_tables)

    print()
    print("QA GRAFO ROOK")
    print("=============")

    for key, value in rook_qa.items():
        print(f"{key}: {value}")

    connectivity = build_connectivity_table(
        label_tables=label_tables,
        spatial=spatial,
        weights=weights,
    )

    stability = build_scenario_stability(label_tables)

    (
        elbow_summary,
        elbow_diagnostics,
    ) = build_elbow_tables(metrics_tables)

    long_metrics = build_long_metrics(
        metrics_tables=metrics_tables,
        connectivity=connectivity,
    )

    selection_table = build_selection_table(
        long_metrics=long_metrics,
        stability=stability,
        elbow_summary=elbow_summary,
    )

    print()
    print("CODOS WSS")
    print("=========")

    print(elbow_summary.to_string(index=False))

    print()
    print("ESTABILIDAD M0 VS M1")
    print("====================")

    print(stability.to_string(index=False))

    print()
    print("FRAGMENTACIÓN")
    print("=============")

    print(connectivity.to_string(index=False))

    print()
    print("TABLA MULTICRITERIO")
    print("===================")

    display_columns = [
        "k",
        "mean_internal_rank_m0",
        "mean_scenario_stability",
        "m0_hac_fragmentation",
        "m1_hac_fragmentation",
        "minimum_cluster_size_all_runs",
        "evidence_signal_count",
        "review_priority",
    ]

    print(selection_table[display_columns].to_string(index=False))

    high_priority = (
        selection_table[selection_table["review_priority"] == "HIGH"]["k"]
        .astype(int)
        .tolist()
    )

    print()
    print("K PARA REVISIÓN CARTOGRÁFICA")
    print("=============================")

    if high_priority:
        print(", ".join(str(k) for k in high_priority))
    else:
        print("Ninguno con >=2 señales")

    long_metrics_path = run_dir / "all_metrics.csv"

    connectivity_path = run_dir / "connectivity_all.csv"

    stability_path = run_dir / "scenario_stability.csv"

    elbow_summary_path = run_dir / "wss_elbows.csv"

    elbow_diagnostics_path = run_dir / "wss_elbow_diagnostics.csv"

    selection_path = run_dir / "k_multicriteria.csv"

    silhouette_path = figures_dir / "silhouette_comparison.png"

    db_path = figures_dir / "davies_bouldin_comparison.png"

    wss_path = figures_dir / "wss_comparison.png"

    ari_path = figures_dir / "scenario_stability_ari.png"

    nmi_path = figures_dir / "scenario_stability_nmi.png"

    metadata_path = run_dir / "metadata.json"

    manifest_path = run_dir / "manifest.json"

    report_path = run_dir / "report.md"

    long_metrics.to_csv(
        long_metrics_path,
        index=False,
    )

    connectivity.to_csv(
        connectivity_path,
        index=False,
    )

    stability.to_csv(
        stability_path,
        index=False,
    )

    elbow_summary.to_csv(
        elbow_summary_path,
        index=False,
    )

    elbow_diagnostics.to_csv(
        elbow_diagnostics_path,
        index=False,
    )

    selection_table.to_csv(
        selection_path,
        index=False,
    )

    save_metric_comparison(
        long_metrics=long_metrics,
        column="silhouette",
        ylabel="Silhouette",
        title=("Silhouette por escenario y método"),
        output_path=silhouette_path,
    )

    save_metric_comparison(
        long_metrics=long_metrics,
        column="davies_bouldin",
        ylabel="Davies-Bouldin",
        title=("Davies-Bouldin por escenario y método"),
        output_path=db_path,
    )

    save_metric_comparison(
        long_metrics=long_metrics,
        column="wss",
        ylabel="WSS",
        title=("WSS por escenario y método"),
        output_path=wss_path,
    )

    save_stability_plot(
        stability=stability,
        metric="ari_m0_m1",
        ylabel="ARI",
        title=("Estabilidad M0-M1 mediante ARI"),
        output_path=ari_path,
    )

    save_stability_plot(
        stability=stability,
        metric="nmi_m0_m1",
        ylabel="NMI",
        title=("Estabilidad M0-M1 mediante NMI"),
        output_path=nmi_path,
    )

    write_report(
        path=report_path,
        run_id=run_id,
        git_info=git_info,
        rook_qa=rook_qa,
        elbow_summary=elbow_summary,
        selection_table=selection_table,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.5a",
        "created_utc": (datetime.now(UTC).isoformat()),
        "methodology": {
            "primary_scenario": "M0",
            "sensitivity_scenario": "M1",
            "k_values": K_VALUES,
            "internal_metrics": [
                "silhouette",
                "davies_bouldin",
            ],
            "wss_elbow_method": (
                "maximum perpendicular distance to normalized endpoint chord"
            ),
            "spatial_connectivity": ("Rook fragmentation excess"),
            "scenario_stability": [
                "ARI",
                "NMI",
            ],
            "automatic_final_k": False,
        },
        "source_runs": {
            (f"{scenario}_{method}"): source["run_id"]
            for (
                scenario,
                method,
            ), source in SOURCES.items()
        },
        "rook_qa": rook_qa,
        "wss_elbows": (elbow_summary.to_dict(orient="records")),
        "high_priority_k": (high_priority),
        "status": "PASS",
        "git": git_info,
    }

    write_json(
        metadata_path,
        metadata,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.5a",
        "title": ("Diagnóstico multicriterio para selección de K"),
        "status": "PASS",
        "git_commit": (git_info["commit"]),
        "git_branch": (git_info["branch"]),
        "artifacts": {
            "all_metrics": (relative_path(long_metrics_path)),
            "connectivity": (relative_path(connectivity_path)),
            "scenario_stability": (relative_path(stability_path)),
            "wss_elbows": (relative_path(elbow_summary_path)),
            "wss_elbow_diagnostics": (relative_path(elbow_diagnostics_path)),
            "k_multicriteria": (relative_path(selection_path)),
            "silhouette_plot": (relative_path(silhouette_path)),
            "davies_bouldin_plot": (relative_path(db_path)),
            "wss_plot": (relative_path(wss_path)),
            "ari_plot": (relative_path(ari_path)),
            "nmi_plot": (relative_path(nmi_path)),
            "metadata": (relative_path(metadata_path)),
            "report": (relative_path(report_path)),
        },
    }

    write_json(
        manifest_path,
        manifest,
    )

    print()
    print("RESULTADO")
    print("=========")
    print("Estado diagnóstico: PASS")
    print("K final seleccionado: NO")
    print("Siguiente paso: revisión cartográfica de los K priorizados.")

    print()
    print("RUN REGISTRADO")
    print("==============")
    print(f"Run ID: {run_id}")
    print(f"Tabla multicriterio: {selection_path}")
    print(f"Estabilidad: {stability_path}")
    print(f"Fragmentación: {connectivity_path}")
    print(f"Codos WSS: {elbow_summary_path}")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
