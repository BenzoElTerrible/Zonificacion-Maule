import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from zonificacion_maule.config import CLUSTER_K_VALUES
from zonificacion_maule.era5 import get_git_info


ROOT = Path(__file__).resolve().parents[2]

HAC_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_3"
)

SKATER_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_4"
)

RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_5"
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


def resolve_latest_pass(
    root,
    prefix,
    activity,
):
    candidates = []

    for metadata_path in root.glob(
        f"{prefix}*/metadata.json"
    ):
        with open(
            metadata_path,
            encoding="utf-8",
        ) as file:
            metadata = json.load(file)

        if metadata.get("status") != "PASS":
            continue

        if metadata.get("activity") != activity:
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
            f"No existe run PASS para {activity}"
        )

    return max(
        candidates,
        key=lambda item: item[0],
    )


# ============================================================
# FUENTES HAC + SKATER
# ============================================================

def resolve_sources():
    (
        _hac_mtime,
        hac_metadata_path,
        hac_metadata,
    ) = resolve_latest_pass(
        HAC_RUNS_ROOT,
        "m0_hac_",
        "2.3",
    )

    (
        _skater_mtime,
        skater_metadata_path,
        skater_metadata,
    ) = resolve_latest_pass(
        SKATER_RUNS_ROOT,
        "m0_skater_",
        "2.4",
    )

    if (
        hac_metadata["source_run"]
        != skater_metadata["source_run"]
    ):
        raise RuntimeError(
            "HAC y SKATER no provienen "
            "del mismo run PCA."
        )

    hac_rows = int(
        hac_metadata["input_qa"]["rows"]
    )

    skater_rows = int(
        skater_metadata["input_qa"]["rows"]
    )

    if hac_rows != skater_rows:
        raise RuntimeError(
            "HAC y SKATER no contienen "
            "el mismo número de celdas."
        )

    hac_k = [
        int(k)
        for k in hac_metadata[
            "method"
        ]["k_values"]
    ]

    skater_k = [
        int(k)
        for k in skater_metadata[
            "method"
        ]["k_values"]
    ]

    if hac_k != skater_k:
        raise RuntimeError(
            "HAC y SKATER no evaluaron "
            "el mismo rango de K."
        )

    configured_k = [
        int(k)
        for k in CLUSTER_K_VALUES
    ]

    if hac_k != configured_k:
        raise RuntimeError(
            "Los runs no corresponden "
            "al rango K configurado actualmente."
        )

    hac_metrics_path = (
        ROOT
        / hac_metadata["metrics_file"]
    )

    skater_metrics_path = (
        ROOT
        / skater_metadata["metrics_file"]
    )

    if not hac_metrics_path.exists():
        raise FileNotFoundError(
            hac_metrics_path
        )

    if not skater_metrics_path.exists():
        raise FileNotFoundError(
            skater_metrics_path
        )

    return {
        "pca_run": hac_metadata["source_run"],
        "expected_rows": hac_rows,
        "k_values": hac_k,
        "hac": {
            "run_id": hac_metadata["run_id"],
            "metadata_path": hac_metadata_path,
            "metadata": hac_metadata,
            "metrics_path": hac_metrics_path,
        },
        "skater": {
            "run_id": skater_metadata["run_id"],
            "metadata_path": skater_metadata_path,
            "metadata": skater_metadata,
            "metrics_path": skater_metrics_path,
        },
    }


# ============================================================
# MÉTRICAS
# ============================================================

def load_metrics(source):
    required = {
        "k",
        "silhouette",
        "davies_bouldin",
        "wss",
        "min_cluster_size",
        "max_cluster_size",
        "singleton_clusters",
    }

    result = {}

    expected_k = source["k_values"]

    for method in [
        "hac",
        "skater",
    ]:
        table = pd.read_csv(
            source[method]["metrics_path"]
        )

        missing = (
            required
            - set(table.columns)
        )

        if missing:
            raise RuntimeError(
                f"{method}: faltan columnas "
                f"{sorted(missing)}"
            )

        table = (
            table
            .sort_values("k")
            .reset_index(drop=True)
        )

        observed_k = (
            table["k"]
            .astype(int)
            .tolist()
        )

        if observed_k != expected_k:
            raise RuntimeError(
                f"{method}: rango K inconsistente."
            )

        result[method] = table

    return result


# ============================================================
# CODO WSS
# ============================================================

def build_elbow_diagnostic(
    table,
    method,
):
    ordered = (
        table[
            [
                "k",
                "wss",
            ]
        ]
        .copy()
        .sort_values("k")
        .reset_index(drop=True)
    )

    x = ordered[
        "k"
    ].to_numpy(dtype=float)

    y = ordered[
        "wss"
    ].to_numpy(dtype=float)

    x_range = (
        x.max() - x.min()
    )

    y_range = (
        y.max() - y.min()
    )

    if x_range == 0:
        raise RuntimeError(
            "Rango K nulo."
        )

    if y_range == 0:
        raise RuntimeError(
            f"{method}: WSS no presenta variación."
        )

    xn = (
        (x - x.min())
        / x_range
    )

    yn = (
        (y - y.min())
        / y_range
    )

    x1 = float(xn[0])
    y1 = float(yn[0])

    x2 = float(xn[-1])
    y2 = float(yn[-1])

    denominator = float(
        np.hypot(
            y2 - y1,
            x2 - x1,
        )
    )

    distances = np.abs(
        (
            (y2 - y1) * xn
            - (x2 - x1) * yn
            + x2 * y1
            - y2 * x1
        )
        / denominator
    )

    ordered[
        "normalized_k"
    ] = xn

    ordered[
        "normalized_wss"
    ] = yn

    ordered[
        "elbow_distance"
    ] = distances

    max_distance = float(
        ordered[
            "elbow_distance"
        ].max()
    )

    elbow_candidates = (
        ordered[
            np.isclose(
                ordered[
                    "elbow_distance"
                ],
                max_distance,
            )
        ]
        .sort_values("k")
    )

    elbow_k = int(
        elbow_candidates.iloc[0][
            "k"
        ]
    )

    ordered[
        "method"
    ] = method

    ordered[
        "selected_elbow"
    ] = (
        ordered["k"]
        == elbow_k
    )

    return (
        ordered,
        elbow_k,
    )


# ============================================================
# TABLA MULTICRITERIO
# ============================================================

def build_selection_table(
    metrics,
    elbows,
):
    hac = metrics[
        "hac"
    ].set_index("k")

    skater = metrics[
        "skater"
    ].set_index("k")

    k_values = sorted(
        set(hac.index)
        & set(skater.index)
    )

    result = pd.DataFrame(
        {
            "k": k_values,
        }
    )

    for method, table in [
        ("hac", hac),
        ("skater", skater),
    ]:
        result[
            f"{method}_silhouette"
        ] = result["k"].map(
            table["silhouette"]
        )

        result[
            f"{method}_davies_bouldin"
        ] = result["k"].map(
            table[
                "davies_bouldin"
            ]
        )

        result[
            f"{method}_wss"
        ] = result["k"].map(
            table["wss"]
        )

        result[
            f"{method}_min_cluster_size"
        ] = result["k"].map(
            table[
                "min_cluster_size"
            ]
        )

        result[
            f"{method}_max_cluster_size"
        ] = result["k"].map(
            table[
                "max_cluster_size"
            ]
        )

        result[
            f"{method}_singletons"
        ] = result["k"].map(
            table[
                "singleton_clusters"
            ]
        )

    # --------------------------------------------------------
    # Rankings internos
    # --------------------------------------------------------

    result[
        "rank_hac_silhouette"
    ] = result[
        "hac_silhouette"
    ].rank(
        ascending=False,
        method="min",
    )

    result[
        "rank_hac_davies_bouldin"
    ] = result[
        "hac_davies_bouldin"
    ].rank(
        ascending=True,
        method="min",
    )

    result[
        "rank_skater_silhouette"
    ] = result[
        "skater_silhouette"
    ].rank(
        ascending=False,
        method="min",
    )

    result[
        "rank_skater_davies_bouldin"
    ] = result[
        "skater_davies_bouldin"
    ].rank(
        ascending=True,
        method="min",
    )

    # --------------------------------------------------------
    # Evidencia WSS
    # --------------------------------------------------------

    result[
        "distance_hac_elbow"
    ] = (
        result["k"]
        - elbows["hac"]
    ).abs()

    result[
        "distance_skater_elbow"
    ] = (
        result["k"]
        - elbows["skater"]
    ).abs()

    result[
        "rank_hac_elbow"
    ] = result[
        "distance_hac_elbow"
    ].rank(
        ascending=True,
        method="min",
    )

    result[
        "rank_skater_elbow"
    ] = result[
        "distance_skater_elbow"
    ].rank(
        ascending=True,
        method="min",
    )

    rank_columns = [
        "rank_hac_silhouette",
        "rank_hac_davies_bouldin",
        "rank_skater_silhouette",
        "rank_skater_davies_bouldin",
        "rank_hac_elbow",
        "rank_skater_elbow",
    ]

    # Consenso de rankings:
    # evita mezclar directamente escalas distintas.
    result[
        "mean_evidence_rank"
    ] = result[
        rank_columns
    ].mean(
        axis=1
    )

    result[
        "total_elbow_distance"
    ] = (
        result[
            "distance_hac_elbow"
        ]
        + result[
            "distance_skater_elbow"
        ]
    )

    # --------------------------------------------------------
    # Tamaños
    # --------------------------------------------------------

    result[
        "total_singletons"
    ] = (
        result[
            "hac_singletons"
        ]
        + result[
            "skater_singletons"
        ]
    )

    result[
        "worst_min_cluster_size"
    ] = result[
        [
            "hac_min_cluster_size",
            "skater_min_cluster_size",
        ]
    ].min(
        axis=1
    )

    result[
        "hac_imbalance_ratio"
    ] = (
        result[
            "hac_max_cluster_size"
        ]
        / result[
            "hac_min_cluster_size"
        ]
    )

    result[
        "skater_imbalance_ratio"
    ] = (
        result[
            "skater_max_cluster_size"
        ]
        / result[
            "skater_min_cluster_size"
        ]
    )

    result[
        "eligible_no_singletons"
    ] = (
        result[
            "total_singletons"
        ]
        == 0
    )

    return result


def select_k(
    selection_table,
):
    eligible = selection_table[
        selection_table[
            "eligible_no_singletons"
        ]
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            "Ningún K quedó libre "
            "de clusters singleton."
        )

    # Regla reproducible:
    # 1) menor rango medio de evidencia;
    # 2) menor distancia total a codos WSS;
    # 3) menor K como desempate parsimonioso.
    ordered = eligible.sort_values(
        [
            "mean_evidence_rank",
            "total_elbow_distance",
            "k",
        ],
        ascending=[
            True,
            True,
            True,
        ],
    )

    selected = ordered.iloc[0]

    return (
        int(selected["k"]),
        selected,
        ordered,
    )


# ============================================================
# FIGURAS
# ============================================================

def save_comparison_plot(
    metrics,
    column,
    ylabel,
    title,
    output_path,
    selected_k,
):
    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for method in [
        "hac",
        "skater",
    ]:
        table = metrics[
            method
        ]

        ax.plot(
            table["k"],
            table[column],
            marker="o",
            label=method.upper(),
        )

    ax.axvline(
        selected_k,
        linestyle="--",
        label=f"K* = {selected_k}",
    )

    ax.set_xticks(
        metrics[
            "hac"
        ]["k"]
    )

    ax.set_xlabel(
        "Número de zonas K"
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

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_wss_plot(
    metrics,
    elbows,
    selected_k,
    output_path,
):
    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for method in [
        "hac",
        "skater",
    ]:
        table = metrics[
            method
        ]

        ax.plot(
            table["k"],
            table["wss"],
            marker="o",
            label=method.upper(),
        )

        ax.axvline(
            elbows[method],
            linestyle=":",
            label=(
                f"Codo {method.upper()} "
                f"K={elbows[method]}"
            ),
        )

    ax.axvline(
        selected_k,
        linestyle="--",
        label=f"K* = {selected_k}",
    )

    ax.set_xticks(
        metrics[
            "hac"
        ]["k"]
    )

    ax.set_xlabel(
        "Número de zonas K"
    )

    ax.set_ylabel(
        "Within-cluster sum of squares"
    )

    ax.set_title(
        "WSS y selección común de K"
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend()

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
    elbows,
    selection_table,
    selected_k,
):
    row = (
        selection_table[
            selection_table["k"]
            == selected_k
        ]
        .iloc[0]
    )

    lines = [
        "# OE2 - Actividad 2.5",
        "",
        "# Selección multicriterio del número de zonas",
        "",
        f"Run: `{run_id}`",
        "",
        "## Fuentes",
        "",
        (
            f"- HAC-Ward: "
            f"`{source['hac']['run_id']}`"
        ),
        (
            f"- SKATER: "
            f"`{source['skater']['run_id']}`"
        ),
        (
            f"- PCA común: "
            f"`{source['pca_run']}`"
        ),
        (
            f"- Celdas: "
            f"{source['expected_rows']}"
        ),
        "",
        "## Evidencia utilizada",
        "",
        "- Silhouette de HAC-Ward.",
        "- Davies-Bouldin de HAC-Ward.",
        "- Silhouette de SKATER.",
        "- Davies-Bouldin de SKATER.",
        "- Codo WSS de HAC-Ward.",
        "- Codo WSS de SKATER.",
        "- Revisión de tamaños y singletons.",
        "",
        (
            "Las métricas brutas no se suman "
            "directamente porque poseen escalas "
            "y orientaciones diferentes. "
            "Se utiliza consenso de rankings."
        ),
        "",
        "## Codos WSS",
        "",
        f"- HAC-Ward: K={elbows['hac']}.",
        f"- SKATER: K={elbows['skater']}.",
        "",
        "## Regla de selección",
        "",
        (
            "Se excluyen soluciones con clusters "
            "singleton. Entre las restantes se "
            "selecciona primero el menor rango "
            "medio de evidencia; luego la menor "
            "distancia total a ambos codos WSS; "
            "si persiste un empate se prefiere "
            "el menor K por parsimonia."
        ),
        "",
        "## Decisión",
        "",
        f"**K* = {selected_k}**",
        "",
        (
            f"- Rango medio de evidencia: "
            f"{row['mean_evidence_rank']:.3f}"
        ),
        (
            f"- Distancia total a codos: "
            f"{int(row['total_elbow_distance'])}"
        ),
        (
            f"- HAC Silhouette: "
            f"{row['hac_silhouette']:.4f}"
        ),
        (
            f"- HAC Davies-Bouldin: "
            f"{row['hac_davies_bouldin']:.4f}"
        ),
        (
            f"- SKATER Silhouette: "
            f"{row['skater_silhouette']:.4f}"
        ),
        (
            f"- SKATER Davies-Bouldin: "
            f"{row['skater_davies_bouldin']:.4f}"
        ),
        (
            f"- Tamaño mínimo HAC: "
            f"{int(row['hac_min_cluster_size'])}"
        ),
        (
            f"- Tamaño mínimo SKATER: "
            f"{int(row['skater_min_cluster_size'])}"
        ),
        (
            f"- Singletons totales: "
            f"{int(row['total_singletons'])}"
        ),
        "",
        (
            "La selección de K no determina "
            "todavía qué método será la "
            "zonificación final. HAC-Ward y "
            "SKATER pasan a OE3 con el mismo K."
        ),
        "",
        "**PASS**",
        "",
    ]

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# MAIN
# ============================================================

def main():
    print()
    print("OE2 - ACTIVIDAD 2.5")
    print("SELECCIÓN MULTICRITERIO DE K")
    print("============================")

    git_info = get_git_info()

    short_commit = (
        git_info["commit"][:7]
        if git_info["commit"]
        else "unknown"
    )

    run_id = (
        f"m0_k_selection_{short_commit}"
    )

    run_dir = (
        RUNS_ROOT / run_id
    )

    figures_dir = (
        run_dir / "figures"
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
    print("FUENTES")
    print("=======")
    print(
        f"HAC: {source['hac']['run_id']}"
    )
    print(
        f"SKATER: {source['skater']['run_id']}"
    )
    print(
        f"PCA común: {source['pca_run']}"
    )
    print(
        f"Celdas: {source['expected_rows']}"
    )
    print(
        "K evaluados: "
        + ", ".join(
            str(k)
            for k in source["k_values"]
        )
    )

    metrics = load_metrics(
        source
    )

    hac_elbow_table, hac_elbow = (
        build_elbow_diagnostic(
            metrics["hac"],
            "hac",
        )
    )

    skater_elbow_table, skater_elbow = (
        build_elbow_diagnostic(
            metrics["skater"],
            "skater",
        )
    )

    elbows = {
        "hac": hac_elbow,
        "skater": skater_elbow,
    }

    print()
    print("CODOS WSS")
    print("=========")
    print(
        f"HAC: K={hac_elbow}"
    )
    print(
        f"SKATER: K={skater_elbow}"
    )

    selection_table = (
        build_selection_table(
            metrics,
            elbows,
        )
    )

    (
        selected_k,
        selected_row,
        ordered_candidates,
    ) = select_k(
        selection_table
    )

    print()
    print("TABLA MULTICRITERIO")
    print("===================")

    display_columns = [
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

    print(
        selection_table[
            display_columns
        ].to_string(
            index=False
        )
    )

    print()
    print("RANKING FINAL")
    print("=============")

    print(
        ordered_candidates[
            [
                "k",
                "mean_evidence_rank",
                "total_elbow_distance",
                "worst_min_cluster_size",
                "total_singletons",
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Salidas
    # --------------------------------------------------------

    summary_path = (
        run_dir
        / "k_selection_summary.csv"
    )

    decision_path = (
        run_dir
        / "k_selection_decision.json"
    )

    elbow_path = (
        run_dir
        / "wss_elbows.csv"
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

    silhouette_path = (
        figures_dir
        / "silhouette_comparison.png"
    )

    db_path = (
        figures_dir
        / "davies_bouldin_comparison.png"
    )

    wss_path = (
        figures_dir
        / "wss_comparison.png"
    )

    selection_table.to_csv(
        summary_path,
        index=False,
    )

    elbow_table = pd.concat(
        [
            hac_elbow_table,
            skater_elbow_table,
        ],
        ignore_index=True,
    )

    elbow_table.to_csv(
        elbow_path,
        index=False,
    )

    decision = {
        "selected_k": selected_k,
        "status": "PASS",
        "selection_rule": {
            "singleton_filter": True,
            "primary": (
                "minimum mean rank across "
                "HAC/SKATER Silhouette, "
                "Davies-Bouldin and "
                "distance to WSS elbow"
            ),
            "tie_break_1": (
                "minimum total distance "
                "to HAC and SKATER elbows"
            ),
            "tie_break_2": (
                "smaller K for parsimony"
            ),
        },
        "wss_elbows": elbows,
        "selected_evidence": {
            key: (
                bool(value)
                if isinstance(
                    value,
                    (np.bool_, bool),
                )
                else (
                    int(value)
                    if isinstance(
                        value,
                        (np.integer,),
                    )
                    else (
                        float(value)
                        if isinstance(
                            value,
                            (np.floating,),
                        )
                        else value
                    )
                )
            )
            for key, value
            in selected_row.to_dict().items()
        },
        "source_runs": {
            "hac": source["hac"]["run_id"],
            "skater": (
                source["skater"]["run_id"]
            ),
            "pca": source["pca_run"],
        },
    }

    write_json(
        decision_path,
        decision,
    )

    save_comparison_plot(
        metrics,
        "silhouette",
        "Silhouette",
        "Silhouette por método",
        silhouette_path,
        selected_k,
    )

    save_comparison_plot(
        metrics,
        "davies_bouldin",
        "Davies-Bouldin",
        "Davies-Bouldin por método",
        db_path,
        selected_k,
    )

    save_wss_plot(
        metrics,
        elbows,
        selected_k,
        wss_path,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.5",
        "created_utc": (
            datetime.now(UTC).isoformat()
        ),
        "source_runs": {
            "hac": source["hac"]["run_id"],
            "skater": (
                source["skater"]["run_id"]
            ),
            "pca": source["pca_run"],
        },
        "expected_rows": (
            source["expected_rows"]
        ),
        "k_values": (
            source["k_values"]
        ),
        "wss_elbows": elbows,
        "selected_k": selected_k,
        "status": "PASS",
        "git": git_info,
        "summary_file": (
            relative_path(
                summary_path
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
        elbows,
        selection_table,
        selected_k,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.5",
        "title": (
            "Selección multicriterio "
            "del número de zonas"
        ),
        "status": "PASS",
        "git_commit": (
            git_info["commit"]
        ),
        "git_branch": (
            git_info["branch"]
        ),
        "selected_k": selected_k,
        "artifacts": {
            "summary": (
                relative_path(
                    summary_path
                )
            ),
            "decision": (
                relative_path(
                    decision_path
                )
            ),
            "wss_elbows": (
                relative_path(
                    elbow_path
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
        f"K* seleccionado: {selected_k}"
    )

    print(
        "Rango medio de evidencia: "
        f"{selected_row['mean_evidence_rank']:.3f}"
    )

    print(
        "Codo HAC: "
        f"K={hac_elbow}"
    )

    print(
        "Codo SKATER: "
        f"K={skater_elbow}"
    )

    print(
        "Singletons en K*: "
        f"{int(selected_row['total_singletons'])}"
    )

    print()
    print(
        "HAC vs SKATER: "
        "TODAVÍA NO SE DECIDE"
    )

    print(
        "ARI/NMI/concordancia: "
        "SE CALCULAN EN OE3"
    )

    print()
    print("RUN REGISTRADO")
    print("==============")
    print(f"Run ID: {run_id}")
    print(f"Resumen: {summary_path}")
    print(f"Decisión: {decision_path}")
    print(f"Codos: {elbow_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
