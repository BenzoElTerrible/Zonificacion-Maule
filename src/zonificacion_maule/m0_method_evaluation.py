import json
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment

from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from zonificacion_maule.era5 import get_git_info


ROOT = Path(__file__).resolve().parents[2]

ACT23_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_3"
)

ACT24_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_4"
)

ACT25_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_5"
)

PROCESSED_ROOT = (
    ROOT / "data" / "processed" / "m0" / "act_3_1"
)

RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe3" / "act_3_1"
)

# Producto espacial canónico de Act. 1.1.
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


def latest_pass_metadata(
    root,
    prefix,
    activity,
):
    candidates = []

    for path in root.glob(
        f"{prefix}*/metadata.json"
    ):
        with open(
            path,
            encoding="utf-8",
        ) as file:
            metadata = json.load(file)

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
            f"No existe run PASS de actividad {activity}"
        )

    return max(
        candidates,
        key=lambda item: item[0],
    )


# ============================================================
# RESOLVER TRAZABILIDAD DESDE 2.5
# ============================================================

def resolve_sources():
    (
        _mtime,
        act25_metadata_path,
        act25,
    ) = latest_pass_metadata(
        ACT25_RUNS_ROOT,
        "m0_k_selection_",
        "2.5",
    )

    selected_k = int(
        act25["selected_k"]
    )

    expected_rows = int(
        act25["expected_rows"]
    )

    source_runs = (
        act25["source_runs"]
    )

    hac_run = source_runs["hac"]
    skater_run = source_runs["skater"]
    pca_run = source_runs["pca"]

    hac_metadata_path = (
        ACT23_RUNS_ROOT
        / hac_run
        / "metadata.json"
    )

    skater_metadata_path = (
        ACT24_RUNS_ROOT
        / skater_run
        / "metadata.json"
    )

    if not hac_metadata_path.exists():
        raise FileNotFoundError(
            hac_metadata_path
        )

    if not skater_metadata_path.exists():
        raise FileNotFoundError(
            skater_metadata_path
        )

    with open(
        hac_metadata_path,
        encoding="utf-8",
    ) as file:
        hac = json.load(file)

    with open(
        skater_metadata_path,
        encoding="utf-8",
    ) as file:
        skater = json.load(file)

    if hac.get("status") != "PASS":
        raise RuntimeError(
            "El run HAC usado por 2.5 no es PASS."
        )

    if skater.get("status") != "PASS":
        raise RuntimeError(
            "El run SKATER usado por 2.5 no es PASS."
        )

    if hac["source_run"] != pca_run:
        raise RuntimeError(
            "HAC no proviene del PCA declarado por 2.5."
        )

    if skater["source_run"] != pca_run:
        raise RuntimeError(
            "SKATER no proviene del PCA declarado por 2.5."
        )

    if int(hac["input_qa"]["rows"]) != expected_rows:
        raise RuntimeError(
            "HAC no conserva el dominio de 2.5."
        )

    if int(skater["input_qa"]["rows"]) != expected_rows:
        raise RuntimeError(
            "SKATER no conserva el dominio de 2.5."
        )

    hac_k_values = [
        int(k)
        for k in hac["method"]["k_values"]
    ]

    skater_k_values = [
        int(k)
        for k in skater["method"]["k_values"]
    ]

    if selected_k not in hac_k_values:
        raise RuntimeError(
            "K* no existe en las soluciones HAC."
        )

    if selected_k not in skater_k_values:
        raise RuntimeError(
            "K* no existe en las soluciones SKATER."
        )

    hac_labels_path = (
        ROOT / hac["labels_parquet"]
    )

    skater_labels_path = (
        ROOT / skater["labels_parquet"]
    )

    hac_metrics_path = (
        ROOT / hac["metrics_file"]
    )

    skater_metrics_path = (
        ROOT / skater["metrics_file"]
    )

    for path in [
        hac_labels_path,
        skater_labels_path,
        hac_metrics_path,
        skater_metrics_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    return {
        "act25_metadata_path": (
            act25_metadata_path
        ),
        "act25": act25,
        "selected_k": selected_k,
        "expected_rows": expected_rows,
        "pca_run": pca_run,
        "hac": {
            "run_id": hac_run,
            "metadata": hac,
            "labels_path": hac_labels_path,
            "metrics_path": hac_metrics_path,
        },
        "skater": {
            "run_id": skater_run,
            "metadata": skater,
            "labels_path": skater_labels_path,
            "metrics_path": skater_metrics_path,
        },
    }


# ============================================================
# LABELS
# ============================================================

def load_labels(source):
    k = source["selected_k"]

    hac_column = f"hac_k{k}"
    skater_column = f"skater_k{k}"

    hac = pd.read_parquet(
        source["hac"]["labels_path"],
        columns=[
            "pixel_id",
            hac_column,
        ],
    )

    skater = pd.read_parquet(
        source["skater"]["labels_path"],
        columns=[
            "pixel_id",
            skater_column,
        ],
    )

    hac["pixel_id"] = (
        hac["pixel_id"].astype(str)
    )

    skater["pixel_id"] = (
        skater["pixel_id"].astype(str)
    )

    if hac["pixel_id"].duplicated().any():
        raise RuntimeError(
            "HAC contiene pixel_id duplicados."
        )

    if skater["pixel_id"].duplicated().any():
        raise RuntimeError(
            "SKATER contiene pixel_id duplicados."
        )

    hac_ids = set(
        hac["pixel_id"]
    )

    skater_ids = set(
        skater["pixel_id"]
    )

    if hac_ids != skater_ids:
        raise RuntimeError(
            "HAC y SKATER no contienen "
            "exactamente los mismos pixel_id."
        )

    merged = hac.merge(
        skater,
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    merged = (
        merged
        .sort_values("pixel_id")
        .reset_index(drop=True)
    )

    expected_rows = (
        source["expected_rows"]
    )

    if len(merged) != expected_rows:
        raise RuntimeError(
            "La unión HAC/SKATER no conserva "
            "el dominio de 2.5."
        )

    if merged.isna().any().any():
        raise RuntimeError(
            "Existen valores faltantes en labels."
        )

    if (
        merged[hac_column].nunique()
        != k
    ):
        raise RuntimeError(
            "HAC no contiene exactamente K* clusters."
        )

    if (
        merged[skater_column].nunique()
        != k
    ):
        raise RuntimeError(
            "SKATER no contiene exactamente K* clusters."
        )

    return (
        merged,
        hac_column,
        skater_column,
    )


# ============================================================
# MÉTRICAS INTERNAS YA CALCULADAS EN OE2
# ============================================================

def load_selected_metrics(
    source,
):
    k = source["selected_k"]

    rows = {}

    for method in [
        "hac",
        "skater",
    ]:
        table = pd.read_csv(
            source[method][
                "metrics_path"
            ]
        )

        selected = table[
            table["k"].astype(int)
            == k
        ]

        if len(selected) != 1:
            raise RuntimeError(
                f"{method}: no existe una única "
                f"fila para K={k}."
            )

        rows[method] = (
            selected.iloc[0]
        )

    return rows


# ============================================================
# HUNGARIAN + CONCORDANCIA
# ============================================================

def align_labels_hungarian(
    reference,
    candidate,
):
    contingency = pd.crosstab(
        pd.Series(
            reference,
            name="hac",
        ),
        pd.Series(
            candidate,
            name="skater",
        ),
    )

    matrix = contingency.to_numpy()

    row_ind, col_ind = (
        linear_sum_assignment(
            -matrix
        )
    )

    mapping = {}

    for row, col in zip(
        row_ind,
        col_ind,
    ):
        hac_label = int(
            contingency.index[row]
        )

        skater_label = int(
            contingency.columns[col]
        )

        mapping[
            skater_label
        ] = hac_label

    aligned = np.array(
        [
            mapping[int(label)]
            for label in candidate
        ],
        dtype=int,
    )

    return (
        aligned,
        mapping,
        contingency,
    )


def evaluate_methods(
    labels,
    hac_column,
    skater_column,
    source,
):
    hac = labels[
        hac_column
    ].to_numpy(
        dtype=int
    )

    skater = labels[
        skater_column
    ].to_numpy(
        dtype=int
    )

    ari = float(
        adjusted_rand_score(
            hac,
            skater,
        )
    )

    nmi = float(
        normalized_mutual_info_score(
            hac,
            skater,
        )
    )

    (
        skater_aligned,
        mapping,
        contingency,
    ) = align_labels_hungarian(
        reference=hac,
        candidate=skater,
    )

    agreement = (
        hac
        == skater_aligned
    )

    agreement_count = int(
        agreement.sum()
    )

    disagreement_count = int(
        (~agreement).sum()
    )

    agreement_fraction = float(
        agreement.mean()
    )

    result = labels.copy()

    result = result.rename(
        columns={
            hac_column: "hac_label",
            skater_column: "skater_label",
        }
    )

    result[
        "skater_aligned_to_hac"
    ] = skater_aligned

    result[
        "agreement"
    ] = agreement

    summary = {
        "k": int(
            source["selected_k"]
        ),
        "n_cells": int(
            len(labels)
        ),
        "ari": ari,
        "nmi": nmi,
        "agreement_count": (
            agreement_count
        ),
        "disagreement_count": (
            disagreement_count
        ),
        "agreement_fraction": (
            agreement_fraction
        ),
        "agreement_pct": (
            agreement_fraction
            * 100.0
        ),
    }

    return (
        result,
        summary,
        mapping,
        contingency,
    )


# ============================================================
# PRODUCTO ESPACIAL
# ============================================================

def build_spatial_product(
    comparison,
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
        comparison,
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    if len(spatial) != expected_rows:
        raise RuntimeError(
            "El producto espacial 3.1 no "
            "conserva el dominio analítico."
        )

    if (
        ~spatial.geometry.is_valid
    ).any():
        raise RuntimeError(
            "Producto espacial con "
            "geometrías inválidas."
        )

    return spatial


def save_comparison_map(
    spatial,
    k,
    output_path,
):
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 7),
    )

    spatial.plot(
        column="hac_label",
        categorical=True,
        legend=True,
        edgecolor="black",
        linewidth=0.2,
        ax=axes[0],
    )

    axes[0].set_title(
        f"HAC-Ward — K={k}"
    )

    axes[0].set_axis_off()

    spatial.plot(
        column=(
            "skater_aligned_to_hac"
        ),
        categorical=True,
        legend=True,
        edgecolor="black",
        linewidth=0.2,
        ax=axes[1],
    )

    axes[1].set_title(
        "SKATER — etiquetas alineadas"
    )

    axes[1].set_axis_off()

    disagreement = spatial.copy()

    disagreement[
        "disagreement"
    ] = (
        ~disagreement["agreement"]
    )

    disagreement.plot(
        column="disagreement",
        categorical=True,
        legend=True,
        edgecolor="black",
        linewidth=0.2,
        ax=axes[2],
    )

    axes[2].set_title(
        "Desacuerdo HAC vs SKATER"
    )

    axes[2].set_axis_off()

    fig.suptitle(
        f"Comparación HAC-Ward vs SKATER — K={k}"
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
    summary,
    selected_metrics,
    mapping,
):
    hac_metrics = (
        selected_metrics["hac"]
    )

    skater_metrics = (
        selected_metrics["skater"]
    )

    lines = [
        "# OE3 - Actividad 3.1",
        "",
        "# Evaluación estadística y concordancia",
        "",
        f"Run: `{run_id}`",
        "",
        "## Trazabilidad",
        "",
        (
            f"- K* seleccionado en OE2: "
            f"**{summary['k']}**"
        ),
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
            f"- Celdas comparadas: "
            f"{summary['n_cells']}"
        ),
        "",
        "## Métricas internas recuperadas de OE2",
        "",
        (
            "| Método | Silhouette | "
            "Davies-Bouldin | WSS |"
        ),
        "|---|---:|---:|---:|",
        (
            f"| HAC-Ward "
            f"| {hac_metrics['silhouette']:.4f} "
            f"| {hac_metrics['davies_bouldin']:.4f} "
            f"| {hac_metrics['wss']:.4f} |"
        ),
        (
            f"| SKATER "
            f"| {skater_metrics['silhouette']:.4f} "
            f"| {skater_metrics['davies_bouldin']:.4f} "
            f"| {skater_metrics['wss']:.4f} |"
        ),
        "",
        "## Concordancia",
        "",
        (
            f"- Adjusted Rand Index: "
            f"**{summary['ari']:.4f}**"
        ),
        (
            f"- Normalized Mutual Information: "
            f"**{summary['nmi']:.4f}**"
        ),
        (
            f"- Coincidencia después de "
            f"alineación Hungarian: "
            f"**{summary['agreement_pct']:.2f}%**"
        ),
        (
            f"- Celdas coincidentes: "
            f"{summary['agreement_count']}"
        ),
        (
            f"- Celdas diferentes: "
            f"{summary['disagreement_count']}"
        ),
        "",
        "## Alineación de etiquetas",
        "",
        (
            "La alineación Hungarian se utiliza "
            "únicamente para expresar concordancia "
            "celda a celda y visualizar las "
            "particiones con etiquetas comparables."
        ),
        (
            "ARI y NMI se calculan sobre las "
            "etiquetas originales y son invariantes "
            "a la numeración arbitraria de clusters."
        ),
        "",
        f"- Mapping SKATER → HAC: `{mapping}`",
        "",
        "## Alcance",
        "",
        (
            "Esta actividad cuantifica semejanza "
            "estadística entre las dos particiones. "
            "No determina todavía qué método "
            "constituye la zonificación final."
        ),
        (
            "La coherencia y fragmentación espacial "
            "se evalúan formalmente en la "
            "Actividad 3.2."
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
    print("OE3 - ACTIVIDAD 3.1")
    print("EVALUACIÓN ESTADÍSTICA Y CONCORDANCIA")
    print("=====================================")

    git_info = get_git_info()

    short_commit = (
        git_info["commit"][:7]
        if git_info["commit"]
        else "unknown"
    )

    run_id = (
        f"m0_method_evaluation_"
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
    print("FUENTES")
    print("=======")

    print(
        f"K*: "
        f"{source['selected_k']}"
    )

    print(
        f"Celdas: "
        f"{source['expected_rows']}"
    )

    print(
        f"HAC: "
        f"{source['hac']['run_id']}"
    )

    print(
        f"SKATER: "
        f"{source['skater']['run_id']}"
    )

    print(
        f"PCA: "
        f"{source['pca_run']}"
    )

    (
        labels,
        hac_column,
        skater_column,
    ) = load_labels(
        source
    )

    selected_metrics = (
        load_selected_metrics(
            source
        )
    )

    (
        comparison,
        summary,
        mapping,
        contingency,
    ) = evaluate_methods(
        labels,
        hac_column,
        skater_column,
        source,
    )

    print()
    print("MÉTRICAS INTERNAS EN K*")
    print("=======================")

    print(
        "HAC:"
        f" silhouette="
        f"{selected_metrics['hac']['silhouette']:.6f},"
        f" DB="
        f"{selected_metrics['hac']['davies_bouldin']:.6f},"
        f" WSS="
        f"{selected_metrics['hac']['wss']:.6f}"
    )

    print(
        "SKATER:"
        f" silhouette="
        f"{selected_metrics['skater']['silhouette']:.6f},"
        f" DB="
        f"{selected_metrics['skater']['davies_bouldin']:.6f},"
        f" WSS="
        f"{selected_metrics['skater']['wss']:.6f}"
    )

    print()
    print("CONCORDANCIA")
    print("============")

    print(
        f"ARI: "
        f"{summary['ari']:.6f}"
    )

    print(
        f"NMI: "
        f"{summary['nmi']:.6f}"
    )

    print(
        "Coincidencia Hungarian: "
        f"{summary['agreement_pct']:.2f}%"
    )

    print(
        "Coincidencias: "
        f"{summary['agreement_count']}"
    )

    print(
        "Desacuerdos: "
        f"{summary['disagreement_count']}"
    )

    print(
        f"Mapping SKATER -> HAC: "
        f"{mapping}"
    )

    # --------------------------------------------------------
    # Productos
    # --------------------------------------------------------

    comparison_parquet = (
        data_dir
        / "method_comparison_labels.parquet"
    )

    comparison_csv = (
        data_dir
        / "method_comparison_labels.csv"
    )

    comparison_gpkg = (
        data_dir
        / "method_comparison_labels.gpkg"
    )

    summary_path = (
        run_dir
        / "method_comparison_summary.csv"
    )

    contingency_path = (
        run_dir
        / "contingency_hac_skater.csv"
    )

    mapping_path = (
        run_dir
        / "hungarian_mapping.json"
    )

    map_path = (
        figures_dir
        / "hac_vs_skater.png"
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

    comparison.to_parquet(
        comparison_parquet,
        index=False,
    )

    comparison.to_csv(
        comparison_csv,
        index=False,
    )

    pd.DataFrame(
        [
            {
                **summary,
                "hac_silhouette": float(
                    selected_metrics[
                        "hac"
                    ]["silhouette"]
                ),
                "hac_davies_bouldin": float(
                    selected_metrics[
                        "hac"
                    ]["davies_bouldin"]
                ),
                "hac_wss": float(
                    selected_metrics[
                        "hac"
                    ]["wss"]
                ),
                "skater_silhouette": float(
                    selected_metrics[
                        "skater"
                    ]["silhouette"]
                ),
                "skater_davies_bouldin": float(
                    selected_metrics[
                        "skater"
                    ]["davies_bouldin"]
                ),
                "skater_wss": float(
                    selected_metrics[
                        "skater"
                    ]["wss"]
                ),
            }
        ]
    ).to_csv(
        summary_path,
        index=False,
    )

    contingency.to_csv(
        contingency_path
    )

    write_json(
        mapping_path,
        {
            str(key): int(value)
            for key, value
            in mapping.items()
        },
    )

    spatial = build_spatial_product(
        comparison,
        source["expected_rows"],
    )

    if comparison_gpkg.exists():
        comparison_gpkg.unlink()

    spatial.to_file(
        comparison_gpkg,
        driver="GPKG",
    )

    save_comparison_map(
        spatial,
        source["selected_k"],
        map_path,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE3",
        "activity": "3.1",
        "created_utc": (
            datetime.now(UTC).isoformat()
        ),
        "selected_k": (
            source["selected_k"]
        ),
        "expected_rows": (
            source["expected_rows"]
        ),
        "source_runs": {
            "k_selection": (
                source["act25"]["run_id"]
            ),
            "hac": (
                source["hac"]["run_id"]
            ),
            "skater": (
                source["skater"]["run_id"]
            ),
            "pca": (
                source["pca_run"]
            ),
        },
        "metrics_reused_from_oe2": True,
        "comparison": summary,
        "hungarian_mapping": {
            str(key): int(value)
            for key, value
            in mapping.items()
        },
        "status": "PASS",
        "git": git_info,
        "comparison_labels": (
            relative_path(
                comparison_parquet
            )
        ),
        "comparison_gpkg": (
            relative_path(
                comparison_gpkg
            )
        ),
        "summary_file": (
            relative_path(
                summary_path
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
        summary,
        selected_metrics,
        mapping,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE3",
        "activity": "3.1",
        "title": (
            "Evaluación estadística "
            "HAC-Ward vs SKATER"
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
            "comparison_parquet": (
                relative_path(
                    comparison_parquet
                )
            ),
            "comparison_csv": (
                relative_path(
                    comparison_csv
                )
            ),
            "comparison_gpkg": (
                relative_path(
                    comparison_gpkg
                )
            ),
            "summary": (
                relative_path(
                    summary_path
                )
            ),
            "contingency": (
                relative_path(
                    contingency_path
                )
            ),
            "hungarian_mapping": (
                relative_path(
                    mapping_path
                )
            ),
            "comparison_map": (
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
    print("RESULTADO")
    print("=========")
    print("Estado: PASS")

    print(
        f"K*: "
        f"{source['selected_k']}"
    )

    print(
        f"Celdas: "
        f"{len(comparison)}"
    )

    print(
        f"ARI: "
        f"{summary['ari']:.6f}"
    )

    print(
        f"NMI: "
        f"{summary['nmi']:.6f}"
    )

    print(
        "Coincidencia: "
        f"{summary['agreement_pct']:.2f}%"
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
    print(
        f"Labels: {comparison_parquet}"
    )
    print(
        f"GeoPackage: {comparison_gpkg}"
    )
    print(
        f"Resumen: {summary_path}"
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
