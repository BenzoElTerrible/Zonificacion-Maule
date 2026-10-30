import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from zonificacion_maule.era5 import get_git_info


ROOT = Path(__file__).resolve().parents[2]

ACT21_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_1"
)

PROCESSED_ROOT = (
    ROOT / "data" / "processed" / "m0" / "act_2_2"
)

RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_2"
)

# Parámetro metodológico explícito:
# mínimo número de PCs que explique al menos 90% de la varianza.
VARIANCE_THRESHOLD = 0.90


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
# RESOLVER FUENTE DESDE ACT. 2.1
# ============================================================

def resolve_source():
    candidates = []

    for metadata_path in ACT21_RUNS_ROOT.glob(
        "m0_standardized_*/metadata.json"
    ):
        with open(
            metadata_path,
            encoding="utf-8",
        ) as file:
            metadata = json.load(file)

        if metadata.get("status") != "PASS":
            continue

        if metadata.get("stage") != (
            "selection_and_standardization"
        ):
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
            "No existe un run PASS de selección y "
            "estandarización de la Actividad 2.1."
        )

    (
        _mtime,
        metadata_path,
        metadata,
    ) = max(
        candidates,
        key=lambda item: item[0],
    )

    source_path = (
        ROOT / metadata["standardized_file"]
    )

    if not source_path.exists():
        raise FileNotFoundError(
            f"No existe matriz estandarizada: "
            f"{source_path}"
        )

    selected_features = (
        metadata["selected_features"]
    )

    if not selected_features:
        raise RuntimeError(
            "Act. 2.1 no declaró variables seleccionadas."
        )

    expected_rows = int(
        metadata["input_qa"]["rows"]
    )

    return {
        "metadata_path": metadata_path,
        "metadata": metadata,
        "source_run": metadata["run_id"],
        "source_path": source_path,
        "selected_features": selected_features,
        "expected_rows": expected_rows,
    }


# ============================================================
# CARGA + QA INPUT
# ============================================================

def load_standardized(source):
    path = source["source_path"]
    features = source["selected_features"]

    print()
    print("CARGANDO MATRIZ ESTANDARIZADA")
    print("=============================")
    print(path)

    data = pd.read_parquet(path)

    required = {
        "pixel_id",
        "longitude",
        "latitude",
        *features,
    }

    missing = required - set(data.columns)

    if missing:
        raise RuntimeError(
            f"Faltan columnas requeridas: "
            f"{sorted(missing)}"
        )

    return data


def validate_input(data, source):
    features = source["selected_features"]
    expected_rows = source["expected_rows"]

    values = data[features]

    means = values.mean()
    stds = values.std(ddof=0)

    qa = {
        "rows": int(len(data)),
        "unique_pixels": int(
            data["pixel_id"].nunique()
        ),
        "features": int(len(features)),
        "missing_values": int(
            values.isna().sum().sum()
        ),
        "infinite_values": int(
            np.isinf(
                values.to_numpy()
            ).sum()
        ),
        "duplicated_pixels": int(
            data["pixel_id"].duplicated().sum()
        ),
        "max_abs_feature_mean": float(
            means.abs().max()
        ),
        "max_abs_std_deviation_from_one": float(
            (stds - 1.0).abs().max()
        ),
    }

    if qa["rows"] != expected_rows:
        raise RuntimeError(
            "La matriz PCA no conserva el número "
            f"esperado de celdas: "
            f"{qa['rows']} != {expected_rows}"
        )

    if qa["unique_pixels"] != expected_rows:
        raise RuntimeError(
            "El número de pixel_id únicos no coincide "
            "con el dominio de entrada."
        )

    if qa["missing_values"] != 0:
        raise RuntimeError(
            "Existen valores faltantes."
        )

    if qa["infinite_values"] != 0:
        raise RuntimeError(
            "Existen valores infinitos."
        )

    if qa["duplicated_pixels"] != 0:
        raise RuntimeError(
            "Existen pixel_id duplicados."
        )

    # La entrada a PCA debe seguir estandarizada.
    if qa["max_abs_feature_mean"] > 1e-10:
        raise RuntimeError(
            "Las variables de entrada ya no tienen "
            "media aproximadamente cero."
        )

    if (
        qa["max_abs_std_deviation_from_one"]
        > 1e-10
    ):
        raise RuntimeError(
            "Las variables de entrada ya no tienen "
            "desviación estándar aproximadamente uno."
        )

    return qa


# ============================================================
# PCA
# ============================================================

def fit_pca(data, features):
    x = data[features].to_numpy()

    pca = PCA(
        svd_solver="full",
        whiten=False,
    )

    scores_array = pca.fit_transform(x)

    explained_ratio = (
        pca.explained_variance_ratio_
    )

    cumulative_ratio = np.cumsum(
        explained_ratio
    )

    n_components_selected = int(
        np.searchsorted(
            cumulative_ratio,
            VARIANCE_THRESHOLD,
        )
        + 1
    )

    component_names = [
        f"PC{i}"
        for i in range(
            1,
            len(features) + 1,
        )
    ]

    selected_components = (
        component_names[
            :n_components_selected
        ]
    )

    explained = pd.DataFrame(
        {
            "component": component_names,
            "explained_variance": (
                pca.explained_variance_
            ),
            "explained_variance_ratio": (
                explained_ratio
            ),
            "explained_variance_pct": (
                explained_ratio * 100.0
            ),
            "cumulative_variance_ratio": (
                cumulative_ratio
            ),
            "cumulative_variance_pct": (
                cumulative_ratio * 100.0
            ),
            "selected": [
                i < n_components_selected
                for i in range(
                    len(component_names)
                )
            ],
        }
    )

    loadings = pd.DataFrame(
        pca.components_.T,
        index=features,
        columns=component_names,
    )

    scores_all = data[
        [
            "pixel_id",
            "longitude",
            "latitude",
        ]
    ].copy()

    scores_all[
        component_names
    ] = scores_array

    scores_selected = scores_all[
        [
            "pixel_id",
            "longitude",
            "latitude",
            *selected_components,
        ]
    ].copy()

    return {
        "pca": pca,
        "explained": explained,
        "loadings": loadings,
        "scores_all": scores_all,
        "scores_selected": scores_selected,
        "selected_components": (
            selected_components
        ),
        "n_components_selected": (
            n_components_selected
        ),
    }


# ============================================================
# QA PCA
# ============================================================

def validate_pca(
    result,
    expected_rows,
):
    component_columns = (
        result["selected_components"]
    )

    scores = result[
        "scores_selected"
    ]

    values = scores[
        component_columns
    ]

    explained = result["explained"]

    n_selected = (
        result["n_components_selected"]
    )

    cumulative = float(
        explained.iloc[
            n_selected - 1
        ][
            "cumulative_variance_ratio"
        ]
    )

    total_explained = float(
        explained[
            "explained_variance_ratio"
        ].sum()
    )

    qa = {
        "rows": int(len(scores)),
        "unique_pixels": int(
            scores["pixel_id"].nunique()
        ),
        "selected_components": int(
            n_selected
        ),
        "missing_values": int(
            values.isna().sum().sum()
        ),
        "infinite_values": int(
            np.isinf(
                values.to_numpy()
            ).sum()
        ),
        "cumulative_variance_selected": (
            cumulative
        ),
        "total_explained_variance_ratio": (
            total_explained
        ),
    }

    if qa["rows"] != expected_rows:
        raise RuntimeError(
            "Los scores PCA perdieron celdas."
        )

    if qa["unique_pixels"] != expected_rows:
        raise RuntimeError(
            "Los scores PCA no conservan "
            "todos los pixel_id."
        )

    if qa["missing_values"]:
        raise RuntimeError(
            "Scores PCA con missing."
        )

    if qa["infinite_values"]:
        raise RuntimeError(
            "Scores PCA con infinitos."
        )

    if (
        qa[
            "cumulative_variance_selected"
        ]
        < VARIANCE_THRESHOLD
    ):
        raise RuntimeError(
            "Los PCs seleccionados no alcanzan "
            "el umbral de varianza."
        )

    if not np.isclose(
        total_explained,
        1.0,
        atol=1e-10,
    ):
        raise RuntimeError(
            "La varianza explicada total "
            "no suma aproximadamente 1."
        )

    return qa


# ============================================================
# FIGURAS
# ============================================================

def save_scree_plot(
    explained,
    output_path,
):
    x = np.arange(
        1,
        len(explained) + 1,
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        x,
        explained[
            "explained_variance_pct"
        ],
        marker="o",
        label="Varianza individual",
    )

    ax.plot(
        x,
        explained[
            "cumulative_variance_pct"
        ],
        marker="o",
        label="Varianza acumulada",
    )

    ax.axhline(
        VARIANCE_THRESHOLD * 100,
        linestyle="--",
        label=(
            f"Umbral "
            f"{VARIANCE_THRESHOLD * 100:.0f}%"
        ),
    )

    ax.set_xticks(x)
    ax.set_xlabel(
        "Componente principal"
    )
    ax.set_ylabel(
        "Varianza explicada (%)"
    )
    ax.set_title(
        "PCA climático"
    )
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_loadings_heatmap(
    loadings,
    selected_components,
    output_path,
):
    matrix = loadings[
        selected_components
    ]

    fig, ax = plt.subplots(
        figsize=(
            max(
                7,
                2 * len(
                    selected_components
                ),
            ),
            max(
                6,
                0.7 * len(matrix),
            ),
        )
    )

    image = ax.imshow(
        matrix.to_numpy(),
        aspect="auto",
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
    )

    ax.set_xticks(
        range(
            len(
                selected_components
            )
        )
    )

    ax.set_xticklabels(
        selected_components
    )

    ax.set_yticks(
        range(
            len(matrix.index)
        )
    )

    ax.set_yticklabels(
        matrix.index,
        fontsize=8,
    )

    ax.set_title(
        "Loadings PCA"
    )

    for row in range(
        matrix.shape[0]
    ):
        for column in range(
            matrix.shape[1]
        ):
            value = matrix.iloc[
                row,
                column,
            ]

            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Loading",
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_pc_scatter(
    scores,
    output_path,
):
    if not {
        "PC1",
        "PC2",
    }.issubset(scores.columns):
        return False

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.scatter(
        scores["PC1"],
        scores["PC2"],
        s=25,
        alpha=0.75,
    )

    ax.axhline(
        0,
        linewidth=0.8,
    )

    ax.axvline(
        0,
        linewidth=0.8,
    )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(
        "Scores PCA"
    )
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)

    return True


# ============================================================
# REPORTE
# ============================================================

def write_report(
    path,
    run_id,
    source,
    input_qa,
    result,
    pca_qa,
):
    explained = result[
        "explained"
    ]

    loadings = result[
        "loadings"
    ]

    selected = result[
        "selected_components"
    ]

    lines = [
        "# OE2 - Actividad 2.2",
        "",
        "# Análisis de Componentes Principales",
        "",
        f"Run: `{run_id}`",
        "",
        "## Fuente",
        "",
        (
            f"- Run de Actividad 2.1: "
            f"`{source['source_run']}`"
        ),
        (
            f"- Matriz de entrada: "
            f"{input_qa['rows']} celdas × "
            f"{input_qa['features']} variables."
        ),
        "",
        "## Configuración",
        "",
        "- Variables previamente estandarizadas mediante z-score.",
        "- PCA con `svd_solver='full'`.",
        "- Sin whitening.",
        (
            f"- Umbral de varianza acumulada: "
            f"{VARIANCE_THRESHOLD * 100:.0f}%."
        ),
        "",
        "## Varianza explicada",
        "",
    ]

    for row in explained.itertuples(
        index=False
    ):
        lines.append(
            f"- {row.component}: "
            f"{row.explained_variance_pct:.2f}% "
            f"(acumulada "
            f"{row.cumulative_variance_pct:.2f}%)"
        )

    lines.extend(
        [
            "",
            "## Componentes retenidos",
            "",
            (
                f"- Número mínimo para alcanzar "
                f"el umbral: "
                f"{result['n_components_selected']}"
            ),
            (
                "- PCs utilizados: "
                + ", ".join(
                    f"`{x}`"
                    for x in selected
                )
            ),
            "",
            "## Loadings principales",
            "",
        ]
    )

    for component in selected:
        ranked = (
            loadings[component]
            .abs()
            .sort_values(
                ascending=False
            )
        )

        lines.append(
            f"### {component}"
        )
        lines.append("")

        for feature in ranked.index[:4]:
            value = float(
                loadings.loc[
                    feature,
                    component,
                ]
            )

            lines.append(
                f"- `{feature}`: "
                f"{value:.4f}"
            )

        lines.append("")

    lines.extend(
        [
            "## QA",
            "",
            (
                f"- Celdas: "
                f"{pca_qa['rows']}"
            ),
            (
                f"- Componentes retenidos: "
                f"{pca_qa['selected_components']}"
            ),
            (
                "- Varianza acumulada: "
                f"{pca_qa['cumulative_variance_selected'] * 100:.2f}%"
            ),
            (
                f"- Missing: "
                f"{pca_qa['missing_values']}"
            ),
            (
                f"- Infinitos: "
                f"{pca_qa['infinite_values']}"
            ),
            "",
            "## Interpretación",
            "",
            (
                "El signo de los componentes principales "
                "es arbitrario. La interpretación se basa "
                "en la magnitud y patrón relativo de los "
                "loadings."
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
    print("OE2 - ACTIVIDAD 2.2")
    print("PCA CLIMÁTICO")
    print("=============")

    git_info = get_git_info()

    short_commit = (
        git_info["commit"][:7]
        if git_info["commit"]
        else "unknown"
    )

    run_id = (
        f"m0_pca_{short_commit}"
    )

    data_dir = (
        PROCESSED_ROOT / run_id
    )

    run_dir = (
        RUNS_ROOT / run_id
    )

    figures_dir = (
        run_dir / "figures"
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
        f"Run 2.1: "
        f"{source['source_run']}"
    )
    print(
        f"Archivo: "
        f"{source['source_path']}"
    )
    print(
        f"Celdas esperadas: "
        f"{source['expected_rows']}"
    )
    print(
        f"Variables: "
        f"{len(source['selected_features'])}"
    )

    data = load_standardized(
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
        print(f"{key}: {value}")

    print()
    print("AJUSTANDO PCA")
    print("=============")

    result = fit_pca(
        data,
        source["selected_features"],
    )

    pca_qa = validate_pca(
        result,
        source["expected_rows"],
    )

    explained = result[
        "explained"
    ]

    loadings = result[
        "loadings"
    ]

    print()
    print("VARIANZA EXPLICADA")
    print("==================")

    print(
        explained[
            [
                "component",
                "explained_variance_pct",
                "cumulative_variance_pct",
                "selected",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("SELECCIÓN PCA")
    print("=============")

    print(
        "Componentes seleccionados: "
        f"{result['n_components_selected']}"
    )

    print(
        "PCs: "
        + ", ".join(
            result[
                "selected_components"
            ]
        )
    )

    print(
        "Varianza acumulada: "
        f"{pca_qa['cumulative_variance_selected'] * 100:.2f}%"
    )

    print()
    print("LOADINGS")
    print("========")

    print(
        loadings[
            result[
                "selected_components"
            ]
        ].to_string()
    )

    selected_scores_path = (
        data_dir
        / "m0_pca_scores.parquet"
    )

    selected_scores_csv_path = (
        data_dir
        / "m0_pca_scores.csv"
    )

    all_scores_path = (
        data_dir
        / "m0_pca_scores_all.parquet"
    )

    explained_path = (
        run_dir
        / "explained_variance.csv"
    )

    loadings_path = (
        run_dir
        / "loadings.csv"
    )

    scree_path = (
        figures_dir
        / "scree_plot.png"
    )

    heatmap_path = (
        figures_dir
        / "loadings_heatmap.png"
    )

    scatter_path = (
        figures_dir
        / "pc1_pc2_scatter.png"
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

    result[
        "scores_selected"
    ].to_parquet(
        selected_scores_path,
        index=False,
    )

    result[
        "scores_selected"
    ].to_csv(
        selected_scores_csv_path,
        index=False,
    )

    result[
        "scores_all"
    ].to_parquet(
        all_scores_path,
        index=False,
    )

    explained.to_csv(
        explained_path,
        index=False,
    )

    loadings.to_csv(
        loadings_path,
    )

    save_scree_plot(
        explained,
        scree_path,
    )

    save_loadings_heatmap(
        loadings,
        result[
            "selected_components"
        ],
        heatmap_path,
    )

    scatter_created = (
        save_pc_scatter(
            result[
                "scores_selected"
            ],
            scatter_path,
        )
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.2",
        "created_utc": (
            datetime.now(UTC).isoformat()
        ),
        "source_run": (
            source["source_run"]
        ),
        "source_file": (
            relative_path(
                source["source_path"]
            )
        ),
        "input_features": (
            source["selected_features"]
        ),
        "input_feature_count": (
            len(
                source[
                    "selected_features"
                ]
            )
        ),
        "pca": {
            "svd_solver": "full",
            "whiten": False,
            "variance_threshold": (
                VARIANCE_THRESHOLD
            ),
            "n_components_selected": (
                result[
                    "n_components_selected"
                ]
            ),
            "selected_components": (
                result[
                    "selected_components"
                ]
            ),
            "cumulative_variance_selected": (
                pca_qa[
                    "cumulative_variance_selected"
                ]
            ),
        },
        "input_qa": input_qa,
        "pca_qa": pca_qa,
        "status": "PASS",
        "git": git_info,
        "selected_scores_parquet": (
            relative_path(
                selected_scores_path
            )
        ),
        "all_scores_parquet": (
            relative_path(
                all_scores_path
            )
        ),
        "explained_variance_file": (
            relative_path(
                explained_path
            )
        ),
        "loadings_file": (
            relative_path(
                loadings_path
            )
        ),
    }

    write_json(
        metadata_path,
        metadata,
    )

    artifacts = {
        "selected_scores_parquet": (
            relative_path(
                selected_scores_path
            )
        ),
        "selected_scores_csv": (
            relative_path(
                selected_scores_csv_path
            )
        ),
        "all_scores": (
            relative_path(
                all_scores_path
            )
        ),
        "explained_variance": (
            relative_path(
                explained_path
            )
        ),
        "loadings": (
            relative_path(
                loadings_path
            )
        ),
        "scree_plot": (
            relative_path(
                scree_path
            )
        ),
        "loadings_heatmap": (
            relative_path(
                heatmap_path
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
    }

    if scatter_created:
        artifacts[
            "pc1_pc2_scatter"
        ] = relative_path(
            scatter_path
        )

    manifest = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.2",
        "title": (
            "PCA climático"
        ),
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
        "artifacts": artifacts,
    }

    write_json(
        manifest_path,
        manifest,
    )

    write_report(
        report_path,
        run_id,
        source,
        input_qa,
        result,
        pca_qa,
    )

    print()
    print("QA PCA")
    print("======")

    for key, value in (
        pca_qa.items()
    ):
        print(f"{key}: {value}")

    print()
    print("RESULTADO")
    print("=========")
    print("Estado: PASS")

    print(
        "Dimensión para clustering: "
        f"{source['expected_rows']} x "
        f"{result['n_components_selected']} PCs"
    )

    print()
    print("RUN REGISTRADO")
    print("==============")
    print(f"Run ID: {run_id}")
    print(
        "Scores PCA: "
        f"{selected_scores_path}"
    )
    print(
        "Varianza: "
        f"{explained_path}"
    )
    print(
        "Loadings: "
        f"{loadings_path}"
    )
    print(
        "Scree: "
        f"{scree_path}"
    )
    print(
        "Heatmap: "
        f"{heatmap_path}"
    )
    print(
        "Metadata: "
        f"{metadata_path}"
    )
    print(
        "Reporte: "
        f"{report_path}"
    )


if __name__ == "__main__":
    main()
