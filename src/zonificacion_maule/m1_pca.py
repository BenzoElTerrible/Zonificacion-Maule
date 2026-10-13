import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from zonificacion_maule.era5 import get_git_info
from zonificacion_maule.era5_year import build_era5_domain
from zonificacion_maule.m1_standardize import SELECTED_FEATURES

# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

SOURCE_RUN_ID = "m1_standardized_edafe25"

SOURCE_PATH = (
    ROOT
    / "data"
    / "processed"
    / "m1"
    / "act_2_1"
    / SOURCE_RUN_ID
    / "m1_standardized.parquet"
)

PROCESSED_ROOT = ROOT / "data" / "processed" / "m1" / "act_2_2"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_2"

VARIANCE_THRESHOLD = 0.90

EXPECTED_CELLS = 300
EXPECTED_FEATURES = 8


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


def load_standardized_m1():
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"No existe la matriz M1 estandarizada: {SOURCE_PATH}")

    print()
    print("CARGANDO M1 ESTANDARIZADO")
    print("=========================")
    print(SOURCE_PATH)

    data = pd.read_parquet(SOURCE_PATH)

    required = {
        "pixel_id",
        *SELECTED_FEATURES,
    }

    missing = required.difference(data.columns)

    if missing:
        raise RuntimeError(f"Faltan columnas requeridas: {sorted(missing)}")

    return data


# ============================================================
# METADATA ESPACIAL
# ============================================================


def attach_spatial_metadata(data):
    """
    Reincorpora longitude y latitude a partir de la grilla
    canónica ERA5-Land de 300 celdas.

    Las coordenadas son metadata espacial y NO participan
    en el ajuste PCA.
    """

    (
        _canonical_grid,
        era5_grid,
        domain_summary,
    ) = build_era5_domain()

    if len(era5_grid) != EXPECTED_CELLS:
        raise RuntimeError(f"La grilla climática debe contener {EXPECTED_CELLS} celdas")

    if not era5_grid["pixel_id"].is_unique:
        raise RuntimeError("La grilla espacial contiene pixel_id duplicados")

    if era5_grid.crs is None:
        raise RuntimeError("La grilla espacial no posee CRS")

    grid = era5_grid.to_crs("EPSG:4326").copy()

    bounds = grid.geometry.bounds

    spatial = pd.DataFrame(
        {
            "pixel_id": (grid["pixel_id"].astype(str).to_numpy()),
            "longitude": ((bounds["minx"] + bounds["maxx"]) / 2.0).to_numpy(),
            "latitude": ((bounds["miny"] + bounds["maxy"]) / 2.0).to_numpy(),
        }
    )

    data_ids = set(data["pixel_id"].astype(str))

    spatial_ids = set(spatial["pixel_id"])

    only_data = sorted(data_ids - spatial_ids)

    only_spatial = sorted(spatial_ids - data_ids)

    if only_data or only_spatial:
        raise RuntimeError(
            "M1 y la grilla espacial no comparten "
            "exactamente el mismo dominio. "
            f"Solo M1={only_data}; "
            f"solo grilla={only_spatial}"
        )

    enriched = data.merge(
        spatial,
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    enriched = enriched[
        [
            "pixel_id",
            "longitude",
            "latitude",
            *SELECTED_FEATURES,
        ]
    ].copy()

    coordinate_values = enriched[
        [
            "longitude",
            "latitude",
        ]
    ]

    missing_coordinates = int(coordinate_values.isna().sum().sum())

    infinite_coordinates = int(np.isinf(coordinate_values.to_numpy(dtype=float)).sum())

    if len(enriched) != EXPECTED_CELLS:
        raise RuntimeError(f"La unión espacial no conserva {EXPECTED_CELLS} celdas")

    if missing_coordinates != 0:
        raise RuntimeError("Existen coordenadas espaciales faltantes")

    if infinite_coordinates != 0:
        raise RuntimeError("Existen coordenadas espaciales infinitas")

    spatial_qa = {
        "rows": len(enriched),
        "shared_pixel_ids": len(data_ids.intersection(spatial_ids)),
        "missing_coordinates": (missing_coordinates),
        "infinite_coordinates": (infinite_coordinates),
        "rook_components": (domain_summary["rook_components"]),
        "rook_islands": (domain_summary["rook_islands"]),
        "coordinate_method": ("center of canonical ERA5-Land cell bounds in EPSG:4326"),
        "status": "PASS",
    }

    return (
        enriched,
        spatial_qa,
    )


# ============================================================
# QA DE ENTRADA
# ============================================================


def validate_input(data):
    values = data[SELECTED_FEATURES]

    means = values.mean()

    stds = values.std(ddof=0)

    qa = {
        "rows": len(data),
        "unique_pixels": int(data["pixel_id"].nunique()),
        "features": len(SELECTED_FEATURES),
        "missing_values": int(values.isna().sum().sum()),
        "infinite_values": int(np.isinf(values.to_numpy(dtype=float)).sum()),
        "duplicated_pixels": int(data["pixel_id"].duplicated().sum()),
        "max_abs_feature_mean": float(means.abs().max()),
        "max_abs_std_deviation_from_one": float((stds - 1.0).abs().max()),
    }

    if qa["rows"] != EXPECTED_CELLS:
        raise RuntimeError(f"Se esperaban {EXPECTED_CELLS} celdas")

    if qa["unique_pixels"] != EXPECTED_CELLS:
        raise RuntimeError(f"Se esperaban {EXPECTED_CELLS} pixel_id únicos")

    if qa["features"] != EXPECTED_FEATURES:
        raise RuntimeError(f"Se esperaban {EXPECTED_FEATURES} variables")

    if qa["missing_values"] != 0:
        raise RuntimeError("Existen valores faltantes")

    if qa["infinite_values"] != 0:
        raise RuntimeError("Existen valores infinitos")

    if qa["duplicated_pixels"] != 0:
        raise RuntimeError("Existen pixel_id duplicados")

    if qa["max_abs_feature_mean"] > 1e-10:
        raise RuntimeError(
            "Las variables de entrada no están centradas aproximadamente en cero"
        )

    if qa["max_abs_std_deviation_from_one"] > 1e-10:
        raise RuntimeError(
            "Las variables de entrada no presentan "
            "desviación estándar aproximadamente uno"
        )

    return qa


# ============================================================
# PCA
# ============================================================


def fit_pca(data):
    x = data[SELECTED_FEATURES].to_numpy()

    pca = PCA(svd_solver="full")

    scores_all = pca.fit_transform(x)

    explained_ratio = pca.explained_variance_ratio_

    cumulative_ratio = np.cumsum(explained_ratio)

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
            len(SELECTED_FEATURES) + 1,
        )
    ]

    explained = pd.DataFrame(
        {
            "component": (component_names),
            "explained_variance": (pca.explained_variance_),
            "explained_variance_ratio": (explained_ratio),
            "explained_variance_pct": (explained_ratio * 100.0),
            "cumulative_variance_ratio": (cumulative_ratio),
            "cumulative_variance_pct": (cumulative_ratio * 100.0),
            "selected_90pct": [
                i <= n_components_selected
                for i in range(
                    1,
                    len(component_names) + 1,
                )
            ],
        }
    )

    loadings = pd.DataFrame(
        pca.components_.T,
        index=SELECTED_FEATURES,
        columns=component_names,
    )

    scores = data[
        [
            "pixel_id",
            "longitude",
            "latitude",
        ]
    ].copy()

    scores[component_names] = scores_all

    selected_component_names = component_names[:n_components_selected]

    selected_scores = scores[
        [
            "pixel_id",
            "longitude",
            "latitude",
            *selected_component_names,
        ]
    ].copy()

    return {
        "pca": pca,
        "explained": explained,
        "loadings": loadings,
        "scores_all": scores,
        "scores_selected": (selected_scores),
        "selected_components": (selected_component_names),
        "n_components_selected": (n_components_selected),
    }


# ============================================================
# QA PCA
# ============================================================


def validate_pca(result):
    scores = result["scores_selected"]

    component_columns = result["selected_components"]

    values = scores[component_columns]

    cumulative_variance = float(
        result["explained"].iloc[result["n_components_selected"] - 1][
            "cumulative_variance_ratio"
        ]
    )

    qa = {
        "rows": len(scores),
        "unique_pixels": int(scores["pixel_id"].nunique()),
        "selected_components": int(result["n_components_selected"]),
        "missing_values": int(values.isna().sum().sum()),
        "infinite_values": int(np.isinf(values.to_numpy()).sum()),
        "cumulative_variance_selected": (cumulative_variance),
    }

    if qa["rows"] != EXPECTED_CELLS:
        raise RuntimeError(f"Los scores PCA no contienen {EXPECTED_CELLS} celdas")

    if qa["unique_pixels"] != EXPECTED_CELLS:
        raise RuntimeError(
            f"Los scores PCA no contienen {EXPECTED_CELLS} pixel_id únicos"
        )

    if qa["missing_values"] != 0:
        raise RuntimeError("Scores PCA con missing")

    if qa["infinite_values"] != 0:
        raise RuntimeError("Scores PCA con infinitos")

    if qa["cumulative_variance_selected"] < VARIANCE_THRESHOLD:
        raise RuntimeError("Los PCs seleccionados no alcanzan el umbral de varianza")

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

    figure, axis = plt.subplots(figsize=(9, 6))

    axis.plot(
        x,
        explained["explained_variance_pct"],
        marker="o",
        label="Varianza individual",
    )

    axis.plot(
        x,
        explained["cumulative_variance_pct"],
        marker="o",
        label="Varianza acumulada",
    )

    axis.axhline(
        VARIANCE_THRESHOLD * 100.0,
        linestyle="--",
        label="Umbral 90%",
    )

    axis.set_xticks(x)

    axis.set_xlabel("Componente principal")

    axis.set_ylabel("Varianza explicada (%)")

    axis.set_title("PCA M1 clima + topografía 1991-2020")

    axis.grid(alpha=0.25)

    axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_loadings_heatmap(
    loadings,
    selected_components,
    output_path,
):
    matrix = loadings[selected_components]

    figure, axis = plt.subplots(
        figsize=(
            max(
                7,
                2 * len(selected_components),
            ),
            9,
        )
    )

    image = axis.imshow(
        matrix.to_numpy(),
        aspect="auto",
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
    )

    axis.set_xticks(range(len(selected_components)))

    axis.set_xticklabels(selected_components)

    axis.set_yticks(range(len(SELECTED_FEATURES)))

    axis.set_yticklabels(
        SELECTED_FEATURES,
        fontsize=8,
    )

    axis.set_title("Loadings PCA - M1 clima + topografía")

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix.iloc[
                row,
                column,
            ]

            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )

    figure.colorbar(
        image,
        ax=axis,
        label="Loading",
        fraction=0.046,
        pad=0.04,
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_pc_scatter(
    scores,
    output_path,
):
    if "PC1" not in scores.columns or "PC2" not in scores.columns:
        return False

    figure, axis = plt.subplots(figsize=(8, 7))

    axis.scatter(
        scores["PC1"],
        scores["PC2"],
        s=25,
        alpha=0.75,
    )

    axis.axhline(
        0,
        linewidth=0.8,
    )

    axis.axvline(
        0,
        linewidth=0.8,
    )

    axis.set_xlabel("PC1")

    axis.set_ylabel("PC2")

    axis.set_title("Scores PCA - M1 clima + topografía")

    axis.grid(alpha=0.2)

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(figure)

    return True


# ============================================================
# REPORTE
# ============================================================


def write_report(
    path,
    run_id,
    git_info,
    input_qa,
    spatial_qa,
    result,
    pca_qa,
):
    explained = result["explained"]

    selected_components = result["selected_components"]

    loadings = result["loadings"]

    lines = [
        "# OE2 - Actividad 2.2",
        "",
        "# PCA del escenario M1",
        "",
        f"Run: `{run_id}`",
        "",
        "## Fuente",
        "",
        (f"- Run OE2.1b: `{SOURCE_RUN_ID}`"),
        (
            "- Matriz de entrada: "
            f"{input_qa['rows']} celdas x "
            f"{input_qa['features']} variables."
        ),
        "",
        "## Metadata espacial",
        "",
        (
            "La matriz estandarizada de M1 almacena "
            "`pixel_id` y las variables analíticas. "
            "Las coordenadas se reincorporaron desde "
            "la grilla ERA5-Land canónica mediante "
            "una unión uno a uno por `pixel_id`."
        ),
        "",
        (
            "Longitude y latitude son metadata para "
            "los productos PCA y el análisis espacial "
            "posterior. No participan en el ajuste PCA."
        ),
        "",
        (f"- Celdas espaciales compartidas: {spatial_qa['shared_pixel_ids']}"),
        (f"- Componentes Rook del dominio: {spatial_qa['rook_components']}"),
        (f"- Islas Rook: {spatial_qa['rook_islands']}"),
        "",
        "## Configuración",
        "",
        ("- Datos previamente estandarizados mediante z-score."),
        "- PCA de scikit-learn.",
        "- `svd_solver='full'`.",
        "- Sin whitening.",
        (
            "- Umbral provisional de varianza acumulada: "
            f"{VARIANCE_THRESHOLD * 100:.0f}%."
        ),
        "",
        "## Varianza explicada",
        "",
    ]

    for row in explained.itertuples(index=False):
        lines.append(
            "- "
            f"{row.component}: "
            f"{row.explained_variance_pct:.2f}% "
            "(acumulada "
            f"{row.cumulative_variance_pct:.2f}%)"
        )

    lines.extend(
        [
            "",
            "## Selección",
            "",
            (
                "Número mínimo de componentes para alcanzar "
                f">= {VARIANCE_THRESHOLD * 100:.0f}%: "
                f"**{result['n_components_selected']}**"
            ),
            "",
            (
                "Componentes utilizados posteriormente: "
                + ", ".join(f"`{component}`" for component in (selected_components))
            ),
            "",
            "## Loadings principales",
            "",
        ]
    )

    for component in selected_components:
        ranked = loadings[component].abs().sort_values(ascending=False)

        lines.append(f"### {component}")

        lines.append("")

        for feature in ranked.index[:4]:
            value = float(
                loadings.loc[
                    feature,
                    component,
                ]
            )

            lines.append(f"- `{feature}`: {value:.4f}")

        lines.append("")

    lines.extend(
        [
            "## QA",
            "",
            (f"- Celdas en scores: {pca_qa['rows']}"),
            (f"- Pixel ID únicos: {pca_qa['unique_pixels']}"),
            (f"- Componentes seleccionados: {pca_qa['selected_components']}"),
            (
                "- Varianza acumulada seleccionada: "
                f"{pca_qa['cumulative_variance_selected'] * 100:.2f}%"
            ),
            (f"- Missing values: {pca_qa['missing_values']}"),
            (f"- Infinite values: {pca_qa['infinite_values']}"),
            "",
            "## Nota de interpretación",
            "",
            (
                "El signo de un componente principal es "
                "arbitrario. La interpretación debe basarse "
                "en la magnitud y patrón relativo de sus "
                "loadings."
            ),
            "",
            (
                "El 90% de varianza acumulada se utiliza "
                "como criterio operativo de retención, "
                "manteniendo el mismo criterio aplicado "
                "al escenario M0."
            ),
            "",
            (
                "`relief_p90_p10_m` permite evaluar cómo "
                "la dimensión topográfica incorporada en M1 "
                "participa en los componentes principales."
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
    print("OE2 - ACTIVIDAD 2.2")
    print("PCA M1 CLIMA + TOPOGRAFÍA")
    print("=========================")

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"m1_pca_{short_commit}"

    data_dir = PROCESSED_ROOT / run_id

    run_dir = RUNS_ROOT / run_id

    figures_dir = run_dir / "figures"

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

    data = load_standardized_m1()

    (
        data,
        spatial_qa,
    ) = attach_spatial_metadata(data)

    print()
    print("QA METADATA ESPACIAL")
    print("====================")

    for key, value in spatial_qa.items():
        print(f"{key}: {value}")

    input_qa = validate_input(data)

    print()
    print("QA ENTRADA")
    print("==========")

    for key, value in input_qa.items():
        print(f"{key}: {value}")

    print()
    print("AJUSTANDO PCA")
    print("=============")

    result = fit_pca(data)

    pca_qa = validate_pca(result)

    explained = result["explained"]

    loadings = result["loadings"]

    print()
    print("VARIANZA EXPLICADA")
    print("==================")

    print(
        explained[
            [
                "component",
                "explained_variance_pct",
                "cumulative_variance_pct",
                "selected_90pct",
            ]
        ].to_string(index=False)
    )

    print()
    print("SELECCIÓN PCA")
    print("=============")

    print(f"Componentes seleccionados: {result['n_components_selected']}")

    print("PCs: " + ", ".join(result["selected_components"]))

    print(f"Varianza acumulada: {pca_qa['cumulative_variance_selected'] * 100:.2f}%")

    print()
    print("LOADINGS")
    print("========")

    print(loadings[result["selected_components"]].to_string())

    selected_scores_path = data_dir / "m1_pca_scores.parquet"

    selected_scores_csv_path = data_dir / "m1_pca_scores.csv"

    all_scores_path = data_dir / "m1_pca_scores_all.parquet"

    explained_path = run_dir / "explained_variance.csv"

    loadings_path = run_dir / "loadings.csv"

    scree_path = figures_dir / "scree_plot.png"

    loadings_heatmap_path = figures_dir / "loadings_heatmap.png"

    scatter_path = figures_dir / "pc1_pc2_scatter.png"

    metadata_path = run_dir / "metadata.json"

    manifest_path = run_dir / "manifest.json"

    report_path = run_dir / "report.md"

    result["scores_selected"].to_parquet(
        selected_scores_path,
        index=False,
    )

    result["scores_selected"].to_csv(
        selected_scores_csv_path,
        index=False,
    )

    result["scores_all"].to_parquet(
        all_scores_path,
        index=False,
    )

    explained.to_csv(
        explained_path,
        index=False,
    )

    loadings.to_csv(loadings_path)

    save_scree_plot(
        explained=explained,
        output_path=scree_path,
    )

    save_loadings_heatmap(
        loadings=loadings,
        selected_components=(result["selected_components"]),
        output_path=(loadings_heatmap_path),
    )

    scatter_created = save_pc_scatter(
        scores=result["scores_selected"],
        output_path=(scatter_path),
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.2",
        "experiment": ("PCA on standardized M1 climate plus topography features"),
        "created_utc": (datetime.now(UTC).isoformat()),
        "source_run": (SOURCE_RUN_ID),
        "source_file": (relative_path(SOURCE_PATH)),
        "spatial_metadata": (spatial_qa),
        "input_features": (SELECTED_FEATURES),
        "input_feature_count": len(SELECTED_FEATURES),
        "pca": {
            "svd_solver": "full",
            "whiten": False,
            "variance_threshold": (VARIANCE_THRESHOLD),
            "n_components_selected": (result["n_components_selected"]),
            "selected_components": (result["selected_components"]),
            "cumulative_variance_selected": (pca_qa["cumulative_variance_selected"]),
        },
        "input_qa": (input_qa),
        "pca_qa": (pca_qa),
        "status": "PASS",
        "git": git_info,
    }

    write_json(
        metadata_path,
        metadata,
    )

    artifacts = {
        "selected_scores_parquet": (relative_path(selected_scores_path)),
        "selected_scores_csv": (relative_path(selected_scores_csv_path)),
        "all_scores": (relative_path(all_scores_path)),
        "explained_variance": (relative_path(explained_path)),
        "loadings": (relative_path(loadings_path)),
        "scree_plot": (relative_path(scree_path)),
        "loadings_heatmap": (relative_path(loadings_heatmap_path)),
        "metadata": (relative_path(metadata_path)),
        "report": (relative_path(report_path)),
    }

    if scatter_created:
        artifacts["pc1_pc2_scatter"] = relative_path(scatter_path)

    manifest = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.2",
        "title": ("PCA M1 clima + topografía"),
        "status": "PASS",
        "git_commit": (git_info["commit"]),
        "git_branch": (git_info["branch"]),
        "source_run": (SOURCE_RUN_ID),
        "artifacts": artifacts,
    }

    write_json(
        manifest_path,
        manifest,
    )

    write_report(
        path=report_path,
        run_id=run_id,
        git_info=git_info,
        input_qa=input_qa,
        spatial_qa=spatial_qa,
        result=result,
        pca_qa=pca_qa,
    )

    print()
    print("QA PCA")
    print("======")

    for key, value in pca_qa.items():
        print(f"{key}: {value}")

    print()
    print("RESULTADO")
    print("=========")

    print("Estado: PASS")

    print(f"Dimensión de clustering: 300 x {result['n_components_selected']} PCs")

    print()
    print("RUN REGISTRADO")
    print("==============")

    print(f"Run ID: {run_id}")

    print(f"Scores PCA seleccionados: {selected_scores_path}")

    print(f"Varianza: {explained_path}")

    print(f"Loadings: {loadings_path}")

    print(f"Scree plot: {scree_path}")

    print(f"Heatmap loadings: {loadings_heatmap_path}")

    print(f"Metadata: {metadata_path}")

    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
