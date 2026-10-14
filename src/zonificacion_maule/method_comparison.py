import json
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from zonificacion_maule.era5 import get_git_info

ROOT = Path(__file__).resolve().parents[2]

SELECTED_K = 3
EXPECTED_CELLS = 300

GRID_PATH = ROOT / "data" / "processed" / "grid_era5.gpkg"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_6"
PROCESSED_ROOT = ROOT / "data" / "processed" / "oe2" / "act_2_6"

SOURCES = {
    "m0": {
        "hac_run": "m0_hac_36a471c",
        "skater_run": "m0_skater_88370c6",
        "hac": (
            ROOT
            / "data"
            / "processed"
            / "m0"
            / "act_2_3"
            / "m0_hac_36a471c"
            / "hac_labels.parquet"
        ),
        "skater": (
            ROOT
            / "data"
            / "processed"
            / "m0"
            / "act_2_4"
            / "m0_skater_88370c6"
            / "skater_labels.parquet"
        ),
    },
    "m1": {
        "hac_run": "m1_hac_c7e03fc",
        "skater_run": "m1_skater_a498174",
        "hac": (
            ROOT
            / "data"
            / "processed"
            / "m1"
            / "act_2_3"
            / "m1_hac_c7e03fc"
            / "hac_labels.parquet"
        ),
        "skater": (
            ROOT
            / "data"
            / "processed"
            / "m1"
            / "act_2_4"
            / "m1_skater_a498174"
            / "skater_labels.parquet"
        ),
    },
}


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


def load_method_labels(scenario):
    source = SOURCES[scenario]

    hac_path = source["hac"]
    skater_path = source["skater"]

    if not hac_path.exists():
        raise FileNotFoundError(f"No existe HAC {scenario}: {hac_path}")

    if not skater_path.exists():
        raise FileNotFoundError(f"No existe SKATER {scenario}: {skater_path}")

    hac = pd.read_parquet(
        hac_path,
        columns=[
            "pixel_id",
            f"hac_k{SELECTED_K}",
        ],
    )

    skater = pd.read_parquet(
        skater_path,
        columns=[
            "pixel_id",
            f"skater_k{SELECTED_K}",
        ],
    )

    hac["pixel_id"] = hac["pixel_id"].astype(str)
    skater["pixel_id"] = skater["pixel_id"].astype(str)

    merged = hac.merge(
        skater,
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    merged = merged.sort_values("pixel_id").reset_index(drop=True)

    if len(merged) != EXPECTED_CELLS:
        raise RuntimeError(
            f"{scenario}: se esperaban {EXPECTED_CELLS} celdas; "
            f"se obtuvieron {len(merged)}"
        )

    if merged["pixel_id"].nunique() != EXPECTED_CELLS:
        raise RuntimeError(f"{scenario}: pixel_id no son únicos")

    if merged.isna().sum().sum() != 0:
        raise RuntimeError(f"{scenario}: existen missing values")

    hac_column = f"hac_k{SELECTED_K}"
    skater_column = f"skater_k{SELECTED_K}"

    if merged[hac_column].nunique() != SELECTED_K:
        raise RuntimeError(f"{scenario}: HAC no contiene K={SELECTED_K}")

    if merged[skater_column].nunique() != SELECTED_K:
        raise RuntimeError(f"{scenario}: SKATER no contiene K={SELECTED_K}")

    return merged


def align_labels_hungarian(
    reference,
    candidate,
):
    reference_values = np.sort(np.unique(reference))

    candidate_values = np.sort(np.unique(candidate))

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

    contingency = contingency.reindex(
        index=reference_values,
        columns=candidate_values,
        fill_value=0,
    )

    matrix = contingency.to_numpy()

    row_ind, col_ind = linear_sum_assignment(-matrix)

    mapping = {}

    for row, column in zip(
        row_ind,
        col_ind,
        strict=True,
    ):
        hac_label = int(contingency.index[row])

        skater_label = int(contingency.columns[column])

        mapping[skater_label] = hac_label

    aligned = np.array(
        [mapping[int(label)] for label in candidate],
        dtype=int,
    )

    return (
        aligned,
        mapping,
        contingency,
    )


def compare_scenario(
    scenario,
    labels,
):
    hac_column = f"hac_k{SELECTED_K}"
    skater_column = f"skater_k{SELECTED_K}"

    hac = labels[hac_column].to_numpy(dtype=int)

    skater = labels[skater_column].to_numpy(dtype=int)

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

    agreement = hac == skater_aligned

    agreement_count = int(agreement.sum())

    disagreement_count = int((~agreement).sum())

    agreement_fraction = float(agreement.mean())

    result = labels.copy()

    result[f"{scenario}_skater_aligned"] = skater_aligned

    result[f"{scenario}_agreement"] = agreement

    hac_sizes = pd.Series(hac).value_counts().sort_index().to_dict()

    skater_sizes = pd.Series(skater).value_counts().sort_index().to_dict()

    summary = {
        "scenario": scenario,
        "k": SELECTED_K,
        "ari": ari,
        "nmi": nmi,
        "agreement_count": agreement_count,
        "disagreement_count": disagreement_count,
        "agreement_fraction": agreement_fraction,
        "agreement_pct": (agreement_fraction * 100.0),
        "hac_min_cluster_size": int(min(hac_sizes.values())),
        "hac_max_cluster_size": int(max(hac_sizes.values())),
        "skater_min_cluster_size": int(min(skater_sizes.values())),
        "skater_max_cluster_size": int(max(skater_sizes.values())),
    }

    return (
        result,
        summary,
        mapping,
        contingency,
    )


def load_grid():
    if not GRID_PATH.exists():
        raise FileNotFoundError(f"No existe grilla: {GRID_PATH}")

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

    grid["pixel_id"] = grid["pixel_id"].astype(str)

    return grid


def save_comparison_map(
    grid,
    scenario,
    comparison,
    output_path,
):
    spatial = grid.merge(
        comparison,
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    if len(spatial) != EXPECTED_CELLS:
        raise RuntimeError(f"{scenario}: mapa no contiene 300 celdas")

    hac_column = f"hac_k{SELECTED_K}"
    aligned_column = f"{scenario}_skater_aligned"
    agreement_column = f"{scenario}_agreement"

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(18, 7),
    )

    spatial.plot(
        column=hac_column,
        categorical=True,
        legend=True,
        edgecolor="black",
        linewidth=0.25,
        ax=axes[0],
    )

    axes[0].set_title(f"{scenario.upper()} HAC-Ward K={SELECTED_K}")
    axes[0].set_axis_off()

    spatial.plot(
        column=aligned_column,
        categorical=True,
        legend=True,
        edgecolor="black",
        linewidth=0.25,
        ax=axes[1],
    )

    axes[1].set_title(
        f"{scenario.upper()} SKATER K={SELECTED_K}\netiquetas alineadas a HAC"
    )
    axes[1].set_axis_off()

    disagreement = spatial.copy()

    disagreement["disagreement"] = ~disagreement[agreement_column]

    disagreement.plot(
        column="disagreement",
        categorical=True,
        legend=True,
        edgecolor="black",
        linewidth=0.25,
        ax=axes[2],
    )

    axes[2].set_title("Desacuerdo HAC vs SKATER")
    axes[2].set_axis_off()

    figure.suptitle(f"Comparación de métodos - {scenario.upper()} - K={SELECTED_K}")

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(figure)


def write_report(
    path,
    run_id,
    summaries,
    mappings,
):
    lines = [
        "# OE2 - Actividad 2.6",
        "",
        "# Comparación HAC-Ward vs SKATER",
        "",
        f"Run: `{run_id}`",
        "",
        f"K común: **{SELECTED_K}**",
        "",
        "## Principio",
        "",
        (
            "Se comparan HAC-Ward y SKATER utilizando el mismo "
            "número de macrozonas en M0 y M1."
        ),
        "",
        ("ARI y NMI son invariantes a permutaciones de las etiquetas de los clusters."),
        "",
        (
            "Para calcular un porcentaje de coincidencia y "
            "visualizar desacuerdos, las etiquetas SKATER se "
            "alinean con las etiquetas HAC mediante asignación "
            "óptima de Hungarian. Esta alineación no modifica "
            "ARI ni NMI."
        ),
        "",
        "## Resultados",
        "",
        ("| Escenario | ARI | NMI | Coincidencia | Desacuerdos |"),
        "|---|---:|---:|---:|---:|",
    ]

    for summary in summaries:
        lines.append(
            f"| {summary['scenario'].upper()} "
            f"| {summary['ari']:.4f} "
            f"| {summary['nmi']:.4f} "
            f"| {summary['agreement_pct']:.2f}% "
            f"| {summary['disagreement_count']} |"
        )

    lines.extend(
        [
            "",
            "## Alineación de etiquetas",
            "",
        ]
    )

    for scenario, mapping in mappings.items():
        lines.append(f"- {scenario.upper()}: {mapping}")

    lines.extend(
        [
            "",
            "## Interpretación",
            "",
            (
                "Valores mayores de ARI y NMI indican mayor "
                "coincidencia estructural entre los métodos."
            ),
            "",
            (
                "Los desacuerdos espaciales indican celdas cuya "
                "asignación cambia al imponer explícitamente "
                "contigüidad espacial mediante SKATER."
            ),
            "",
            (
                "La comparación no determina que un método sea "
                "universalmente superior. HAC funciona como "
                "referencia no restringida espacialmente, "
                "mientras SKATER fuerza regiones contiguas."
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


def main():
    print()
    print("OE2 - ACTIVIDAD 2.6")
    print("COMPARACIÓN HAC-WARD VS SKATER")
    print("==============================")

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"method_comparison_k{SELECTED_K}_{short_commit}"

    run_dir = RUNS_ROOT / run_id
    data_dir = PROCESSED_ROOT / run_id
    figures_dir = run_dir / "figures"

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data_dir.mkdir(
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
    print(f"K seleccionado: {SELECTED_K}")

    grid = load_grid()

    summaries = []
    mappings = {}
    all_comparisons = []

    for scenario in [
        "m0",
        "m1",
    ]:
        labels = load_method_labels(scenario)

        (
            comparison,
            summary,
            mapping,
            contingency,
        ) = compare_scenario(
            scenario=scenario,
            labels=labels,
        )

        summaries.append(summary)

        mappings[scenario] = mapping

        comparison = comparison.rename(
            columns={
                f"hac_k{SELECTED_K}": (f"{scenario}_hac_k{SELECTED_K}"),
                f"skater_k{SELECTED_K}": (f"{scenario}_skater_k{SELECTED_K}"),
            }
        )

        all_comparisons.append(comparison)

        contingency.to_csv(run_dir / f"contingency_{scenario}.csv")

        save_comparison_map(
            grid=grid,
            scenario=scenario,
            comparison=labels.assign(
                **{
                    f"{scenario}_skater_aligned": (
                        comparison[f"{scenario}_skater_aligned"]
                    ),
                    f"{scenario}_agreement": (comparison[f"{scenario}_agreement"]),
                }
            ),
            output_path=(figures_dir / f"comparison_{scenario}.png"),
        )

    summary_table = pd.DataFrame(summaries)

    summary_path = run_dir / "method_comparison_summary.csv"

    summary_table.to_csv(
        summary_path,
        index=False,
    )

    merged = all_comparisons[0]

    for table in all_comparisons[1:]:
        merged = merged.merge(
            table,
            on="pixel_id",
            how="inner",
            validate="one_to_one",
        )

    labels_path = data_dir / "method_comparison_labels.parquet"

    merged.to_parquet(
        labels_path,
        index=False,
    )

    report_path = run_dir / "report.md"

    write_report(
        path=report_path,
        run_id=run_id,
        summaries=summaries,
        mappings=mappings,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.6",
        "created_utc": (datetime.now(UTC).isoformat()),
        "selected_k": SELECTED_K,
        "method_comparison": ("HAC-Ward vs SKATER"),
        "metrics": [
            "ARI",
            "NMI",
            "Hungarian-aligned agreement",
        ],
        "source_runs": {
            "m0_hac": SOURCES["m0"]["hac_run"],
            "m0_skater": SOURCES["m0"]["skater_run"],
            "m1_hac": SOURCES["m1"]["hac_run"],
            "m1_skater": SOURCES["m1"]["skater_run"],
        },
        "results": summaries,
        "hungarian_mapping": mappings,
        "status": "PASS",
        "git": git_info,
    }

    metadata_path = run_dir / "metadata.json"

    write_json(
        metadata_path,
        metadata,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.6",
        "title": ("Comparación HAC-Ward vs SKATER"),
        "selected_k": SELECTED_K,
        "status": "PASS",
        "git_commit": git_info["commit"],
        "git_branch": git_info["branch"],
        "artifacts": {
            "summary": relative_path(summary_path),
            "labels": relative_path(labels_path),
            "map_m0": relative_path(figures_dir / "comparison_m0.png"),
            "map_m1": relative_path(figures_dir / "comparison_m1.png"),
            "report": relative_path(report_path),
            "metadata": relative_path(metadata_path),
        },
    }

    manifest_path = run_dir / "manifest.json"

    write_json(
        manifest_path,
        manifest,
    )

    print()
    print("COMPARACIÓN DE MÉTODOS")
    print("======================")

    print(summary_table.to_string(index=False))

    print()
    print("QA")
    print("==")
    print(f"Escenarios comparados: {len(summary_table)}")
    print(f"Celdas por escenario: {EXPECTED_CELLS}")
    print(f"K común: {SELECTED_K}")

    print()
    print("RESULTADO")
    print("=========")
    print("Estado: PASS")
    print("OE2 listo para cierre documental: SI")

    print()
    print("RUN REGISTRADO")
    print("==============")
    print(f"Run ID: {run_id}")
    print(f"Resumen: {summary_path}")
    print(f"Labels: {labels_path}")
    print(f"Reporte: {report_path}")
    print(f"Figuras: {figures_dir}")


if __name__ == "__main__":
    main()
