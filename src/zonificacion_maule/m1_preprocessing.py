import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from zonificacion_maule.config import TOPOGRAPHY_FEATURE_COLUMNS
from zonificacion_maule.era5 import get_git_info
from zonificacion_maule.era5_features import (
    FEATURE_COLUMNS as CLIMATE_FEATURE_COLUMNS,
)

# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

SOURCE_RUN_ID = "m1_features_1991_2020_be2d1a3"

SOURCE_PATH = (
    ROOT
    / "data"
    / "processed"
    / "m1"
    / "act_1_7"
    / SOURCE_RUN_ID
    / "m1_features_1991_2020.parquet"
)

OUTPUT_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_1"

CORRELATION_THRESHOLD = 0.90

FEATURE_COLUMNS = [
    *CLIMATE_FEATURE_COLUMNS,
    *TOPOGRAPHY_FEATURE_COLUMNS,
]

EXPECTED_CELLS = 300
EXPECTED_FEATURES = 20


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


def load_m1():
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"No existe la matriz M1 esperada:\n{SOURCE_PATH}")

    data = pd.read_parquet(SOURCE_PATH)

    required = {
        "pixel_id",
        *FEATURE_COLUMNS,
    }

    missing = required.difference(data.columns)

    if missing:
        raise RuntimeError(
            f"M1 no contiene todas las columnas requeridas: {sorted(missing)}"
        )

    return data


# ============================================================
# QA
# ============================================================


def validate_m1(data):
    feature_data = data[FEATURE_COLUMNS]

    qa = {
        "rows": len(data),
        "unique_pixels": int(data["pixel_id"].nunique()),
        "features": len(FEATURE_COLUMNS),
        "missing_values": int(feature_data.isna().sum().sum()),
        "infinite_values": int(np.isinf(feature_data.to_numpy(dtype=float)).sum()),
        "duplicated_pixels": int(data["pixel_id"].duplicated().sum()),
    }

    constant_features = [
        feature for feature in FEATURE_COLUMNS if feature_data[feature].nunique() <= 1
    ]

    qa["constant_features"] = constant_features

    if qa["rows"] != EXPECTED_CELLS:
        raise RuntimeError(f"M1 debe contener {EXPECTED_CELLS} filas")

    if qa["unique_pixels"] != EXPECTED_CELLS:
        raise RuntimeError(f"M1 debe contener {EXPECTED_CELLS} pixel_id únicos")

    if qa["features"] != EXPECTED_FEATURES:
        raise RuntimeError(
            f"M1 debe contener exactamente {EXPECTED_FEATURES} features candidatas"
        )

    if qa["missing_values"] != 0:
        raise RuntimeError("M1 contiene valores faltantes")

    if qa["infinite_values"] != 0:
        raise RuntimeError("M1 contiene valores infinitos")

    if qa["duplicated_pixels"] != 0:
        raise RuntimeError("M1 contiene pixel_id duplicados")

    if constant_features:
        raise RuntimeError(f"Existen features constantes: {constant_features}")

    return qa


# ============================================================
# CORRELACIÓN
# ============================================================


def build_correlation_matrix(data):
    return data[FEATURE_COLUMNS].corr(method="pearson")


def build_pair_table(
    correlation_matrix,
):
    rows = []

    for i, feature_a in enumerate(FEATURE_COLUMNS):
        for j in range(
            i + 1,
            len(FEATURE_COLUMNS),
        ):
            feature_b = FEATURE_COLUMNS[j]

            correlation = float(
                correlation_matrix.loc[
                    feature_a,
                    feature_b,
                ]
            )

            rows.append(
                {
                    "feature_a": (feature_a),
                    "feature_b": (feature_b),
                    "pearson_r": (correlation),
                    "abs_pearson_r": (abs(correlation)),
                    "above_threshold": (abs(correlation) >= CORRELATION_THRESHOLD),
                }
            )

    pairs = pd.DataFrame(rows)

    pairs = pairs.sort_values(
        "abs_pearson_r",
        ascending=False,
    ).reset_index(drop=True)

    return pairs


# ============================================================
# CLASIFICACIÓN DE PARES
# ============================================================


def feature_group(feature):
    if feature in TOPOGRAPHY_FEATURE_COLUMNS:
        return "topography"

    return "climate"


def classify_pairs(pairs):
    result = pairs.copy()

    result["group_a"] = result["feature_a"].map(feature_group)

    result["group_b"] = result["feature_b"].map(feature_group)

    result["pair_type"] = np.where(
        result["group_a"] == result["group_b"],
        result["group_a"] + "_" + result["group_b"],
        "climate_topography",
    )

    return result


# ============================================================
# FIGURA
# ============================================================


def save_heatmap(
    correlation_matrix,
    output_path,
):
    figure, axis = plt.subplots(figsize=(18, 16))

    image = axis.imshow(
        correlation_matrix.to_numpy(),
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
    )

    axis.set_xticks(range(len(FEATURE_COLUMNS)))

    axis.set_yticks(range(len(FEATURE_COLUMNS)))

    axis.set_xticklabels(
        FEATURE_COLUMNS,
        rotation=90,
        fontsize=8,
    )

    axis.set_yticklabels(
        FEATURE_COLUMNS,
        fontsize=8,
    )

    axis.set_title("M1 clima + topografía 1991-2020\nCorrelación de Pearson")

    for i in range(len(FEATURE_COLUMNS)):
        for j in range(len(FEATURE_COLUMNS)):
            value = correlation_matrix.iloc[i, j]

            axis.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=5,
            )

    figure.colorbar(
        image,
        ax=axis,
        label="Pearson r",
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


# ============================================================
# REPORTE
# ============================================================


def write_report(
    path,
    run_id,
    git_info,
    qa,
    pairs,
):
    high_pairs = pairs[pairs["above_threshold"]]

    high_cross = high_pairs[high_pairs["pair_type"] == "climate_topography"]

    high_topography = high_pairs[high_pairs["pair_type"] == "topography_topography"]

    lines = [
        "# OE2 - Actividad 2.1a",
        "",
        "# Diagnóstico de redundancia de M1",
        "",
        f"Run: `{run_id}`",
        "",
        "## Fuente",
        "",
        (f"- Run A1.7: `{SOURCE_RUN_ID}`"),
        ("- Escenario: M1 clima + topografía."),
        (f"- Features analizadas: {len(FEATURE_COLUMNS)}"),
        "",
        "## Código",
        "",
        (f"- Branch: `{git_info['branch']}`"),
        (f"- Commit: `{git_info['commit']}`"),
        "",
        "## QA de entrada",
        "",
        (f"- Celdas: {qa['rows']}"),
        (f"- Pixel ID únicos: {qa['unique_pixels']}"),
        (f"- Features: {qa['features']}"),
        (f"- Missing values: {qa['missing_values']}"),
        (f"- Infinite values: {qa['infinite_values']}"),
        "",
        "## Criterio de redundancia",
        "",
        (
            "Se calculó correlación de Pearson "
            "entre las 20 características "
            "candidatas del escenario M1."
        ),
        "",
        (
            "Se consideran pares candidatos "
            "a redundancia aquellos con "
            f"|r| >= "
            f"{CORRELATION_THRESHOLD:.2f}."
        ),
        "",
        (
            "La superación del umbral no implica "
            "eliminación automática. La selección "
            "se realizará posteriormente considerando "
            "redundancia estadística, significado "
            "físico e interpretabilidad."
        ),
        "",
        "## Pares sobre el umbral",
        "",
    ]

    if high_pairs.empty:
        lines.append(f"No se detectaron pares con |r| >= {CORRELATION_THRESHOLD:.2f}.")
    else:
        for row in high_pairs.itertuples(index=False):
            lines.append(
                f"- `{row.feature_a}` "
                f"<-> `{row.feature_b}`: "
                f"r = {row.pearson_r:.4f} "
                f"({row.pair_type})"
            )

    lines.extend(
        [
            "",
            "## Redundancia topográfica",
            "",
            (f"- Pares topografía-topografía sobre umbral: {len(high_topography)}"),
            (f"- Pares clima-topografía sobre umbral: {len(high_cross)}"),
            "",
            "## Estado",
            "",
            "**PASS**",
            "",
            (
                "Este run corresponde únicamente "
                "al diagnóstico de redundancia de M1. "
                "No se eliminaron features y aún "
                "no se aplicó z-score."
            ),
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
    print("OE2 - ACTIVIDAD 2.1a")
    print("DIAGNÓSTICO DE REDUNDANCIA M1")
    print("=============================")

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"m1_redundancy_{short_commit}"

    run_dir = OUTPUT_ROOT / run_id

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(f"Run ID: {run_id}")
    print(f"Commit: {git_info['commit']}")
    print(f"Branch: {git_info['branch']}")

    data = load_m1()

    print()
    print("QA M1")
    print("=====")

    qa = validate_m1(data)

    for key, value in qa.items():
        print(f"{key}: {value}")

    print()
    print("CALCULANDO CORRELACIONES")
    print("========================")

    correlation_matrix = build_correlation_matrix(data)

    pairs = build_pair_table(correlation_matrix)

    pairs = classify_pairs(pairs)

    high_pairs = pairs[pairs["above_threshold"]].copy()

    correlation_path = run_dir / "correlation_matrix.csv"

    pairs_path = run_dir / "correlation_pairs.csv"

    high_pairs_path = run_dir / "high_correlation_pairs.csv"

    heatmap_path = run_dir / "correlation_heatmap.png"

    metadata_path = run_dir / "metadata.json"

    manifest_path = run_dir / "manifest.json"

    report_path = run_dir / "report.md"

    correlation_matrix.to_csv(correlation_path)

    pairs.to_csv(
        pairs_path,
        index=False,
    )

    high_pairs.to_csv(
        high_pairs_path,
        index=False,
    )

    save_heatmap(
        correlation_matrix=(correlation_matrix),
        output_path=(heatmap_path),
    )

    pair_type_counts = high_pairs["pair_type"].value_counts().to_dict()

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.1a",
        "experiment": ("M1 Pearson correlation redundancy diagnosis"),
        "created_utc": (datetime.now(UTC).isoformat()),
        "source_run": (SOURCE_RUN_ID),
        "source_file": (relative_path(SOURCE_PATH)),
        "n_features": len(FEATURE_COLUMNS),
        "climate_features": len(CLIMATE_FEATURE_COLUMNS),
        "topography_features": len(TOPOGRAPHY_FEATURE_COLUMNS),
        "correlation_method": ("pearson"),
        "absolute_threshold": (CORRELATION_THRESHOLD),
        "n_pairs_total": len(pairs),
        "n_pairs_above_threshold": len(high_pairs),
        "high_pair_type_counts": (pair_type_counts),
        "qa": qa,
        "automatic_feature_removal": (False),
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
        "activity": "2.1a",
        "title": ("M1 correlation and redundancy diagnosis"),
        "status": "PASS",
        "git_commit": (git_info["commit"]),
        "git_branch": (git_info["branch"]),
        "source_run": (SOURCE_RUN_ID),
        "artifacts": {
            "correlation_matrix": (relative_path(correlation_path)),
            "all_pairs": (relative_path(pairs_path)),
            "high_correlation_pairs": (relative_path(high_pairs_path)),
            "heatmap": (relative_path(heatmap_path)),
            "metadata": (relative_path(metadata_path)),
            "report": (relative_path(report_path)),
        },
    }

    write_json(
        manifest_path,
        manifest,
    )

    write_report(
        path=report_path,
        run_id=run_id,
        git_info=git_info,
        qa=qa,
        pairs=pairs,
    )

    print()
    print("TOP 30 CORRELACIONES ABSOLUTAS")
    print("==============================")

    print(
        pairs[
            [
                "feature_a",
                "feature_b",
                "pearson_r",
                "abs_pearson_r",
                "pair_type",
            ]
        ]
        .head(30)
        .to_string(index=False)
    )

    print()
    print(f"PARES CON |r| >= {CORRELATION_THRESHOLD:.2f}")
    print("=" * 45)

    if high_pairs.empty:
        print("Ninguno.")
    else:
        print(
            high_pairs[
                [
                    "feature_a",
                    "feature_b",
                    "pearson_r",
                    "abs_pearson_r",
                    "pair_type",
                ]
            ].to_string(index=False)
        )

    print()
    print("RESUMEN POR TIPO DE PAR")
    print("=======================")

    if high_pairs.empty:
        print("Ninguno.")
    else:
        print(high_pairs["pair_type"].value_counts().to_string())

    print()
    print("RESULTADO")
    print("=========")
    print("Estado: PASS")
    print("Features eliminadas automáticamente: 0")
    print(f"Pares candidatos a redundancia: {len(high_pairs)}")

    print()
    print("RUN REGISTRADO")
    print("==============")
    print(f"Run ID: {run_id}")
    print(f"Matriz correlación: {correlation_path}")
    print(f"Pares: {pairs_path}")
    print(f"Pares >= umbral: {high_pairs_path}")
    print(f"Heatmap: {heatmap_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
