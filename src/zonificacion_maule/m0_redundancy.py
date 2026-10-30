import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from zonificacion_maule.era5 import get_git_info


ROOT = Path(__file__).resolve().parents[2]

ACT15_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe1" / "act_1_5"
)

RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_1"
)


CLIMATE_DOMAIN_PATH = (
    ROOT
    / "data"
    / "processed"
    / "era5_climate_domain.parquet"
)

CORRELATION_THRESHOLD = 0.90


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def relative_path(path):
    return str(path.relative_to(ROOT))


def resolve_source():
    metadata_files = list(
        ACT15_RUNS_ROOT.glob("*/metadata.json")
    )

    if not metadata_files:
        raise FileNotFoundError(
            "No existen runs de la Actividad 1.5"
        )

    metadata_path = max(
        metadata_files,
        key=lambda path: path.stat().st_mtime,
    )

    with open(metadata_path, encoding="utf-8") as file:
        metadata = json.load(file)

    source_run = metadata["run_id"]
    source_path = ROOT / metadata["features_parquet"]
    feature_columns = metadata["feature_columns"]

    if not source_path.exists():
        raise FileNotFoundError(source_path)

    return (
        source_run,
        source_path,
        feature_columns,
    )



def expected_pixels():
    if not CLIMATE_DOMAIN_PATH.exists():
        raise FileNotFoundError(
            CLIMATE_DOMAIN_PATH
        )

    domain = pd.read_parquet(
        CLIMATE_DOMAIN_PATH,
        columns=["era5_available"],
    )

    return int(
        domain["era5_available"].sum()
    )


def main():
    print()
    print("OE2 - ACTIVIDAD 2.1")
    print("DIAGNÓSTICO DE REDUNDANCIA")
    print("==========================")

    git_info = get_git_info()

    short_commit = (
        git_info["commit"][:7]
        if git_info["commit"]
        else "unknown"
    )

    run_id = f"m0_redundancy_{short_commit}"

    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (
        source_run,
        source_path,
        feature_columns,
    ) = resolve_source()

    print()
    print("FUENTE")
    print("======")
    print(f"Run A1.5: {source_run}")
    print(f"Archivo: {source_path}")

    data = pd.read_parquet(source_path)

    missing_columns = (
        set(feature_columns)
        - set(data.columns)
    )

    if missing_columns:
        raise RuntimeError(
            f"Faltan variables: {sorted(missing_columns)}"
        )

    values = data[feature_columns].copy()

    expected_n = expected_pixels()

    input_qa = {
        "rows": int(len(data)),
        "unique_pixels": int(
            data["pixel_id"].nunique()
        ),
        "feature_count": int(
            len(feature_columns)
        ),
        "missing_values": int(
            values.isna().sum().sum()
        ),
        "infinite_values": int(
            np.isinf(values.to_numpy()).sum()
        ),
        "duplicated_pixels": int(
            data["pixel_id"].duplicated().sum()
        ),
    }

    print()
    print("QA ENTRADA")
    print("==========")

    for key, value in input_qa.items():
        print(f"{key}: {value}")

    if input_qa["rows"] != expected_n:
        raise RuntimeError(
            f"Se esperaban {expected_n} celdas; hay "
            f"{input_qa['rows']}"
        )

    if input_qa["unique_pixels"] != expected_n:
        raise RuntimeError(
            f"Se esperaban {expected_n} pixel_id únicos"
        )

    if input_qa["missing_values"] != 0:
        raise RuntimeError(
            "Existen valores faltantes"
        )

    if input_qa["infinite_values"] != 0:
        raise RuntimeError(
            "Existen valores infinitos"
        )

    if input_qa["duplicated_pixels"] != 0:
        raise RuntimeError(
            "Existen pixel_id duplicados"
        )

    # --------------------------------------------------------
    # VARIABILIDAD
    # --------------------------------------------------------

    variability = pd.DataFrame(
        {
            "feature": feature_columns,
            "mean": values.mean().values,
            "std": values.std(ddof=0).values,
            "min": values.min().values,
            "max": values.max().values,
        }
    )

    variability["range"] = (
        variability["max"]
        - variability["min"]
    )

    variability["near_zero_variance"] = (
        variability["std"].abs() < 1e-12
    )

    # --------------------------------------------------------
    # CORRELACIÓN COMPLETA 15 x 15
    # --------------------------------------------------------

    corr = values.corr(method="pearson")

    pairs = []

    for i, feature_a in enumerate(feature_columns):
        for feature_b in feature_columns[i + 1:]:
            r = float(
                corr.loc[
                    feature_a,
                    feature_b,
                ]
            )

            pairs.append(
                {
                    "feature_a": feature_a,
                    "feature_b": feature_b,
                    "r": r,
                    "abs_r": abs(r),
                    "flag_ge_090": (
                        abs(r)
                        >= CORRELATION_THRESHOLD
                    ),
                }
            )

    pairs = pd.DataFrame(pairs)

    pairs = pairs.sort_values(
        "abs_r",
        ascending=False,
    ).reset_index(drop=True)

    high_pairs = (
        pairs[
            pairs["flag_ge_090"]
        ]
        .copy()
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # SALIDAS
    # --------------------------------------------------------

    correlation_path = (
        run_dir
        / "full_correlation_matrix.csv"
    )

    pairs_path = (
        run_dir
        / "all_correlation_pairs.csv"
    )

    high_pairs_path = (
        run_dir
        / "high_correlation_pairs_ge_090.csv"
    )

    variability_path = (
        run_dir
        / "feature_variability.csv"
    )

    metadata_path = (
        run_dir / "metadata.json"
    )

    report_path = (
        run_dir / "report.md"
    )

    corr.to_csv(correlation_path)

    pairs.to_csv(
        pairs_path,
        index=False,
    )

    high_pairs.to_csv(
        high_pairs_path,
        index=False,
    )

    variability.to_csv(
        variability_path,
        index=False,
    )

    status = "PASS"

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.1",
        "stage": "redundancy_diagnostic",
        "created_utc": (
            datetime.now(UTC).isoformat()
        ),
        "source_run": source_run,
        "source_file": (
            relative_path(source_path)
        ),
        "feature_columns": (
            feature_columns
        ),
        "correlation_method": "pearson",
        "correlation_threshold": (
            CORRELATION_THRESHOLD
        ),
        "input_qa": input_qa,
        "high_correlation_pair_count": int(
            len(high_pairs)
        ),
        "near_zero_variance_features": (
            variability.loc[
                variability[
                    "near_zero_variance"
                ],
                "feature",
            ].tolist()
        ),
        "status": status,
        "git": git_info,
    }

    write_json(
        metadata_path,
        metadata,
    )

    lines = [
        "# OE2 - Actividad 2.1",
        "",
        "# Diagnóstico de redundancia",
        "",
        f"Run: `{run_id}`",
        "",
        "## Entrada",
        "",
        f"- Celdas: {input_qa['rows']}",
        (
            f"- Descriptores: "
            f"{input_qa['feature_count']}"
        ),
        (
            f"- Missing: "
            f"{input_qa['missing_values']}"
        ),
        (
            f"- Infinitos: "
            f"{input_qa['infinite_values']}"
        ),
        "",
        "## Criterio",
        "",
        (
            "Se calculó la correlación de Pearson "
            "entre los 15 descriptores."
        ),
        (
            f"`|r| >= {CORRELATION_THRESHOLD:.2f}` "
            "se utiliza como bandera de redundancia "
            "para revisión, no como eliminación "
            "automática."
        ),
        "",
        "## Pares señalados",
        "",
    ]

    if high_pairs.empty:
        lines.append(
            "- Ningún par superó el umbral."
        )
    else:
        for row in high_pairs.itertuples(
            index=False
        ):
            lines.append(
                f"- `{row.feature_a}` ↔ "
                f"`{row.feature_b}`: "
                f"r = {row.r:.4f}"
            )

    lines.extend(
        [
            "",
            "## Estado",
            "",
            "**PASS**",
            "",
        ]
    )

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # TERMINAL
    # --------------------------------------------------------

    print()
    print("VARIABLES SIN VARIACIÓN")
    print("=======================")

    zero = variability[
        variability[
            "near_zero_variance"
        ]
    ]

    if zero.empty:
        print("Ninguna.")
    else:
        print(
            zero[
                ["feature", "std"]
            ].to_string(index=False)
        )

    print()
    print(
        "PARES CON |r| >= "
        f"{CORRELATION_THRESHOLD:.2f}"
    )
    print("=======================")

    if high_pairs.empty:
        print("Ninguno.")
    else:
        print(
            high_pairs[
                [
                    "feature_a",
                    "feature_b",
                    "r",
                    "abs_r",
                ]
            ].to_string(
                index=False
            )
        )

    print()
    print("TOP 20 CORRELACIONES ABSOLUTAS")
    print("=============================")

    print(
        pairs[
            [
                "feature_a",
                "feature_b",
                "r",
                "abs_r",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )

    print()
    print("RESULTADO")
    print("=========")
    print("Estado: PASS")
    print(
        "Matriz diagnosticada: "
        f"{len(data)} x "
        f"{len(feature_columns)}"
    )
    print(
        "Pares |r| >= 0.90: "
        f"{len(high_pairs)}"
    )

    print()
    print("RUN REGISTRADO")
    print("==============")
    print(f"Run ID: {run_id}")
    print(
        "Matriz correlación: "
        f"{correlation_path}"
    )
    print(
        "Pares redundantes: "
        f"{high_pairs_path}"
    )
    print(
        "Variabilidad: "
        f"{variability_path}"
    )
    print(
        f"Metadata: {metadata_path}"
    )
    print(
        f"Reporte: {report_path}"
    )


if __name__ == "__main__":
    main()
