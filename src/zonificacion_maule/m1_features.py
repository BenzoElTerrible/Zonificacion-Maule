import json
from datetime import UTC, datetime
from pathlib import Path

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

M0_SOURCE_RUN_ID = "m0_features_1991_2020_0832ec9"

M0_SOURCE_PATH = (
    ROOT
    / "data"
    / "processed"
    / "era5"
    / "act_1_5"
    / M0_SOURCE_RUN_ID
    / "m0_features_1991_2020.parquet"
)

TOPOGRAPHY_SOURCE_RUN_ID = "topography_e2aa21f"

TOPOGRAPHY_SOURCE_PATH = (
    ROOT
    / "data"
    / "processed"
    / "topography"
    / "act_1_6"
    / TOPOGRAPHY_SOURCE_RUN_ID
    / "topography_m1_features.parquet"
)

PROCESSED_ROOT = ROOT / "data" / "processed" / "m1" / "act_1_7"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe1" / "act_1_7"

EXPECTED_CELLS = 300
BASELINE_START_YEAR = 1991
BASELINE_END_YEAR = 2020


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
# CARGA DE M0
# ============================================================


def load_m0():
    if not M0_SOURCE_PATH.exists():
        raise FileNotFoundError(
            f"No existe la matriz climática M0 esperada:\n{M0_SOURCE_PATH}"
        )

    data = pd.read_parquet(M0_SOURCE_PATH)

    required = {
        "pixel_id",
        *CLIMATE_FEATURE_COLUMNS,
    }

    missing = required.difference(data.columns)

    if missing:
        raise RuntimeError(
            f"M0 no contiene todas las columnas requeridas: {sorted(missing)}"
        )

    selected = data[
        [
            "pixel_id",
            *CLIMATE_FEATURE_COLUMNS,
        ]
    ].copy()

    if len(selected) != EXPECTED_CELLS:
        raise RuntimeError(
            "M0 debe contener exactamente "
            f"{EXPECTED_CELLS} celdas y contiene "
            f"{len(selected)}"
        )

    if not selected["pixel_id"].is_unique:
        raise RuntimeError("M0 contiene pixel_id duplicados")

    return selected


# ============================================================
# CARGA DE TOPOGRAFÍA
# ============================================================


def load_topography():
    if not TOPOGRAPHY_SOURCE_PATH.exists():
        raise FileNotFoundError(
            f"No existe la matriz topográfica validada:\n{TOPOGRAPHY_SOURCE_PATH}"
        )

    data = pd.read_parquet(TOPOGRAPHY_SOURCE_PATH)

    required = {
        "pixel_id",
        *TOPOGRAPHY_FEATURE_COLUMNS,
    }

    missing = required.difference(data.columns)

    if missing:
        raise RuntimeError(
            "La matriz topográfica no contiene "
            "todas las columnas requeridas: "
            f"{sorted(missing)}"
        )

    selected = data[
        [
            "pixel_id",
            *TOPOGRAPHY_FEATURE_COLUMNS,
        ]
    ].copy()

    if len(selected) != EXPECTED_CELLS:
        raise RuntimeError(
            "La matriz topográfica debe contener exactamente "
            f"{EXPECTED_CELLS} celdas y contiene "
            f"{len(selected)}"
        )

    if not selected["pixel_id"].is_unique:
        raise RuntimeError("La matriz topográfica contiene pixel_id duplicados")

    return selected


# ============================================================
# COMPATIBILIDAD DE DOMINIOS
# ============================================================


def validate_source_domains(
    m0,
    topography,
):
    m0_ids = set(m0["pixel_id"])

    topo_ids = set(topography["pixel_id"])

    only_m0 = sorted(m0_ids - topo_ids)

    only_topography = sorted(topo_ids - m0_ids)

    if only_m0 or only_topography:
        raise RuntimeError(
            "M0 y topografía no comparten exactamente "
            "el mismo dominio. "
            f"Solo M0={only_m0}; "
            f"solo topografía={only_topography}"
        )

    return {
        "m0_cells": len(m0_ids),
        "topography_cells": len(topo_ids),
        "shared_cells": len(m0_ids.intersection(topo_ids)),
        "only_m0": len(only_m0),
        "only_topography": len(only_topography),
        "status": "PASS",
    }


# ============================================================
# CONSTRUCCIÓN DE M1
# ============================================================


def build_m1(
    m0,
    topography,
):
    m1 = m0.merge(
        topography,
        on="pixel_id",
        how="inner",
        validate="one_to_one",
    )

    return m1


# ============================================================
# QA
# ============================================================


def validate_m1(
    m1,
    expected_ids,
):
    all_features = [
        *CLIMATE_FEATURE_COLUMNS,
        *TOPOGRAPHY_FEATURE_COLUMNS,
    ]

    if len(m1) != EXPECTED_CELLS:
        raise RuntimeError(
            f"M1 debe contener exactamente {EXPECTED_CELLS} filas y contiene {len(m1)}"
        )

    if not m1["pixel_id"].is_unique:
        raise RuntimeError("M1 contiene pixel_id duplicados")

    actual_ids = set(m1["pixel_id"])

    if actual_ids != expected_ids:
        raise RuntimeError("M1 no conserva exactamente el dominio de M0")

    missing_values = int(m1[all_features].isna().sum().sum())

    if missing_values != 0:
        raise RuntimeError(f"M1 contiene {missing_values} valores faltantes")

    infinite_values = int(np.isinf(m1[all_features].to_numpy(dtype=float)).sum())

    if infinite_values != 0:
        raise RuntimeError(f"M1 contiene {infinite_values} valores infinitos")

    duplicate_feature_names = len(all_features) - len(set(all_features))

    if duplicate_feature_names != 0:
        raise RuntimeError(
            "Existen nombres de features duplicados entre M0 y topografía"
        )

    return {
        "rows": len(m1),
        "unique_pixel_ids": int(m1["pixel_id"].nunique()),
        "climate_features": len(CLIMATE_FEATURE_COLUMNS),
        "topography_features": len(TOPOGRAPHY_FEATURE_COLUMNS),
        "total_candidate_features": len(all_features),
        "missing_values": missing_values,
        "infinite_values": infinite_values,
        "status": "PASS",
    }


# ============================================================
# REPORTE
# ============================================================


def write_report(
    path,
    run_id,
    git_info,
    domain_qa,
    m1_qa,
):
    lines = [
        "# OE1 - Actividad 1.7",
        "",
        "## Construcción del escenario M1 clima + topografía",
        "",
        f"- Run ID: `{run_id}`",
        f"- Commit: `{git_info['commit']}`",
        f"- Branch: `{git_info['branch']}`",
        "",
        "## Fuentes",
        "",
        f"- M0: `{M0_SOURCE_RUN_ID}`",
        f"- Topografía: `{TOPOGRAPHY_SOURCE_RUN_ID}`",
        "",
        "## Definición",
        "",
        (
            "M1 se construye mediante un join uno a uno por `pixel_id` "
            "entre las 15 características climáticas candidatas de M0 "
            "y los cinco descriptores topográficos de Copernicus "
            "validados en la Actividad 1.6."
        ),
        "",
        "## Compatibilidad del dominio",
        "",
    ]

    for key, value in domain_qa.items():
        lines.append(f"- {key}: {value}")

    lines.extend(
        [
            "",
            "## QA de M1",
            "",
        ]
    )

    for key, value in m1_qa.items():
        lines.append(f"- {key}: {value}")

    lines.extend(
        [
            "",
            "## Características climáticas candidatas",
            "",
        ]
    )

    for feature in CLIMATE_FEATURE_COLUMNS:
        lines.append(f"- `{feature}`")

    lines.extend(
        [
            "",
            "## Características topográficas candidatas",
            "",
        ]
    )

    for feature in TOPOGRAPHY_FEATURE_COLUMNS:
        lines.append(f"- `{feature}`")

    lines.extend(
        [
            "",
            "## Alcance de esta actividad",
            "",
            (
                "La Actividad 1.7 únicamente construye y valida la matriz "
                "candidata M1. No realiza selección por redundancia, "
                "estandarización, PCA ni clustering."
            ),
            "",
            "## Estado: **PASS**",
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
    print("OE1 - ACTIVIDAD 1.7")
    print("CONSTRUCCIÓN DEL ESCENARIO M1")
    print("=============================")

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"m1_features_{BASELINE_START_YEAR}_{BASELINE_END_YEAR}_{short_commit}"

    processed_run_dir = PROCESSED_ROOT / run_id

    run_dir = RUNS_ROOT / run_id

    processed_run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(f"Run ID: {run_id}")
    print(f"Commit: {git_info['commit']}")
    print(f"Branch: {git_info['branch']}")

    print()
    print("CARGANDO M0")
    print("===========")

    m0 = load_m0()

    print(f"Celdas M0: {len(m0)}")
    print(f"Features climáticas: {len(CLIMATE_FEATURE_COLUMNS)}")

    print()
    print("CARGANDO TOPOGRAFÍA")
    print("===================")

    topography = load_topography()

    print(f"Celdas topografía: {len(topography)}")
    print(f"Features topográficas: {len(TOPOGRAPHY_FEATURE_COLUMNS)}")

    print()
    print("VALIDANDO DOMINIOS")
    print("==================")

    domain_qa = validate_source_domains(
        m0,
        topography,
    )

    print(f"Celdas compartidas: {domain_qa['shared_cells']}")
    print("Compatibilidad: PASS")

    print()
    print("CONSTRUYENDO M1")
    print("===============")

    m1 = build_m1(
        m0,
        topography,
    )

    m1_qa = validate_m1(
        m1,
        expected_ids=set(m0["pixel_id"]),
    )

    print(f"Filas M1: {m1_qa['rows']}")
    print(f"Features candidatas: {m1_qa['total_candidate_features']}")
    print(f"Missing: {m1_qa['missing_values']}")
    print(f"Infinitos: {m1_qa['infinite_values']}")
    print("QA M1: PASS")

    output_path = processed_run_dir / "m1_features_1991_2020.parquet"

    feature_list_path = processed_run_dir / "m1_feature_list.json"

    qa_path = run_dir / "qa.json"

    metadata_path = run_dir / "metadata.json"

    report_path = run_dir / "report.md"

    m1.to_parquet(
        output_path,
        index=False,
    )

    write_json(
        feature_list_path,
        {
            "climate": (CLIMATE_FEATURE_COLUMNS),
            "topography": (TOPOGRAPHY_FEATURE_COLUMNS),
            "all_candidate_features": [
                *CLIMATE_FEATURE_COLUMNS,
                *TOPOGRAPHY_FEATURE_COLUMNS,
            ],
        },
    )

    write_json(
        qa_path,
        {
            "domain": domain_qa,
            "m1": m1_qa,
        },
    )

    metadata = {
        "activity": "1.7",
        "title": ("Construcción del escenario M1 clima + topografía"),
        "run_id": run_id,
        "created_at_utc": (datetime.now(UTC).isoformat()),
        "git": git_info,
        "sources": {
            "m0_run_id": (M0_SOURCE_RUN_ID),
            "m0_path": relative_path(M0_SOURCE_PATH),
            "topography_run_id": (TOPOGRAPHY_SOURCE_RUN_ID),
            "topography_path": (relative_path(TOPOGRAPHY_SOURCE_PATH)),
        },
        "feature_counts": {
            "climate": len(CLIMATE_FEATURE_COLUMNS),
            "topography": len(TOPOGRAPHY_FEATURE_COLUMNS),
            "total": (len(CLIMATE_FEATURE_COLUMNS) + len(TOPOGRAPHY_FEATURE_COLUMNS)),
        },
        "domain_qa": domain_qa,
        "m1_qa": m1_qa,
        "output": relative_path(output_path),
    }

    write_json(
        metadata_path,
        metadata,
    )

    write_report(
        path=report_path,
        run_id=run_id,
        git_info=git_info,
        domain_qa=domain_qa,
        m1_qa=m1_qa,
    )

    print()
    print("SALIDAS")
    print("=======")

    print(f"M1: {output_path}")
    print(f"QA: {qa_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Reporte: {report_path}")

    print()
    print("ACTIVIDAD 1.7: PASS")


if __name__ == "__main__":
    main()
