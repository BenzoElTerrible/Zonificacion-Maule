import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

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

OUTPUT_ROOT = ROOT / "data" / "processed" / "m1" / "act_2_1"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_1"

CORRELATION_THRESHOLD = 0.90

ALL_FEATURES = [
    *CLIMATE_FEATURE_COLUMNS,
    *TOPOGRAPHY_FEATURE_COLUMNS,
]


# ============================================================
# SELECCIÓN M1
# ============================================================

SELECTED_FEATURES = [
    "temp_mean_annual_c",
    "temp_annual_range_c",
    "precip_annual_mm",
    "precip_seasonality_cv_pct",
    "net_solar_radiation_mean_mj_m2_day",
    "vpd_mean_kpa",
    "wind_mean_vector_m_s",
    "relief_p90_p10_m",
]


EXCLUDED_FEATURES = {
    "temp_coldest_month_c": (
        "Alta redundancia con temperatura media anual y frecuencia de heladas."
    ),
    "temp_warmest_month_c": ("Alta redundancia con temperatura media anual."),
    "temp_seasonality_monthly_sd_c": (
        "Prácticamente equivalente a la amplitud térmica anual."
    ),
    "frost_days_mean_annual": (
        "Descriptor agroclimático relevante pero altamente redundante con "
        "el gradiente térmico. Se conserva para caracterización posterior."
    ),
    "precip_summer_djf_mm": (
        "Alta redundancia con otras métricas de precipitación regional."
    ),
    "precip_winter_jja_mm": (
        "Casi perfectamente correlacionada con precipitación anual "
        "y precipitación del mes más húmedo."
    ),
    "precip_wettest_month_mm": (
        "Casi perfectamente correlacionada con precipitación invernal "
        "y precipitación anual."
    ),
    "precip_driest_month_mm": (
        "Alta redundancia con precipitación estival y estacionalidad."
    ),
    "elevation_mean_m": (
        "Fuertemente redundante con el gradiente térmico ya representado "
        "por temp_mean_annual_c."
    ),
    "elevation_sd_m": (
        "Prácticamente equivalente a relief_p90_p10_m como descriptor "
        "de heterogeneidad altitudinal intrapíxel."
    ),
    "slope_mean_deg": (
        "Altamente redundante con las demás métricas de rugosidad. "
        "Se prioriza relief_p90_p10_m por su interpretación directa "
        "como heterogeneidad altitudinal dentro de la celda ERA5-Land."
    ),
    "tpi500_abs_mean_m": (
        "Altamente redundante con slope_mean_deg y con el bloque de "
        "rugosidad representado por relief_p90_p10_m."
    ),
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
# CARGA Y VALIDACIÓN
# ============================================================


def load_data():
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"No existe M1: {SOURCE_PATH}")

    data = pd.read_parquet(SOURCE_PATH)

    required = {
        "pixel_id",
        *ALL_FEATURES,
    }

    missing = required.difference(data.columns)

    if missing:
        raise RuntimeError(f"Faltan columnas: {sorted(missing)}")

    return data


def validate_selection_definition():
    selected = set(SELECTED_FEATURES)

    excluded = set(EXCLUDED_FEATURES)

    all_features = set(ALL_FEATURES)

    overlap = selected.intersection(excluded)

    uncovered = all_features - selected - excluded

    unexpected = selected.union(excluded) - all_features

    if overlap:
        raise RuntimeError(
            f"Features simultáneamente seleccionadas y excluidas: {sorted(overlap)}"
        )

    if uncovered:
        raise RuntimeError(f"Features sin decisión de selección: {sorted(uncovered)}")

    if unexpected:
        raise RuntimeError(
            f"Features desconocidas en la selección: {sorted(unexpected)}"
        )

    if len(SELECTED_FEATURES) != 8:
        raise RuntimeError("M1 v1 debe contener 8 features seleccionadas")


def validate_input(data):
    values = data[SELECTED_FEATURES]

    qa = {
        "rows": len(data),
        "unique_pixels": int(data["pixel_id"].nunique()),
        "candidate_features": len(ALL_FEATURES),
        "selected_features": len(SELECTED_FEATURES),
        "excluded_features": len(EXCLUDED_FEATURES),
        "missing_values": int(values.isna().sum().sum()),
        "infinite_values": int(np.isinf(values.to_numpy(dtype=float)).sum()),
        "duplicated_pixels": int(data["pixel_id"].duplicated().sum()),
    }

    if qa["rows"] != 300:
        raise RuntimeError("Se esperaban 300 celdas")

    if qa["unique_pixels"] != 300:
        raise RuntimeError("Se esperaban 300 pixel_id únicos")

    if qa["candidate_features"] != 20:
        raise RuntimeError("Se esperaban 20 features candidatas")

    if qa["selected_features"] != 8:
        raise RuntimeError("Se esperaban 8 features seleccionadas")

    if qa["missing_values"] != 0:
        raise RuntimeError("Existen valores faltantes")

    if qa["infinite_values"] != 0:
        raise RuntimeError("Existen valores infinitos")

    if qa["duplicated_pixels"] != 0:
        raise RuntimeError("Existen pixel_id duplicados")

    return qa


# ============================================================
# SELECCIÓN Y ESTANDARIZACIÓN
# ============================================================


def build_selected_matrix(data):
    columns = [
        "pixel_id",
        *SELECTED_FEATURES,
    ]

    return data[columns].copy()


def standardize(selected):
    scaler = StandardScaler()

    x = selected[SELECTED_FEATURES].to_numpy()

    x_scaled = scaler.fit_transform(x)

    standardized = selected[["pixel_id"]].copy()

    standardized[SELECTED_FEATURES] = x_scaled

    scaler_table = pd.DataFrame(
        {
            "feature": SELECTED_FEATURES,
            "mean": scaler.mean_,
            "scale": scaler.scale_,
            "variance": scaler.var_,
        }
    )

    return (
        standardized,
        scaler,
        scaler_table,
    )


def validate_standardized(
    standardized,
):
    values = standardized[SELECTED_FEATURES]

    means = values.mean()

    stds = values.std(ddof=0)

    qa = {
        "rows": len(standardized),
        "features": len(SELECTED_FEATURES),
        "missing_values": int(values.isna().sum().sum()),
        "infinite_values": int(np.isinf(values.to_numpy()).sum()),
        "max_abs_feature_mean": float(means.abs().max()),
        "max_abs_std_deviation_from_one": float((stds - 1.0).abs().max()),
    }

    if qa["rows"] != 300:
        raise RuntimeError("Matriz estandarizada debe contener 300 filas")

    if qa["features"] != 8:
        raise RuntimeError("Matriz estandarizada debe contener 8 features")

    if qa["missing_values"] != 0:
        raise RuntimeError("Matriz estandarizada contiene missing")

    if qa["infinite_values"] != 0:
        raise RuntimeError("Matriz estandarizada contiene infinitos")

    if qa["max_abs_feature_mean"] > 1e-10:
        raise RuntimeError(
            "Las medias estandarizadas no están suficientemente cerca de cero"
        )

    if qa["max_abs_std_deviation_from_one"] > 1e-10:
        raise RuntimeError(
            "Las desviaciones estándar no están suficientemente cerca de uno"
        )

    return qa


def build_selected_correlations(
    selected,
):
    return selected[SELECTED_FEATURES].corr(method="pearson")


# ============================================================
# REPORTE
# ============================================================


def write_report(
    path,
    run_id,
    git_info,
    input_qa,
    standardization_qa,
    selected_correlations,
):
    retained_high = []

    for i, feature_a in enumerate(SELECTED_FEATURES):
        for feature_b in SELECTED_FEATURES[i + 1 :]:
            value = float(
                selected_correlations.loc[
                    feature_a,
                    feature_b,
                ]
            )

            if abs(value) >= CORRELATION_THRESHOLD:
                retained_high.append(
                    (
                        feature_a,
                        feature_b,
                        value,
                    )
                )

    lines = [
        "# OE2 - Actividad 2.1b",
        "",
        "# Selección de variables y estandarización de M1",
        "",
        f"Run: `{run_id}`",
        "",
        "## Estrategia de selección",
        "",
        (
            "El bloque climático de M1 conserva las mismas siete "
            "variables utilizadas por M0 para mantener una comparación "
            "controlada entre escenarios."
        ),
        "",
        (
            "Las cinco variables topográficas fueron evaluadas como "
            "candidatas adicionales. La elevación media fue excluida "
            "por su fuerte redundancia con el gradiente térmico."
        ),
        "",
        (
            "Las cuatro métricas restantes de heterogeneidad del relieve "
            "formaron un bloque altamente correlacionado. Se seleccionó "
            "`relief_p90_p10_m` como representante por expresar de forma "
            "directa y robusta la heterogeneidad altitudinal dentro de "
            "cada celda ERA5-Land."
        ),
        "",
        "### Variables retenidas",
        "",
    ]

    for feature in SELECTED_FEATURES:
        lines.append(f"- `{feature}`")

    lines.extend(
        [
            "",
            "### Variables excluidas",
            "",
        ]
    )

    for feature, reason in EXCLUDED_FEATURES.items():
        lines.append(f"- `{feature}`: {reason}")

    lines.extend(
        [
            "",
            "## Estandarización",
            "",
            (
                "Las ocho variables seleccionadas fueron "
                "estandarizadas mediante StandardScaler:"
            ),
            "",
            "`z = (x - media) / desviación estándar`",
            "",
            (
                "El escalador fue ajustado exclusivamente "
                "sobre las 300 celdas del escenario M1 "
                "1991-2020."
            ),
            "",
            "## QA",
            "",
            (f"- Celdas entrada: {input_qa['rows']}"),
            (f"- Variables candidatas: {input_qa['candidate_features']}"),
            (f"- Variables seleccionadas: {input_qa['selected_features']}"),
            (f"- Missing estandarizado: {standardization_qa['missing_values']}"),
            (f"- Máximo |media z|: {standardization_qa['max_abs_feature_mean']:.3e}"),
            (
                "- Máxima desviación de sd=1: "
                f"{standardization_qa['max_abs_std_deviation_from_one']:.3e}"
            ),
            "",
            "## Correlaciones >= 0.90 retenidas deliberadamente",
            "",
        ]
    )

    if retained_high:
        for (
            feature_a,
            feature_b,
            value,
        ) in retained_high:
            lines.append(f"- `{feature_a}` <-> `{feature_b}`: r = {value:.4f}")
    else:
        lines.append("Ninguna.")

    lines.extend(
        [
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
    print("OE2 - ACTIVIDAD 2.1b")
    print("SELECCIÓN + Z-SCORE M1")
    print("======================")

    validate_selection_definition()

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"m1_standardized_{short_commit}"

    data_dir = OUTPUT_ROOT / run_id

    run_dir = RUNS_ROOT / run_id

    data_dir.mkdir(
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

    data = load_data()

    input_qa = validate_input(data)

    print()
    print("SELECCIÓN DE FEATURES")
    print("=====================")

    print(f"Originales: {len(ALL_FEATURES)}")

    print(f"Seleccionadas: {len(SELECTED_FEATURES)}")

    for feature in SELECTED_FEATURES:
        print(f"  + {feature}")

    print()
    print(f"Excluidas: {len(EXCLUDED_FEATURES)}")

    for feature in EXCLUDED_FEATURES:
        print(f"  - {feature}")

    selected = build_selected_matrix(data)

    (
        standardized,
        scaler,
        scaler_table,
    ) = standardize(selected)

    standardization_qa = validate_standardized(standardized)

    selected_correlations = build_selected_correlations(selected)

    print()
    print("QA ESTANDARIZACIÓN")
    print("==================")

    for key, value in standardization_qa.items():
        print(f"{key}: {value}")

    print()
    print("CORRELACIONES >= 0.90 RETENIDAS")
    print("===============================")

    retained_high = []

    for i, feature_a in enumerate(SELECTED_FEATURES):
        for feature_b in SELECTED_FEATURES[i + 1 :]:
            value = float(
                selected_correlations.loc[
                    feature_a,
                    feature_b,
                ]
            )

            if abs(value) >= CORRELATION_THRESHOLD:
                retained_high.append(
                    (
                        feature_a,
                        feature_b,
                        value,
                    )
                )

    if retained_high:
        for (
            feature_a,
            feature_b,
            value,
        ) in retained_high:
            print(f"{feature_a} <-> {feature_b}: {value:.6f}")
    else:
        print("Ninguna.")

    selected_path = data_dir / "m1_selected_raw.parquet"

    standardized_path = data_dir / "m1_standardized.parquet"

    standardized_csv_path = data_dir / "m1_standardized.csv"

    scaler_path = run_dir / "scaler_parameters.csv"

    correlations_path = run_dir / "selected_correlation_matrix.csv"

    metadata_path = run_dir / "metadata.json"

    manifest_path = run_dir / "manifest.json"

    report_path = run_dir / "report.md"

    selected.to_parquet(
        selected_path,
        index=False,
    )

    standardized.to_parquet(
        standardized_path,
        index=False,
    )

    standardized.to_csv(
        standardized_csv_path,
        index=False,
    )

    scaler_table.to_csv(
        scaler_path,
        index=False,
    )

    selected_correlations.to_csv(correlations_path)

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.1b",
        "created_utc": (datetime.now(UTC).isoformat()),
        "source_run": (SOURCE_RUN_ID),
        "source_file": (relative_path(SOURCE_PATH)),
        "selection_strategy": (
            "Preserve M0 climate block and add "
            "one nonredundant topographic relief dimension"
        ),
        "selected_features": (SELECTED_FEATURES),
        "excluded_features": (EXCLUDED_FEATURES),
        "standardization": {
            "method": ("StandardScaler"),
            "with_mean": (scaler.with_mean),
            "with_std": (scaler.with_std),
        },
        "input_qa": (input_qa),
        "standardization_qa": (standardization_qa),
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
        "activity": "2.1b",
        "title": ("M1 feature selection and standardization"),
        "status": "PASS",
        "git_commit": (git_info["commit"]),
        "git_branch": (git_info["branch"]),
        "source_run": (SOURCE_RUN_ID),
        "artifacts": {
            "selected_raw": (relative_path(selected_path)),
            "standardized_parquet": (relative_path(standardized_path)),
            "standardized_csv": (relative_path(standardized_csv_path)),
            "scaler_parameters": (relative_path(scaler_path)),
            "selected_correlations": (relative_path(correlations_path)),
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
        input_qa=input_qa,
        standardization_qa=(standardization_qa),
        selected_correlations=(selected_correlations),
    )

    print()
    print("RESULTADO")
    print("=========")
    print("Estado: PASS")
    print(f"Matriz para PCA: 300 x {len(SELECTED_FEATURES)}")

    print()
    print("RUN REGISTRADO")
    print("==============")
    print(f"Run ID: {run_id}")
    print(f"M1 seleccionado: {selected_path}")
    print(f"M1 estandarizado: {standardized_path}")
    print(f"Scaler: {scaler_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
