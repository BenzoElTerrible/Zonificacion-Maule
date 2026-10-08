import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from zonificacion_maule.era5 import get_git_info

ROOT = Path(__file__).resolve().parents[2]

SOURCE_RUN_ID = "m0_features_1991_2020_0832ec9"

SOURCE_PATH = (
    ROOT
    / "data"
    / "processed"
    / "era5"
    / "act_1_5"
    / SOURCE_RUN_ID
    / "m0_features_1991_2020.parquet"
)

OUTPUT_ROOT = ROOT / "data" / "processed" / "m0" / "act_2_1"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe2" / "act_2_1"


SELECTED_FEATURES = [
    "temp_mean_annual_c",
    "temp_annual_range_c",
    "precip_annual_mm",
    "precip_seasonality_cv_pct",
    "net_solar_radiation_mean_mj_m2_day",
    "vpd_mean_kpa",
    "wind_mean_vector_m_s",
]


EXCLUDED_FEATURES = {
    "temp_coldest_month_c": (
        "Alta redundancia con temperatura media anual y frecuencia de heladas."
    ),
    "temp_warmest_month_c": ("Alta redundancia con temperatura media anual."),
    "temp_seasonality_monthly_sd_c": (
        "Prácticamente equivalente a la amplitud térmica anual en el dominio estudiado."
    ),
    "frost_days_mean_annual": (
        "Descriptor agroclimático relevante, pero altamente "
        "redundante con el gradiente térmico. Se conserva "
        "para caracterización posterior de las zonas."
    ),
    "precip_summer_djf_mm": (
        "Alta redundancia con otras métricas de precipitación regional."
    ),
    "precip_winter_jja_mm": (
        "Casi perfectamente correlacionada con precipitación anual y mes más húmedo."
    ),
    "precip_wettest_month_mm": (
        "Casi perfectamente correlacionada con precipitación invernal y anual."
    ),
    "precip_driest_month_mm": (
        "Alta redundancia con precipitación estival y estacionalidad."
    ),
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


def load_data():
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"No existe M0: {SOURCE_PATH}")

    data = pd.read_parquet(SOURCE_PATH)

    required = [
        "pixel_id",
        "longitude",
        "latitude",
        *SELECTED_FEATURES,
    ]

    missing = set(required) - set(data.columns)

    if missing:
        raise RuntimeError(f"Faltan columnas: {sorted(missing)}")

    return data


def validate_input(data):
    values = data[SELECTED_FEATURES]

    qa = {
        "rows": len(data),
        "unique_pixels": int(data["pixel_id"].nunique()),
        "selected_features": len(SELECTED_FEATURES),
        "missing_values": int(values.isna().sum().sum()),
        "infinite_values": int(np.isinf(values.to_numpy()).sum()),
        "duplicated_pixels": int(data["pixel_id"].duplicated().sum()),
    }

    if qa["rows"] != 300:
        raise RuntimeError("Se esperaban 300 celdas")

    if qa["unique_pixels"] != 300:
        raise RuntimeError("Se esperaban 300 pixel_id únicos")

    if qa["missing_values"] != 0:
        raise RuntimeError("Existen valores faltantes")

    if qa["infinite_values"] != 0:
        raise RuntimeError("Existen valores infinitos")

    if qa["duplicated_pixels"] != 0:
        raise RuntimeError("Existen pixel_id duplicados")

    return qa


def build_selected_matrix(data):
    columns = [
        "pixel_id",
        "longitude",
        "latitude",
        *SELECTED_FEATURES,
    ]

    return data[columns].copy()


def standardize(selected):
    scaler = StandardScaler()

    x = selected[SELECTED_FEATURES].to_numpy()

    x_scaled = scaler.fit_transform(x)

    standardized = selected[
        [
            "pixel_id",
            "longitude",
            "latitude",
        ]
    ].copy()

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

    return qa


def build_selected_correlations(
    selected,
):
    return selected[SELECTED_FEATURES].corr(method="pearson")


def write_report(
    path,
    run_id,
    git_info,
    input_qa,
    standardization_qa,
    selected_correlations,
):
    lines = [
        "# OE2 - Actividad 2.1b",
        "",
        "# Selección de variables y estandarización de M0",
        "",
        f"Run: `{run_id}`",
        "",
        "## Selección",
        "",
        (
            "La selección se realizó después del diagnóstico "
            "de correlación de Pearson de OE2.1a."
        ),
        "",
        (
            "El umbral |r| >= 0.90 se utilizó como bandera "
            "de revisión y no como regla automática "
            "de eliminación."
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
            "### Variables excluidas del clustering M0 v1",
            "",
        ]
    )

    for feature, reason in EXCLUDED_FEATURES.items():
        lines.append(f"- `{feature}`: {reason}")

    lines.extend(
        [
            "",
            "## Excepciones deliberadas",
            "",
            (
                "`precip_annual_mm` y "
                "`precip_seasonality_cv_pct` se conservan "
                "aunque presentan correlación elevada, porque "
                "representan respectivamente magnitud y "
                "estacionalidad de la precipitación."
            ),
            "",
            (
                "`temp_mean_annual_c` y `vpd_mean_kpa` "
                "también se conservan porque representan "
                "dimensiones físicas distintas, aun cuando "
                "compartan parcialmente el gradiente "
                "climático regional."
            ),
            "",
            (
                "`frost_days_mean_annual` permanece disponible "
                "para caracterización agroclimática posterior, "
                "pero no participa en la distancia del "
                "clustering M0 v1."
            ),
            "",
            "## Estandarización",
            "",
            (
                "Las variables seleccionadas fueron "
                "estandarizadas mediante StandardScaler:"
            ),
            "",
            "`z = (x - media) / desviación estándar`",
            "",
            (
                "El escalador fue ajustado exclusivamente "
                "sobre las 300 celdas del escenario M0 "
                "1991-2020."
            ),
            "",
            "## QA",
            "",
            f"- Celdas entrada: {input_qa['rows']}",
            (f"- Variables seleccionadas: {input_qa['selected_features']}"),
            (f"- Missing estandarizado: {standardization_qa['missing_values']}"),
            (f"- Máximo |media z|: {standardization_qa['max_abs_feature_mean']:.3e}"),
            (
                "- Máxima desviación de sd=1: "
                f"{standardization_qa['max_abs_std_deviation_from_one']:.3e}"
            ),
            "",
            "## Correlaciones retenidas",
            "",
        ]
    )

    for i, feature_a in enumerate(SELECTED_FEATURES):
        for feature_b in SELECTED_FEATURES[i + 1 :]:
            value = float(
                selected_correlations.loc[
                    feature_a,
                    feature_b,
                ]
            )

            if abs(value) >= 0.90:
                lines.append(f"- `{feature_a}` ↔ `{feature_b}`: r = {value:.4f}")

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


def main():
    print()
    print("OE2 - ACTIVIDAD 2.1b")
    print("SELECCIÓN + Z-SCORE M0")
    print("======================")

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"m0_standardized_{short_commit}"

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

    print("Originales: 15")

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

            if abs(value) >= 0.90:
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

    selected_path = data_dir / "m0_selected_raw.parquet"

    standardized_path = data_dir / "m0_standardized.parquet"

    standardized_csv_path = data_dir / "m0_standardized.csv"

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
        "selected_features": (SELECTED_FEATURES),
        "excluded_features": (EXCLUDED_FEATURES),
        "standardization": {
            "method": "StandardScaler",
            "with_mean": (scaler.with_mean),
            "with_std": (scaler.with_std),
        },
        "input_qa": input_qa,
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
        "title": ("M0 feature selection and standardization"),
        "status": "PASS",
        "git_commit": (git_info["commit"]),
        "git_branch": (git_info["branch"]),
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
    print(f"M0 seleccionado: {selected_path}")
    print(f"M0 estandarizado: {standardized_path}")
    print(f"Scaler: {scaler_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
