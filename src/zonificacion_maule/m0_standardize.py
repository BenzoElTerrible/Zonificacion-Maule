import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from zonificacion_maule.era5 import get_git_info


ROOT = Path(__file__).resolve().parents[2]

ACT15_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe1" / "act_1_5"
)

ACT21_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe2" / "act_2_1"
)

OUTPUT_ROOT = (
    ROOT / "data" / "processed" / "m0" / "act_2_1"
)

CLIMATE_DOMAIN_PATH = (
    ROOT / "data" / "processed" / "era5_climate_domain.parquet"
)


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
        "Redundante con temperatura media anual "
        "(r=0.9907) y días de helada (r=-0.9935)."
    ),
    "temp_warmest_month_c": (
        "Redundante con temperatura media anual "
        "(r=0.9840) y relacionado con VPD (r=0.9517)."
    ),
    "temp_seasonality_monthly_sd_c": (
        "Prácticamente equivalente a amplitud térmica anual "
        "(r=0.9976)."
    ),
    "frost_days_mean_annual": (
        "Fuertemente redundante con temperatura media anual "
        "(r=-0.9887) y mes más frío (r=-0.9935). "
        "Se conserva en la matriz original para interpretación."
    ),
    "precip_summer_djf_mm": (
        "Redundante con precipitación anual (r=0.9740) "
        "y mes más seco (r=0.9929)."
    ),
    "precip_winter_jja_mm": (
        "Redundante con precipitación anual (r=0.9964) "
        "y mes más húmedo (r=0.9988)."
    ),
    "precip_wettest_month_mm": (
        "Redundante con precipitación anual (r=0.9960) "
        "y precipitación invernal (r=0.9988)."
    ),
    "precip_driest_month_mm": (
        "Redundante con precipitación estival (r=0.9929) "
        "y relacionado con estacionalidad (r=-0.9453)."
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


def latest_metadata(root, prefix=None):
    candidates = []

    for path in root.glob("*/metadata.json"):
        if prefix is None or path.parent.name.startswith(prefix):
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"No existen runs válidos en {root}"
        )

    return max(
        candidates,
        key=lambda path: path.stat().st_mtime,
    )


def resolve_sources():
    act15_metadata_path = latest_metadata(
        ACT15_RUNS_ROOT,
        "m0_features_",
    )

    redundancy_metadata_path = latest_metadata(
        ACT21_RUNS_ROOT,
        "m0_redundancy_",
    )

    with open(
        act15_metadata_path,
        encoding="utf-8",
    ) as file:
        act15 = json.load(file)

    with open(
        redundancy_metadata_path,
        encoding="utf-8",
    ) as file:
        redundancy = json.load(file)

    source_path = ROOT / act15["features_parquet"]

    if not source_path.exists():
        raise FileNotFoundError(source_path)

    if redundancy["source_run"] != act15["run_id"]:
        raise RuntimeError(
            "El diagnóstico de redundancia no corresponde "
            "al run actual de Actividad 1.5."
        )

    return (
        act15,
        source_path,
        redundancy,
    )


def expected_pixels():
    domain = pd.read_parquet(
        CLIMATE_DOMAIN_PATH,
        columns=[
            "era5_available",
        ],
    )

    return int(
        domain["era5_available"].sum()
    )


def load_data(
    source_path,
    feature_columns,
):
    data = pd.read_parquet(source_path)

    required = {
        "pixel_id",
        "longitude",
        "latitude",
        *feature_columns,
    }

    missing = required - set(data.columns)

    if missing:
        raise RuntimeError(
            f"Faltan columnas: {sorted(missing)}"
        )

    return data


def validate_input(
    data,
    feature_columns,
    expected_n,
):
    values = data[feature_columns]

    qa = {
        "rows": int(len(data)),
        "unique_pixels": int(
            data["pixel_id"].nunique()
        ),
        "feature_count_original": int(
            len(feature_columns)
        ),
        "selected_features": int(
            len(SELECTED_FEATURES)
        ),
        "excluded_features": int(
            len(EXCLUDED_FEATURES)
        ),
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
    }

    if qa["rows"] != expected_n:
        raise RuntimeError(
            f"Se esperaban {expected_n} celdas; "
            f"hay {qa['rows']}"
        )

    if qa["unique_pixels"] != expected_n:
        raise RuntimeError(
            f"Se esperaban {expected_n} pixel_id únicos"
        )

    if qa["feature_count_original"] != 15:
        raise RuntimeError(
            "La matriz de A1.5 no contiene "
            "los 15 descriptores esperados."
        )

    selected_set = set(SELECTED_FEATURES)
    excluded_set = set(EXCLUDED_FEATURES)
    original_set = set(feature_columns)

    if selected_set & excluded_set:
        raise RuntimeError(
            "Una variable aparece simultáneamente "
            "como seleccionada y excluida."
        )

    if selected_set | excluded_set != original_set:
        raise RuntimeError(
            "La selección no cubre exactamente "
            "los 15 descriptores de A1.5."
        )

    if qa["missing_values"]:
        raise RuntimeError(
            "Existen valores faltantes."
        )

    if qa["infinite_values"]:
        raise RuntimeError(
            "Existen valores infinitos."
        )

    if qa["duplicated_pixels"]:
        raise RuntimeError(
            "Existen pixel_id duplicados."
        )

    return qa


def build_selected(data):
    return data[
        [
            "pixel_id",
            "longitude",
            "latitude",
            *SELECTED_FEATURES,
        ]
    ].copy()


def standardize(selected):
    scaler = StandardScaler()

    x = selected[
        SELECTED_FEATURES
    ].to_numpy()

    x_scaled = scaler.fit_transform(x)

    standardized = selected[
        [
            "pixel_id",
            "longitude",
            "latitude",
        ]
    ].copy()

    standardized[
        SELECTED_FEATURES
    ] = x_scaled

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
    expected_n,
):
    values = standardized[
        SELECTED_FEATURES
    ]

    means = values.mean()
    stds = values.std(ddof=0)

    qa = {
        "rows": int(
            len(standardized)
        ),
        "features": int(
            len(SELECTED_FEATURES)
        ),
        "missing_values": int(
            values.isna().sum().sum()
        ),
        "infinite_values": int(
            np.isinf(
                values.to_numpy()
            ).sum()
        ),
        "max_abs_feature_mean": float(
            means.abs().max()
        ),
        "max_abs_std_deviation_from_one": float(
            (stds - 1.0).abs().max()
        ),
    }

    if qa["rows"] != expected_n:
        raise RuntimeError(
            "La matriz estandarizada perdió celdas."
        )

    if qa["missing_values"] != 0:
        raise RuntimeError(
            "Missing después de estandarizar."
        )

    if qa["infinite_values"] != 0:
        raise RuntimeError(
            "Infinitos después de estandarizar."
        )

    if qa["max_abs_feature_mean"] > 1e-10:
        raise RuntimeError(
            "Las medias z no son aproximadamente cero."
        )

    if (
        qa["max_abs_std_deviation_from_one"]
        > 1e-10
    ):
        raise RuntimeError(
            "Las desviaciones estándar z "
            "no son aproximadamente uno."
        )

    return qa


def main():
    print()
    print("OE2 - ACTIVIDAD 2.1")
    print("SELECCIÓN + ESTANDARIZACIÓN")
    print("===========================")

    git_info = get_git_info()

    short_commit = (
        git_info["commit"][:7]
        if git_info["commit"]
        else "unknown"
    )

    run_id = (
        f"m0_standardized_{short_commit}"
    )

    data_dir = (
        OUTPUT_ROOT / run_id
    )

    run_dir = (
        ACT21_RUNS_ROOT / run_id
    )

    data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        act15,
        source_path,
        redundancy,
    ) = resolve_sources()

    expected_n = expected_pixels()

    feature_columns = (
        act15["feature_columns"]
    )

    print()
    print("FUENTES")
    print("=======")
    print(
        f"Act. 1.5: {act15['run_id']}"
    )
    print(
        "Diagnóstico redundancia: "
        f"{redundancy['run_id']}"
    )
    print(
        f"Celdas esperadas: {expected_n}"
    )

    data = load_data(
        source_path,
        feature_columns,
    )

    input_qa = validate_input(
        data,
        feature_columns,
        expected_n,
    )

    print()
    print("QA ENTRADA")
    print("==========")

    for key, value in input_qa.items():
        print(f"{key}: {value}")

    print()
    print("SELECCIÓN")
    print("=========")

    print(
        f"Originales: {len(feature_columns)}"
    )
    print(
        f"Seleccionadas: {len(SELECTED_FEATURES)}"
    )

    for feature in SELECTED_FEATURES:
        print(f"  + {feature}")

    print()
    print(
        f"Excluidas: {len(EXCLUDED_FEATURES)}"
    )

    for feature, reason in EXCLUDED_FEATURES.items():
        print(f"  - {feature}")
        print(f"      {reason}")

    selected = build_selected(data)

    (
        standardized,
        scaler,
        scaler_table,
    ) = standardize(selected)

    standardization_qa = (
        validate_standardized(
            standardized,
            expected_n,
        )
    )

    correlations = selected[
        SELECTED_FEATURES
    ].corr(method="pearson")

    retained_high = []

    for i, feature_a in enumerate(
        SELECTED_FEATURES
    ):
        for feature_b in (
            SELECTED_FEATURES[i + 1:]
        ):
            r = float(
                correlations.loc[
                    feature_a,
                    feature_b,
                ]
            )

            if abs(r) >= 0.90:
                retained_high.append(
                    {
                        "feature_a": feature_a,
                        "feature_b": feature_b,
                        "r": r,
                    }
                )

    print()
    print("QA ESTANDARIZACIÓN")
    print("==================")

    for key, value in (
        standardization_qa.items()
    ):
        print(f"{key}: {value}")

    print()
    print(
        "CORRELACIONES >= 0.90 "
        "ENTRE VARIABLES RETENIDAS"
    )
    print("============================")

    if retained_high:
        for item in retained_high:
            print(
                f"{item['feature_a']} <-> "
                f"{item['feature_b']}: "
                f"{item['r']:.6f}"
            )
    else:
        print("Ninguna.")

    selected_path = (
        data_dir
        / "m0_selected_raw.parquet"
    )

    standardized_path = (
        data_dir
        / "m0_standardized.parquet"
    )

    standardized_csv_path = (
        data_dir
        / "m0_standardized.csv"
    )

    scaler_path = (
        run_dir
        / "scaler_parameters.csv"
    )

    correlations_path = (
        run_dir
        / "selected_correlation_matrix.csv"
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

    correlations.to_csv(
        correlations_path,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.1",
        "stage": (
            "selection_and_standardization"
        ),
        "created_utc": (
            datetime.now(UTC).isoformat()
        ),
        "source_run": (
            act15["run_id"]
        ),
        "source_file": (
            relative_path(source_path)
        ),
        "redundancy_run": (
            redundancy["run_id"]
        ),
        "correlation_threshold": 0.90,
        "selected_features": (
            SELECTED_FEATURES
        ),
        "excluded_features": (
            EXCLUDED_FEATURES
        ),
        "retained_high_correlations": (
            retained_high
        ),
        "input_qa": input_qa,
        "standardization": {
            "method": "StandardScaler",
            "with_mean": bool(
                scaler.with_mean
            ),
            "with_std": bool(
                scaler.with_std
            ),
        },
        "standardization_qa": (
            standardization_qa
        ),
        "status": "PASS",
        "git": git_info,
        "selected_file": (
            relative_path(
                selected_path
            )
        ),
        "standardized_file": (
            relative_path(
                standardized_path
            )
        ),
    }

    write_json(
        metadata_path,
        metadata,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE2",
        "activity": "2.1",
        "title": (
            "Climate feature selection "
            "and standardization"
        ),
        "status": "PASS",
        "git_commit": (
            git_info["commit"]
        ),
        "git_branch": (
            git_info["branch"]
        ),
        "artifacts": {
            "selected_raw": (
                relative_path(
                    selected_path
                )
            ),
            "standardized_parquet": (
                relative_path(
                    standardized_path
                )
            ),
            "standardized_csv": (
                relative_path(
                    standardized_csv_path
                )
            ),
            "scaler_parameters": (
                relative_path(
                    scaler_path
                )
            ),
            "selected_correlations": (
                relative_path(
                    correlations_path
                )
            ),
            "metadata": (
                relative_path(
                    metadata_path
                )
            ),
        },
    }

    write_json(
        manifest_path,
        manifest,
    )

    lines = [
        "# OE2 - Actividad 2.1",
        "",
        "# Selección de variables y estandarización",
        "",
        f"Run: `{run_id}`",
        "",
        "## Dominio",
        "",
        f"- Celdas: {expected_n}",
        (
            f"- Descriptores originales: "
            f"{len(feature_columns)}"
        ),
        (
            f"- Descriptores retenidos: "
            f"{len(SELECTED_FEATURES)}"
        ),
        "",
        "## Variables retenidas",
        "",
    ]

    for feature in SELECTED_FEATURES:
        lines.append(
            f"- `{feature}`"
        )

    lines.extend(
        [
            "",
            "## Variables excluidas",
            "",
        ]
    )

    for feature, reason in (
        EXCLUDED_FEATURES.items()
    ):
        lines.append(
            f"- `{feature}`: {reason}"
        )

    lines.extend(
        [
            "",
            "## Excepción deliberada",
            "",
            (
                "`precip_annual_mm` y "
                "`precip_seasonality_cv_pct` "
                "se conservan pese a su "
                "correlación elevada porque "
                "representan magnitud anual "
                "y distribución estacional, "
                "respectivamente."
            ),
            "",
            "## Estandarización",
            "",
            (
                "Se utilizó StandardScaler: "
                "`z = (x - media) / "
                "desviación estándar`."
            ),
            "",
            (
                f"El escalador fue ajustado "
                f"sobre las {expected_n} "
                "celdas climáticas."
            ),
            "",
            "## QA",
            "",
            (
                f"- Missing: "
                f"{standardization_qa['missing_values']}"
            ),
            (
                f"- Infinitos: "
                f"{standardization_qa['infinite_values']}"
            ),
            (
                "- Máximo |media z|: "
                f"{standardization_qa['max_abs_feature_mean']:.3e}"
            ),
            (
                "- Máxima desviación de sd=1: "
                f"{standardization_qa['max_abs_std_deviation_from_one']:.3e}"
            ),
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

    print()
    print("RESULTADO")
    print("=========")
    print("Estado: PASS")
    print(
        "Matriz para PCA: "
        f"{expected_n} x "
        f"{len(SELECTED_FEATURES)}"
    )

    print()
    print("RUN REGISTRADO")
    print("==============")
    print(f"Run ID: {run_id}")
    print(
        f"Seleccionado: {selected_path}"
    )
    print(
        f"Estandarizado: {standardized_path}"
    )
    print(f"Scaler: {scaler_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
