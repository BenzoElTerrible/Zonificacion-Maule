import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from libpysal.weights import Rook

from zonificacion_maule.config import (
    ERA5_BANDS,
    ERA5_COLLECTION,
    ERA5_UNAVAILABLE_PIXEL_IDS,
    ERA5_VALIDATION_YEAR,
)
from zonificacion_maule.era5 import (
    build_point_collection,
    build_qa_table,
    extract_day,
    get_git_info,
    load_analysis_grid,
)
from zonificacion_maule.grid import (
    get_era5_projection,
    initialize_ee,
)

# ============================================================
# RUTAS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_ROOT = ROOT / "data" / "raw" / "era5"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe1" / "act_1_2"


# ============================================================
# UTILIDADES
# ============================================================


def write_json(path, data):
    """
    Guarda un diccionario como JSON legible.
    """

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
    """
    Devuelve una ruta relativa a la raíz del proyecto.
    """

    return str(path.relative_to(ROOT))


# ============================================================
# DOMINIO CLIMÁTICO
# ============================================================


def build_era5_domain():
    """
    Parte de las 302 celdas espaciales canónicas de la
    Actividad 1.1 y excluye únicamente aquellas que fueron
    diagnosticadas como persistentemente enmascaradas
    en ERA5-Land.

    También comprueba que las celdas restantes continúan
    formando un único componente Rook sin islas.
    """

    canonical_grid = load_analysis_grid()

    excluded = set(ERA5_UNAVAILABLE_PIXEL_IDS)

    canonical_ids = set(canonical_grid["pixel_id"])

    missing_excluded_ids = excluded - canonical_ids

    if missing_excluded_ids:
        raise RuntimeError(
            "Las siguientes celdas configuradas como "
            "no disponibles no existen en la grilla: "
            f"{sorted(missing_excluded_ids)}"
        )

    era5_grid = canonical_grid[~canonical_grid["pixel_id"].isin(excluded)].copy()

    rook = Rook.from_dataframe(
        era5_grid,
        ids="pixel_id",
        use_index=False,
        silence_warnings=True,
    )

    if rook.n_components != 1:
        raise RuntimeError(
            "El dominio climático ERA5-Land no forma un único componente Rook"
        )

    if rook.islands:
        raise RuntimeError(
            f"El dominio climático ERA5-Land presenta islas Rook: {rook.islands}"
        )

    summary = {
        "canonical_cells": len(canonical_grid),
        "excluded_cells": len(excluded),
        "era5_cells": len(era5_grid),
        "excluded_pixel_ids": sorted(excluded),
        "exclusion_reason": (
            "Persistent masked ERA5-Land values detected during Activity 1.2 pilot QA"
        ),
        "rook_components": int(rook.n_components),
        "rook_islands": len(rook.islands),
    }

    return (
        canonical_grid,
        era5_grid,
        summary,
    )


# ============================================================
# FECHAS
# ============================================================


def get_month_dates(
    year,
    month,
):
    """
    Genera todos los días de un mes.
    """

    start = pd.Timestamp(
        year=year,
        month=month,
        day=1,
    )

    if month == 12:
        end = pd.Timestamp(
            year=year + 1,
            month=1,
            day=1,
        )
    else:
        end = pd.Timestamp(
            year=year,
            month=month + 1,
            day=1,
        )

    return pd.date_range(
        start,
        end,
        inclusive="left",
    )


def get_year_dates(year):
    """
    Genera todos los días de un año.
    """

    return pd.date_range(
        f"{year}-01-01",
        f"{year + 1}-01-01",
        inclusive="left",
    )


# ============================================================
# VALIDACIÓN ESTRUCTURAL
# ============================================================


def validate_dataset(
    data,
    grid,
    dates,
):
    """
    Valida que cada combinación date + pixel_id aparezca
    exactamente una vez.
    """

    expected_pixels = len(grid)

    expected_days = len(dates)

    expected_rows = expected_pixels * expected_days

    actual_rows = len(data)

    duplicates = int(
        data.duplicated(
            subset=[
                "date",
                "pixel_id",
            ]
        ).sum()
    )

    unique_dates = int(data["date"].nunique())

    unique_pixels = int(data["pixel_id"].nunique())

    if actual_rows != expected_rows:
        raise RuntimeError(
            "Cantidad incorrecta de filas. "
            f"Esperadas={expected_rows}, "
            f"obtenidas={actual_rows}"
        )

    if duplicates != 0:
        raise RuntimeError(f"Existen {duplicates} duplicados date + pixel_id")

    if unique_dates != expected_days:
        raise RuntimeError(
            "Cantidad incorrecta de fechas. "
            f"Esperadas={expected_days}, "
            f"obtenidas={unique_dates}"
        )

    if unique_pixels != expected_pixels:
        raise RuntimeError(
            "Cantidad incorrecta de pixel_id. "
            f"Esperados={expected_pixels}, "
            f"obtenidos={unique_pixels}"
        )

    # --------------------------------------------------------
    # Cada día debe contener todas las celdas.
    # --------------------------------------------------------

    pixels_per_date = data.groupby("date")["pixel_id"].nunique()

    bad_dates = pixels_per_date[pixels_per_date != expected_pixels]

    if not bad_dates.empty:
        raise RuntimeError("Existen fechas con número incorrecto de celdas")

    # --------------------------------------------------------
    # Cada celda debe aparecer todos los días.
    # --------------------------------------------------------

    dates_per_pixel = data.groupby("pixel_id")["date"].nunique()

    bad_pixels = dates_per_pixel[dates_per_pixel != expected_days]

    if not bad_pixels.empty:
        raise RuntimeError("Existen celdas con número incorrecto de fechas")

    return {
        "expected_rows": int(expected_rows),
        "actual_rows": int(actual_rows),
        "expected_days": int(expected_days),
        "unique_dates": int(unique_dates),
        "expected_pixels": int(expected_pixels),
        "unique_pixels": int(unique_pixels),
        "duplicates": int(duplicates),
    }


# ============================================================
# MISSING VALUES
# ============================================================


def get_missing_summary(
    data,
):
    """
    Resume valores faltantes de las bandas ERA5.
    """

    missing_matrix = data[ERA5_BANDS].isna()

    missing_values = int(missing_matrix.sum().sum())

    missing_rows = int(missing_matrix.any(axis=1).sum())

    return {
        "missing_values_total": (missing_values),
        "rows_with_any_missing": (missing_rows),
    }


def build_missing_by_pixel(
    data,
):
    """
    Genera una tabla con faltantes por pixel_id.
    Sólo devuelve celdas que presentan al menos un NA.
    """

    records = []

    for pixel_id, group in data.groupby("pixel_id"):
        missing = group[ERA5_BANDS].isna()

        missing_rows = int(missing.any(axis=1).sum())

        missing_values = int(missing.sum().sum())

        if missing_values == 0:
            continue

        record = {
            "pixel_id": pixel_id,
            "rows_with_any_missing": (missing_rows),
            "missing_values_total": (missing_values),
        }

        for band in ERA5_BANDS:
            record[f"missing_{band}"] = int(missing[band].sum())

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# EXTRACCIÓN MENSUAL
# ============================================================


def extract_month(
    year,
    month,
    grid,
    points,
    projection,
    raw_run_dir,
    run_dir,
    run_id,
    git_info,
):
    """
    Extrae un mes completo.

    Cada mes se guarda inmediatamente para que una interrupción
    posterior no obligue a repetir los meses ya completados.
    """

    dates = get_month_dates(
        year,
        month,
    )

    month_id = f"{year}-{month:02d}"

    raw_path = raw_run_dir / f"era5_{year}_{month:02d}.parquet"

    month_run_dir = run_dir / "months" / month_id

    month_run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(f"MES {month_id}")
    print("=" * (len(month_id) + 4))

    # --------------------------------------------------------
    # Permitir reanudar una ejecución interrumpida.
    # --------------------------------------------------------

    if raw_path.exists():
        print("Archivo mensual ya existe.")
        print("Reutilizando:")
        print(raw_path)

        data = pd.read_parquet(raw_path)

        data["date"] = pd.to_datetime(data["date"])

    else:
        all_rows = []

        print(f"Días: {len(dates)}")

        print(f"Filas esperadas: {len(grid) * len(dates)}")

        print()

        for i, date in enumerate(
            dates,
            start=1,
        ):
            date_text = date.strftime("%Y-%m-%d")

            print(f"[{month_id} {i:02d}/{len(dates)}] {date_text}")

            rows = extract_day(
                date=date,
                points=points,
                projection=projection,
                expected_cells=len(grid),
            )

            all_rows.extend(rows)

        data = pd.DataFrame(all_rows)

        data["date"] = pd.to_datetime(data["date"])

        raw_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        data.to_parquet(
            raw_path,
            index=False,
        )

    # --------------------------------------------------------
    # QA mensual
    # --------------------------------------------------------

    validation = validate_dataset(
        data=data,
        grid=grid,
        dates=dates,
    )

    qa = build_qa_table(data)

    missing_summary = get_missing_summary(data)

    status = (
        "PASS" if (missing_summary["missing_values_total"] == 0) else "REVIEW_REQUIRED"
    )

    qa_path = month_run_dir / "qa.csv"

    qa.to_csv(
        qa_path,
        index=False,
    )

    month_metadata = {
        "run_id": run_id,
        "activity": "1.2",
        "scope": "monthly",
        "year": int(year),
        "month": int(month),
        "period": (month_id),
        "collection": (ERA5_COLLECTION),
        "status": (status),
        "validation": (validation),
        "missing": (missing_summary),
        "data_file": (relative_path(raw_path)),
        "qa_file": (relative_path(qa_path)),
        "git": (git_info),
    }

    write_json(
        month_run_dir / "metadata.json",
        month_metadata,
    )

    print()
    print("QA mensual:")

    print(f"  filas: {validation['actual_rows']}")

    print(f"  duplicados: {validation['duplicates']}")

    print(f"  valores faltantes: {missing_summary['missing_values_total']}")

    print(f"  estado: {status}")

    summary = {
        "month": month_id,
        "days": len(dates),
        "rows": len(data),
        "missing_values": int(missing_summary["missing_values_total"]),
        "missing_rows": int(missing_summary["rows_with_any_missing"]),
        "status": status,
    }

    return (
        data,
        summary,
        raw_path,
    )


# ============================================================
# REPORTE MARKDOWN
# ============================================================


def write_report(
    path,
    run_id,
    git_info,
    domain_summary,
    annual_validation,
    annual_missing,
    monthly_summaries,
    annual_status,
):
    """
    Escribe una bitácora humana del año completo.
    """

    lines = [
        "# Actividad 1.2 - Validación anual ERA5-Land",
        "",
        f"Run: `{run_id}`",
        "",
        "## Código",
        "",
        f"- Branch: `{git_info['branch']}`",
        f"- Commit: `{git_info['commit']}`",
        "",
        "## Dominio espacial",
        "",
        (f"- Celdas canónicas SUBDERE: {domain_summary['canonical_cells']}"),
        (f"- Celdas sin ERA5-Land: {domain_summary['excluded_cells']}"),
        (f"- Celdas climáticas ERA5-Land: {domain_summary['era5_cells']}"),
        (f"- Componentes Rook: {domain_summary['rook_components']}"),
        (f"- Islas Rook: {domain_summary['rook_islands']}"),
        "",
        "### Celdas excluidas",
        "",
    ]

    for pixel_id in domain_summary["excluded_pixel_ids"]:
        lines.append(f"- `{pixel_id}`")

    lines.extend(
        [
            "",
            (
                "Motivo: valores ERA5-Land persistentemente "
                "enmascarados detectados durante el piloto."
            ),
            "",
            "## Resultado anual",
            "",
            (f"- Año: {ERA5_VALIDATION_YEAR}"),
            (f"- Días: {annual_validation['unique_dates']}"),
            (f"- Filas esperadas: {annual_validation['expected_rows']}"),
            (f"- Filas obtenidas: {annual_validation['actual_rows']}"),
            (f"- Duplicados: {annual_validation['duplicates']}"),
            (f"- Valores faltantes: {annual_missing['missing_values_total']}"),
            (f"- Filas con algún faltante: {annual_missing['rows_with_any_missing']}"),
            (f"- Estado: **{annual_status}**"),
            "",
            "## QA mensual",
            "",
            "| Mes | Días | Filas | Missing values | Missing rows | Estado |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )

    for item in monthly_summaries:
        lines.append(
            "| "
            f"{item['month']} | "
            f"{item['days']} | "
            f"{item['rows']} | "
            f"{item['missing_values']} | "
            f"{item['missing_rows']} | "
            f"{item['status']} |"
        )

    lines.extend(
        [
            "",
            "## Nota metodológica",
            "",
            (
                "Esta ejecución corresponde a una validación "
                "anual previa a la extracción climatológica "
                "1991-2020."
            ),
            "",
            (
                "La variable `potential_evaporation_sum` "
                "continúa bajo revisión respecto de su "
                "interpretación física y convención de signo; "
                "su extracción no implica todavía su inclusión "
                "como descriptor climático definitivo."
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
    """
    Validación anual ERA5-Land para 2024.
    """

    initialize_ee()

    print()
    print("ACTIVIDAD 1.2")
    print("VALIDACIÓN ANUAL ERA5-LAND")
    print("===========================")

    # --------------------------------------------------------
    # Información Git
    # --------------------------------------------------------

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"era5_{ERA5_VALIDATION_YEAR}_{short_commit}"

    print()
    print(f"Run ID: {run_id}")

    print(f"Commit: {git_info['commit']}")

    print(f"Branch: {git_info['branch']}")

    # --------------------------------------------------------
    # Directorios del run
    # --------------------------------------------------------

    raw_run_dir = RAW_ROOT / str(ERA5_VALIDATION_YEAR) / run_id

    run_dir = RUNS_ROOT / run_id

    raw_run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Dominio ERA5-Land
    # --------------------------------------------------------

    (
        canonical_grid,
        era5_grid,
        domain_summary,
    ) = build_era5_domain()

    print()
    print("DOMINIO CLIMÁTICO")
    print("=================")

    print(f"Celdas canónicas: {len(canonical_grid)}")

    print(f"Celdas excluidas: {domain_summary['excluded_cells']}")

    print(f"Celdas ERA5 válidas: {len(era5_grid)}")

    print(f"Componentes Rook: {domain_summary['rook_components']}")

    print(f"Islas Rook: {domain_summary['rook_islands']}")

    # --------------------------------------------------------
    # Proyección y puntos
    # --------------------------------------------------------

    projection = get_era5_projection()

    points = build_point_collection(era5_grid)

    # --------------------------------------------------------
    # Extraer los 12 meses
    # --------------------------------------------------------

    monthly_data = []
    monthly_summaries = []
    monthly_files = []

    for month in range(
        1,
        13,
    ):
        (
            data,
            summary,
            raw_path,
        ) = extract_month(
            year=ERA5_VALIDATION_YEAR,
            month=month,
            grid=era5_grid,
            points=points,
            projection=projection,
            raw_run_dir=raw_run_dir,
            run_dir=run_dir,
            run_id=run_id,
            git_info=git_info,
        )

        monthly_data.append(data)

        monthly_summaries.append(summary)

        monthly_files.append(raw_path)

    # ========================================================
    # UNIR AÑO COMPLETO
    # ========================================================

    print()
    print("CONSOLIDANDO AÑO COMPLETO")
    print("=========================")

    annual_data = pd.concat(
        monthly_data,
        ignore_index=True,
    )

    annual_data = annual_data.sort_values(
        [
            "date",
            "pixel_id",
        ]
    ).reset_index(drop=True)

    year_dates = get_year_dates(ERA5_VALIDATION_YEAR)

    annual_validation = validate_dataset(
        data=annual_data,
        grid=era5_grid,
        dates=year_dates,
    )

    annual_missing = get_missing_summary(annual_data)

    annual_qa = build_qa_table(annual_data)

    missing_by_pixel = build_missing_by_pixel(annual_data)

    annual_status = (
        "PASS" if (annual_missing["missing_values_total"] == 0) else "REVIEW_REQUIRED"
    )

    # ========================================================
    # GUARDAR AÑO
    # ========================================================

    annual_data_path = raw_run_dir / f"era5_{ERA5_VALIDATION_YEAR}.parquet"

    annual_qa_path = run_dir / "annual_qa.csv"

    missing_path = run_dir / "missing_by_pixel.csv"

    metadata_path = run_dir / "metadata.json"

    manifest_path = run_dir / "manifest.json"

    report_path = run_dir / "report.md"

    annual_data.to_parquet(
        annual_data_path,
        index=False,
    )

    annual_qa.to_csv(
        annual_qa_path,
        index=False,
    )

    missing_by_pixel.to_csv(
        missing_path,
        index=False,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE1",
        "activity": "1.2",
        "experiment": ("ERA5-Land annual validation"),
        "run_utc": (datetime.now(UTC).isoformat()),
        "year": int(ERA5_VALIDATION_YEAR),
        "collection": (ERA5_COLLECTION),
        "domain": (domain_summary),
        "validation": (annual_validation),
        "missing": (annual_missing),
        "status": (annual_status),
        "git": (git_info),
        "monthly_files": [relative_path(path) for path in monthly_files],
        "annual_data_file": (relative_path(annual_data_path)),
    }

    write_json(
        metadata_path,
        metadata,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE1",
        "activity": "1.2",
        "title": (f"ERA5-Land validation {ERA5_VALIDATION_YEAR}"),
        "status": (annual_status),
        "git_commit": (git_info["commit"]),
        "git_branch": (git_info["branch"]),
        "artifacts": {
            "annual_data": (relative_path(annual_data_path)),
            "annual_qa": (relative_path(annual_qa_path)),
            "missing_by_pixel": (relative_path(missing_path)),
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
        domain_summary=domain_summary,
        annual_validation=annual_validation,
        annual_missing=annual_missing,
        monthly_summaries=monthly_summaries,
        annual_status=annual_status,
    )

    # ========================================================
    # RESULTADO
    # ========================================================

    print()
    print("QA ANUAL")
    print("========")

    print(f"Días: {annual_validation['unique_dates']}")

    print(f"Celdas: {annual_validation['unique_pixels']}")

    print(f"Filas esperadas: {annual_validation['expected_rows']}")

    print(f"Filas obtenidas: {annual_validation['actual_rows']}")

    print(f"Duplicados: {annual_validation['duplicates']}")

    print(f"Valores faltantes: {annual_missing['missing_values_total']}")

    print(f"Filas con faltantes: {annual_missing['rows_with_any_missing']}")

    print(f"Estado: {annual_status}")

    print()
    print("QA POR BANDA")
    print("============")

    print(annual_qa.to_string(index=False))

    if not missing_by_pixel.empty:
        print()
        print("CELDAS CON FALTANTES")
        print("====================")

        print(missing_by_pixel.to_string(index=False))

    print()
    print("RUN REGISTRADO")
    print("==============")

    print(f"Run ID: {run_id}")

    print(f"Datos: {annual_data_path}")

    print(f"QA: {annual_qa_path}")

    print(f"Metadata: {metadata_path}")

    print(f"Manifest: {manifest_path}")

    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
