import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from zonificacion_maule.config import (
    ERA5_BASELINE_END_YEAR,
    ERA5_BASELINE_START_YEAR,
    ERA5_COLLECTION,
)
from zonificacion_maule.era5 import (
    build_point_collection,
    build_qa_table,
    get_git_info,
)
from zonificacion_maule.era5_baseline import download_year
from zonificacion_maule.era5_domain import build_climate_domain
from zonificacion_maule.era5_year import (
    get_missing_summary,
    get_year_dates,
    validate_dataset,
)
from zonificacion_maule.grid import (
    get_era5_projection,
    initialize_ee,
)

ROOT = Path(__file__).resolve().parents[2]

RAW_ROOT = ROOT / "data" / "raw" / "era5" / "1991-2020"

RUNS_ROOT = ROOT / "outputs" / "runs" / "oe1" / "act_1_3"

MAX_DOWNLOAD_ATTEMPTS = 3
RETRY_SECONDS = 60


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


def download_with_retry(
    year,
    points,
    projection,
):
    """
    Descarga un año y reintenta automáticamente ante un fallo
    transitorio de Earth Engine o de la conexión.
    """

    for attempt in range(
        1,
        MAX_DOWNLOAD_ATTEMPTS + 1,
    ):
        try:
            print()
            print(f"Intento {attempt}/{MAX_DOWNLOAD_ATTEMPTS}")

            return download_year(
                year=year,
                points=points,
                projection=projection,
            )

        except Exception as exc:
            print()
            print(f"ERROR durante {year}: {type(exc).__name__}: {exc}")

            if attempt == MAX_DOWNLOAD_ATTEMPTS:
                raise

            print(f"Reintentando en {RETRY_SECONDS} segundos...")

            time.sleep(RETRY_SECONDS)

    raise RuntimeError(f"No fue posible descargar {year}")


def process_year(
    year,
    era5_grid,
    points,
    projection,
    raw_run_dir,
    run_dir,
    run_id,
    git_info,
):
    """
    Descarga, valida y almacena un año.

    Si el Parquet anual ya existe para este mismo run,
    se reutiliza y se vuelve a validar.
    """

    year_text = str(year)

    raw_path = raw_run_dir / "years" / f"era5_{year}.parquet"

    year_run_dir = run_dir / "years" / year_text

    year_run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 60)
    print(f"AÑO {year}")
    print("=" * 60)

    if raw_path.exists():
        print("Parquet existente detectado.")
        print("Reutilizando:")
        print(raw_path)

        data = pd.read_parquet(raw_path)

        data["date"] = pd.to_datetime(data["date"])

        source = "reused"

    else:
        data = download_with_retry(
            year=year,
            points=points,
            projection=projection,
        )

        raw_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        data.to_parquet(
            raw_path,
            index=False,
        )

        source = "downloaded"

        print()
        print("Parquet guardado:")
        print(raw_path)

    dates = get_year_dates(year)

    validation = validate_dataset(
        data=data,
        grid=era5_grid,
        dates=dates,
    )

    missing = get_missing_summary(data)

    qa = build_qa_table(data)

    status = "PASS" if (missing["missing_values_total"] == 0) else "REVIEW_REQUIRED"

    qa_path = year_run_dir / "qa.csv"

    metadata_path = year_run_dir / "metadata.json"

    qa.to_csv(
        qa_path,
        index=False,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE1",
        "activity": "1.3",
        "scope": "year",
        "year": int(year),
        "collection": ERA5_COLLECTION,
        "source": source,
        "status": status,
        "validation": validation,
        "missing": missing,
        "data_file": relative_path(raw_path),
        "qa_file": relative_path(qa_path),
        "git": git_info,
    }

    write_json(
        metadata_path,
        metadata,
    )

    print()
    print("QA DEL AÑO")
    print("===========")

    print(f"Días: {validation['unique_dates']}")

    print(f"Celdas: {validation['unique_pixels']}")

    print(f"Filas: {validation['actual_rows']}")

    print(f"Duplicados: {validation['duplicates']}")

    print(f"Valores faltantes: {missing['missing_values_total']}")

    print(f"Estado: {status}")

    if status != "PASS":
        raise RuntimeError(
            f"El año {year} requiere revisión. "
            "La extracción se detiene antes "
            "de continuar."
        )

    summary = {
        "year": int(year),
        "days": int(validation["unique_dates"]),
        "pixels": int(validation["unique_pixels"]),
        "rows": int(validation["actual_rows"]),
        "missing_values": int(missing["missing_values_total"]),
        "duplicates": int(validation["duplicates"]),
        "source": source,
        "status": status,
        "data_file": relative_path(raw_path),
    }

    return (
        summary,
        raw_path,
    )


def write_report(
    path,
    run_id,
    git_info,
    domain_summary,
    yearly_summary,
    baseline_validation,
    baseline_missing,
    status,
):
    lines = [
        "# OE1 - Actividad 1.3",
        "",
        "# Extracción ERA5-Land 1991-2020",
        "",
        f"Run: `{run_id}`",
        "",
        "## Código",
        "",
        f"- Branch: `{git_info['branch']}`",
        f"- Commit: `{git_info['commit']}`",
        "",
        "## Periodo",
        "",
        (f"- Inicio: {ERA5_BASELINE_START_YEAR}"),
        (f"- Fin: {ERA5_BASELINE_END_YEAR}"),
        "",
        "## Dominio",
        "",
        (f"- Celdas canónicas: {domain_summary['canonical_cells']}"),
        (
            "- Celdas excluidas por "
            "disponibilidad ERA5-Land: "
            f"{domain_summary['excluded_cells']}"
        ),
        (f"- Celdas climáticas: {domain_summary['era5_cells']}"),
        (f"- Componentes Rook: {domain_summary['rook_components']}"),
        (f"- Islas Rook: {domain_summary['rook_islands']}"),
        "",
        "## Resultado completo",
        "",
        (f"- Fechas: {baseline_validation['unique_dates']}"),
        (f"- Celdas: {baseline_validation['unique_pixels']}"),
        (f"- Filas: {baseline_validation['actual_rows']}"),
        (f"- Duplicados: {baseline_validation['duplicates']}"),
        (f"- Valores faltantes: {baseline_missing['missing_values_total']}"),
        (f"- Estado: **{status}**"),
        "",
        "## Resultado por año",
        "",
        ("| Año | Días | Filas | Missing | Duplicados | Origen | Estado |"),
        ("|---:|---:|---:|---:|---:|---|---|"),
    ]

    for item in yearly_summary:
        lines.append(
            "| "
            f"{item['year']} | "
            f"{item['days']} | "
            f"{item['rows']} | "
            f"{item['missing_values']} | "
            f"{item['duplicates']} | "
            f"{item['source']} | "
            f"{item['status']} |"
        )

    lines.extend(
        [
            "",
            "## Estrategia",
            "",
            (
                "Cada año fue descargado, "
                "validado y almacenado "
                "independientemente antes "
                "de avanzar al año siguiente."
            ),
            "",
            (
                "La ejecución es reanudable: "
                "los Parquet anuales existentes "
                "para este mismo run son "
                "reutilizados y nuevamente "
                "validados."
            ),
            "",
            (
                "El mecanismo anual utilizado "
                "fue previamente validado "
                "contra el dataset completo "
                "de 2024 obtenido durante "
                "la Actividad 1.2."
            ),
            "",
        ]
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():
    initialize_ee()

    git_info = get_git_info()

    commit = git_info["commit"] or "unknown"

    short_commit = commit[:7]

    run_id = f"era5_{ERA5_BASELINE_START_YEAR}_{ERA5_BASELINE_END_YEAR}_{short_commit}"

    raw_run_dir = RAW_ROOT / run_id

    run_dir = RUNS_ROOT / run_id

    raw_run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("OE1 - ACTIVIDAD 1.3")
    print("EXTRACCIÓN ERA5-LAND 1991-2020")
    print("======================")

    print()
    print(f"Run ID: {run_id}")
    print(f"Commit: {git_info['commit']}")
    print(f"Branch: {git_info['branch']}")

    (
        _canonical_grid,
        era5_grid,
        domain_summary,
    ) = build_climate_domain()

    print()
    print("DOMINIO CLIMÁTICO")
    print("=================")

    print(f"Celdas ERA5: {domain_summary['era5_cells']}")

    print(f"Componentes Rook: {domain_summary['rook_components']}")

    print(f"Islas Rook: {domain_summary['rook_islands']}")

    points = build_point_collection(era5_grid)

    projection = get_era5_projection()

    yearly_summary = []
    year_files = []

    for year in range(
        ERA5_BASELINE_START_YEAR,
        ERA5_BASELINE_END_YEAR + 1,
    ):
        (
            summary,
            raw_path,
        ) = process_year(
            year=year,
            era5_grid=era5_grid,
            points=points,
            projection=projection,
            raw_run_dir=raw_run_dir,
            run_dir=run_dir,
            run_id=run_id,
            git_info=git_info,
        )

        yearly_summary.append(summary)

        year_files.append(raw_path)

    print()
    print("=" * 60)
    print("CONSOLIDANDO 1991-2020")
    print("=" * 60)

    baseline = pd.concat(
        [pd.read_parquet(path) for path in year_files],
        ignore_index=True,
    )

    baseline["date"] = pd.to_datetime(baseline["date"])

    baseline = baseline.sort_values(
        [
            "date",
            "pixel_id",
        ]
    ).reset_index(drop=True)

    baseline_dates = pd.date_range(
        (f"{ERA5_BASELINE_START_YEAR}-01-01"),
        (f"{ERA5_BASELINE_END_YEAR + 1}-01-01"),
        inclusive="left",
    )

    baseline_validation = validate_dataset(
        data=baseline,
        grid=era5_grid,
        dates=baseline_dates,
    )

    baseline_missing = get_missing_summary(baseline)

    baseline_qa = build_qa_table(baseline)

    status = (
        "PASS" if (baseline_missing["missing_values_total"] == 0) else "REVIEW_REQUIRED"
    )

    baseline_path = raw_run_dir / (
        f"era5_{ERA5_BASELINE_START_YEAR}_{ERA5_BASELINE_END_YEAR}.parquet"
    )

    qa_path = run_dir / "baseline_qa.csv"

    years_path = run_dir / "yearly_summary.csv"

    metadata_path = run_dir / "metadata.json"

    manifest_path = run_dir / "manifest.json"

    report_path = run_dir / "report.md"

    baseline.to_parquet(
        baseline_path,
        index=False,
    )

    baseline_qa.to_csv(
        qa_path,
        index=False,
    )

    pd.DataFrame(yearly_summary).to_csv(
        years_path,
        index=False,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE1",
        "activity": "1.3",
        "experiment": ("ERA5-Land baseline extraction"),
        "created_utc": (datetime.now(UTC).isoformat()),
        "start_year": (ERA5_BASELINE_START_YEAR),
        "end_year": (ERA5_BASELINE_END_YEAR),
        "collection": (ERA5_COLLECTION),
        "domain": (domain_summary),
        "validation": (baseline_validation),
        "missing": (baseline_missing),
        "status": status,
        "git": git_info,
        "annual_files": [relative_path(path) for path in year_files],
        "baseline_file": (relative_path(baseline_path)),
    }

    write_json(
        metadata_path,
        metadata,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE1",
        "activity": "1.3",
        "title": ("ERA5-Land 1991-2020"),
        "status": status,
        "git_commit": (git_info["commit"]),
        "git_branch": (git_info["branch"]),
        "artifacts": {
            "baseline_data": (relative_path(baseline_path)),
            "baseline_qa": (relative_path(qa_path)),
            "yearly_summary": (relative_path(years_path)),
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
        yearly_summary=yearly_summary,
        baseline_validation=baseline_validation,
        baseline_missing=baseline_missing,
        status=status,
    )

    print()
    print("QA BASELINE 1991-2020")
    print("=====================")

    print(f"Fechas: {baseline_validation['unique_dates']}")

    print(f"Celdas: {baseline_validation['unique_pixels']}")

    print(f"Filas esperadas: {baseline_validation['expected_rows']}")

    print(f"Filas obtenidas: {baseline_validation['actual_rows']}")

    print(f"Duplicados: {baseline_validation['duplicates']}")

    print(f"Valores faltantes: {baseline_missing['missing_values_total']}")

    print(f"Estado: {status}")

    print()
    print("RUN REGISTRADO")
    print("==============")

    print(f"Run ID: {run_id}")

    print(f"Datos: {baseline_path}")

    print(f"QA: {qa_path}")

    print(f"Resumen anual: {years_path}")

    print(f"Metadata: {metadata_path}")

    print(f"Manifest: {manifest_path}")

    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
