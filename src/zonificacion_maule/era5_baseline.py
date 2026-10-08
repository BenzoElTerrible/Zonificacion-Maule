from pathlib import Path

import ee
import pandas as pd

from zonificacion_maule.config import (
    ERA5_BANDS,
    ERA5_COLLECTION,
)
from zonificacion_maule.era5 import (
    build_point_collection,
)
from zonificacion_maule.era5_year import (
    build_era5_domain,
    validate_dataset,
)
from zonificacion_maule.grid import (
    get_era5_projection,
    initialize_ee,
)

ROOT = Path(__file__).resolve().parents[2]

REFERENCE_2024_PATH = (
    ROOT / "data" / "raw" / "era5" / "2024" / "era5_2024_2ea6d1b" / "era5_2024.parquet"
)

TEST_YEAR = 2024


def build_year_feature_collection(
    year,
    points,
    projection,
):
    """
    Construye en Earth Engine una FeatureCollection con todas
    las combinaciones día x pixel_id de un año.

    A diferencia del piloto, no realiza un getInfo() por día.
    """

    start = f"{year}-01-01"
    end = f"{year + 1}-01-01"

    images = (
        ee.ImageCollection(ERA5_COLLECTION)
        .filterDate(
            start,
            end,
        )
        .select(ERA5_BANDS)
    )

    def sample_image(image):
        image = ee.Image(image)

        date = image.date().format("YYYY-MM-dd")

        samples = image.reduceRegions(
            collection=points,
            reducer=ee.Reducer.first(),
            crs=projection["crs"],
            crsTransform=projection["transform"],
        )

        def add_date(feature):
            return (
                ee.Feature(feature)
                .set(
                    "date",
                    date,
                )
                .setGeometry(None)
            )

        return samples.map(add_date)

    nested = images.map(sample_image)

    return nested.flatten()


def download_year(
    year,
    points,
    projection,
):
    """
    Descarga un año completo utilizando computeFeatures.

    Earth Engine pagina automáticamente la FeatureCollection
    y devuelve un DataFrame de pandas.
    """

    collection = build_year_feature_collection(
        year=year,
        points=points,
        projection=projection,
    )

    print()
    print("DESCARGA ANUAL SERVER-SIDE")
    print("==========================")

    print(f"Año: {year}")

    data = ee.data.computeFeatures(
        {
            "expression": collection,
            "fileFormat": ("PANDAS_DATAFRAME"),
            "pageSize": 5000,
            "workloadTag": (f"era5_maule_{year}"),
        }
    )

    # Algunas versiones del API pueden devolver una columna
    # asociada a geometría/índice además de las propiedades.
    # Nos quedamos únicamente con el contrato científico.
    required_columns = [
        "date",
        "pixel_id",
        *ERA5_BANDS,
    ]

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise RuntimeError(
            f"Faltan columnas en la descarga anual: {sorted(missing_columns)}"
        )

    data = data[required_columns].copy()

    data["date"] = pd.to_datetime(data["date"])

    data = data.sort_values(
        [
            "date",
            "pixel_id",
        ]
    ).reset_index(drop=True)

    return data


def compare_with_reference(
    candidate,
    reference,
):
    """
    Compara el extractor nuevo con el dataset 2024 ya
    validado durante la Actividad 1.2.
    """

    columns = [
        "date",
        "pixel_id",
        *ERA5_BANDS,
    ]

    reference = reference[columns].copy()

    reference["date"] = pd.to_datetime(reference["date"])

    reference = reference.sort_values(
        [
            "date",
            "pixel_id",
        ]
    ).reset_index(drop=True)

    candidate_keys = candidate[
        [
            "date",
            "pixel_id",
        ]
    ]

    reference_keys = reference[
        [
            "date",
            "pixel_id",
        ]
    ]

    keys_equal = candidate_keys.equals(reference_keys)

    comparisons = []

    for band in ERA5_BANDS:
        left = pd.to_numeric(
            candidate[band],
            errors="coerce",
        )

        right = pd.to_numeric(
            reference[band],
            errors="coerce",
        )

        difference = (left - right).abs()

        comparisons.append(
            {
                "band": band,
                "max_abs_difference": (float(difference.max())),
                "mean_abs_difference": (float(difference.mean())),
                "n_different": int((difference > 1e-10).sum()),
            }
        )

    comparison = pd.DataFrame(comparisons)

    return (
        keys_equal,
        comparison,
    )


def main():
    initialize_ee()

    print()
    print("ACTIVIDAD 1.3")
    print("VALIDACIÓN DEL EXTRACTOR ANUAL SERVER-SIDE")
    print("============================")

    (
        _canonical_grid,
        era5_grid,
        domain_summary,
    ) = build_era5_domain()

    print()
    print("DOMINIO")
    print("=======")

    print(f"Celdas ERA5: {domain_summary['era5_cells']}")

    print(f"Componentes Rook: {domain_summary['rook_components']}")

    print(f"Islas Rook: {domain_summary['rook_islands']}")

    points = build_point_collection(era5_grid)

    projection = get_era5_projection()

    candidate = download_year(
        year=TEST_YEAR,
        points=points,
        projection=projection,
    )

    dates = pd.date_range(
        f"{TEST_YEAR}-01-01",
        f"{TEST_YEAR + 1}-01-01",
        inclusive="left",
    )

    structural = validate_dataset(
        data=candidate,
        grid=era5_grid,
        dates=dates,
    )

    print()
    print("QA ESTRUCTURAL EXTRACTOR NUEVO")
    print("=============================")

    for key, value in structural.items():
        print(f"{key}: {value}")

    if not REFERENCE_2024_PATH.exists():
        raise FileNotFoundError(
            f"No existe el dataset 2024 de referencia: {REFERENCE_2024_PATH}"
        )

    reference = pd.read_parquet(REFERENCE_2024_PATH)

    (
        keys_equal,
        comparison,
    ) = compare_with_reference(
        candidate=candidate,
        reference=reference,
    )

    print()
    print("COMPARACIÓN CONTRA 2024 VALIDADO")
    print("===============================")

    print(f"Mismas date + pixel_id: {keys_equal}")

    print()

    print(comparison.to_string(index=False))

    max_difference = comparison["max_abs_difference"].max()

    if not keys_equal:
        raise RuntimeError(
            "Las claves del extractor nuevo no coinciden con 2024 validado"
        )

    if max_difference > 1e-10:
        raise RuntimeError(
            "Los valores del extractor "
            "nuevo no reproducen "
            "exactamente el dataset "
            "2024 validado"
        )

    print()
    print("RESULTADO")
    print("=========")

    print("PASS - El extractor anual reproduce el dataset 2024 validado.")


if __name__ == "__main__":
    main()
