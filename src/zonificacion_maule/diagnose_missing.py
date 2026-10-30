import ee
import geopandas as gpd
import pandas as pd

from zonificacion_maule.config import ERA5_BANDS, ERA5_COLLECTION
from zonificacion_maule.grid import get_era5_projection, initialize_ee

GRID_PATH = "data/processed/grid_era5.parquet"
PILOT_PATH = "data/raw/era5/pilot/era5_pilot_2024_01.parquet"

TEST_DATES = [
    "1991-01-15",
    "2000-01-15",
    "2010-01-15",
    "2020-01-15",
    "2024-01-15",
]


def main():
    initialize_ee()

    grid = gpd.read_parquet(GRID_PATH)
    pilot = pd.read_parquet(PILOT_PATH)

    missing_ids = (
        pilot.loc[pilot[ERA5_BANDS].isna().all(axis=1), "pixel_id"]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    cells = grid[grid["pixel_id"].isin(missing_ids)].copy()
    projection = get_era5_projection()

    features = [
        ee.Feature(
            ee.Geometry.Point([float(row.longitude), float(row.latitude)]),
            {"pixel_id": row.pixel_id},
        )
        for row in cells.itertuples()
    ]

    points = ee.FeatureCollection(features)

    print(f"Celdas diagnosticadas: {len(cells)}")
    print()

    for date in TEST_DATES:
        start = ee.Date(date)
        end = start.advance(1, "day")

        image = (
            ee.ImageCollection(ERA5_COLLECTION)
            .filterDate(start, end)
            .first()
        )

        image = ee.Image(image).select("temperature_2m").unmask(-9999)

        result = image.reduceRegions(
            collection=points,
            reducer=ee.Reducer.first(),
            crs=projection["crs"],
            crsTransform=projection["transform"],
        ).getInfo()

        print(date)

        for feature in result["features"]:
            props = feature["properties"]
            value = props.get("first")
            status = "MISSING" if value == -9999 else "OK"
            print(f"  {props['pixel_id']}  {status}")

        print()


if __name__ == "__main__":
    main()
