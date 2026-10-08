import ee
import geopandas as gpd

from zonificacion_maule.grid import (
    get_era5_projection,
    initialize_ee,
)

GRID_PATH = "data/processed/grid_era5.parquet"

PIXEL_IDS = [
    "ERA5_r1252_c1077",
    "ERA5_r1256_c1074",
]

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

    cells = grid[grid["pixel_id"].isin(PIXEL_IDS)].copy()

    projection = get_era5_projection()

    features = []

    for row in cells.itertuples():
        features.append(
            ee.Feature(
                ee.Geometry.Point(
                    [
                        float(row.longitude),
                        float(row.latitude),
                    ]
                ),
                {
                    "pixel_id": row.pixel_id,
                },
            )
        )

    points = ee.FeatureCollection(features)

    print()
    print("DIAGNÓSTICO TEMPORAL DE CELDAS SIN DATO")
    print("=======================================")

    for date in TEST_DATES:
        start = ee.Date(date)
        end = start.advance(1, "day")

        image = ee.Image(
            ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
            .filterDate(start, end)
            .first()
        )

        temperature = image.select("temperature_2m").unmask(-9999)

        result = temperature.reduceRegions(
            collection=points,
            reducer=ee.Reducer.first(),
            crs=projection["crs"],
            crsTransform=projection["transform"],
        ).getInfo()

        print()
        print(date)

        for feature in result["features"]:
            props = feature["properties"]

            print(
                " ",
                props["pixel_id"],
                props.get("first"),
            )


if __name__ == "__main__":
    main()
