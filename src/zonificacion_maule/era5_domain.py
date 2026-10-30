from pathlib import Path

import geopandas as gpd
import pandas as pd
from libpysal.weights import Rook

ROOT = Path(__file__).resolve().parents[2]

GRID_PATH = ROOT / "data" / "processed" / "grid_era5.parquet"
ACT12_RUNS = ROOT / "outputs" / "runs" / "oe1" / "act_1_2"
OUTPUT_PATH = ROOT / "data" / "processed" / "era5_climate_domain.parquet"


def find_latest_act12_run():
    candidates = [
        p.parent
        for p in ACT12_RUNS.glob("*/missing_by_pixel.csv")
    ]

    if not candidates:
        raise FileNotFoundError(
            "No existe missing_by_pixel.csv de la Actividad 1.2"
        )

    return max(
        candidates,
        key=lambda p: (p / "missing_by_pixel.csv").stat().st_mtime,
    )


def build_climate_domain():
    grid = gpd.read_parquet(GRID_PATH)

    run_dir = find_latest_act12_run()
    missing = pd.read_csv(run_dir / "missing_by_pixel.csv")

    excluded_ids = sorted(
        set(missing["pixel_id"].astype(str))
    )

    unknown = set(excluded_ids) - set(grid["pixel_id"].astype(str))
    if unknown:
        raise RuntimeError(
            f"Pixel ID del QA no encontrados en grilla: {sorted(unknown)}"
        )

    full_grid = grid.copy()

    full_grid["era5_available"] = ~full_grid["pixel_id"].isin(
        excluded_ids
    )

    full_grid["era5_status"] = full_grid["era5_available"].map(
        {
            True: "available",
            False: "persistent_missing_act_1_2",
        }
    )

    full_grid.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    climate_grid = full_grid[
        full_grid["era5_available"]
    ].copy()

    rook = Rook.from_dataframe(
        climate_grid,
        ids="pixel_id",
        use_index=False,
        silence_warnings=True,
    )

    summary = {
        "canonical_cells": int(len(full_grid)),
        "excluded_cells": int(len(excluded_ids)),
        "era5_cells": int(len(climate_grid)),
        "excluded_pixel_ids": excluded_ids,
        "exclusion_reason": (
            "Persistent ERA5-Land missing data detected by Activity 1.2 QA"
        ),
        "qa_source_run": run_dir.name,
        "rook_components": int(rook.n_components),
        "rook_islands": int(len(rook.islands)),
    }

    return full_grid, climate_grid, summary


def main():
    _, climate_grid, summary = build_climate_domain()

    print("DOMINIO CLIMÁTICO ERA5-LAND")
    print("==========================")
    print(f"Dominio espacial:   {summary['canonical_cells']}")
    print(f"Excluidas por QA:   {summary['excluded_cells']}")
    print(f"Dominio climático:  {summary['era5_cells']}")
    print(f"Componentes Rook:   {summary['rook_components']}")
    print(f"Islas Rook:         {summary['rook_islands']}")
    print(f"QA origen:          {summary['qa_source_run']}")
    print(f"Archivo:            {OUTPUT_PATH}")

    if len(climate_grid) == 0:
        raise RuntimeError("El dominio climático quedó vacío")


if __name__ == "__main__":
    main()
