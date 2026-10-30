import json
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from zonificacion_maule.era5 import get_git_info


ROOT = Path(__file__).resolve().parents[2]

ACT15_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe1" / "act_1_5"
)

ACT33_RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe3" / "act_3_3"
)

PROCESSED_ROOT = (
    ROOT / "data" / "processed" / "m0" / "act_3_4"
)

RUNS_ROOT = (
    ROOT / "outputs" / "runs" / "oe3" / "act_3_4"
)

GRID_PATH = (
    ROOT / "data" / "processed" / "grid_era5.gpkg"
)

CLIMATE_DOMAIN_PATH = (
    ROOT
    / "data"
    / "processed"
    / "era5_climate_domain.parquet"
)


# ============================================================
# UTILIDADES
# ============================================================

def read_json(path):
    with open(
        path,
        encoding="utf-8",
    ) as file:
        return json.load(file)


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
    return str(
        path.relative_to(ROOT)
    )


def latest_pass(
    root,
    prefix,
    activity,
):
    candidates = []

    for path in root.glob(
        f"{prefix}*/metadata.json"
    ):
        metadata = read_json(path)

        if metadata.get("status") != "PASS":
            continue

        if metadata.get("activity") != activity:
            continue

        candidates.append(
            (
                path.stat().st_mtime,
                path,
                metadata,
            )
        )

    if not candidates:
        raise FileNotFoundError(
            f"No existe run PASS de {activity}"
        )

    return max(
        candidates,
        key=lambda item: item[0],
    )


# ============================================================
# TRAZABILIDAD
# ============================================================

def resolve_source():
    (
        _mtime,
        metadata33_path,
        act33,
    ) = latest_pass(
        ACT33_RUNS_ROOT,
        "m0_zone_profiles_",
        "3.3",
    )

    selected_labels_path = (
        ROOT
        / act33[
            "selected_labels"
        ]
    )

    profiles_path = (
        ROOT
        / act33[
            "profiles_file"
        ]
    )

    profile_z_path = (
        ROOT
        / act33[
            "profile_zscores_file"
        ]
    )

    feature_run = (
        act33[
            "source_runs"
        ][
            "act_1_5"
        ]
    )

    feature_metadata_path = (
        ACT15_RUNS_ROOT
        / feature_run
        / "metadata.json"
    )

    if not feature_metadata_path.exists():
        raise FileNotFoundError(
            feature_metadata_path
        )

    feature_metadata = read_json(
        feature_metadata_path
    )

    features_path = (
        ROOT
        / feature_metadata[
            "features_parquet"
        ]
    )

    for path in [
        selected_labels_path,
        profiles_path,
        profile_z_path,
        features_path,
        GRID_PATH,
        CLIMATE_DOMAIN_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    return {
        "act33": act33,
        "act33_run": (
            act33["run_id"]
        ),
        "selected_method": (
            act33[
                "selected_method"
            ]
        ),
        "selected_k": int(
            act33[
                "selected_k"
            ]
        ),
        "expected_rows": int(
            act33[
                "expected_rows"
            ]
        ),
        "feature_columns": list(
            act33[
                "feature_columns"
            ]
        ),
        "feature_run": feature_run,
        "selected_labels_path": (
            selected_labels_path
        ),
        "profiles_path": (
            profiles_path
        ),
        "profile_z_path": (
            profile_z_path
        ),
        "features_path": (
            features_path
        ),
        "source_runs": (
            act33[
                "source_runs"
            ]
        ),
    }


# ============================================================
# CARGAR PRODUCTOS BASE
# ============================================================

def load_grid():
    grid = gpd.read_file(
        GRID_PATH
    )

    if "pixel_id" not in grid.columns:
        raise RuntimeError(
            "La grilla no contiene pixel_id."
        )

    grid["pixel_id"] = (
        grid["pixel_id"].astype(str)
    )

    if grid["pixel_id"].duplicated().any():
        raise RuntimeError(
            "La grilla contiene pixel_id duplicados."
        )

    if (
        ~grid.geometry.is_valid
    ).any():
        raise RuntimeError(
            "La grilla contiene geometrías inválidas."
        )

    return grid


def load_climate_domain():
    domain = pd.read_parquet(
        CLIMATE_DOMAIN_PATH
    )

    if "pixel_id" not in domain.columns:
        raise RuntimeError(
            "El dominio climático no contiene pixel_id."
        )

    if "era5_available" not in domain.columns:
        raise RuntimeError(
            "El dominio climático no declara era5_available."
        )

    domain["pixel_id"] = (
        domain["pixel_id"].astype(str)
    )

    if domain["pixel_id"].duplicated().any():
        raise RuntimeError(
            "Dominio climático con pixel_id duplicados."
        )

    keep = [
        "pixel_id",
        "era5_available",
    ]

    if (
        "era5_status"
        in domain.columns
    ):
        keep.append(
            "era5_status"
        )

    domain = domain[
        keep
    ].copy()

    if (
        "era5_status"
        not in domain.columns
    ):
        domain[
            "era5_status"
        ] = np.where(
            domain[
                "era5_available"
            ],
            "available",
            "persistent_no_data",
        )

    return domain


def load_labels(source):
    labels = pd.read_parquet(
        source[
            "selected_labels_path"
        ]
    )

    required = {
        "pixel_id",
        "zone_id",
        "selected_method",
    }

    missing = (
        required
        - set(labels.columns)
    )

    if missing:
        raise RuntimeError(
            "Faltan columnas en labels finales: "
            f"{sorted(missing)}"
        )

    labels["pixel_id"] = (
        labels["pixel_id"].astype(str)
    )

    if labels["pixel_id"].duplicated().any():
        raise RuntimeError(
            "Labels finales duplicados."
        )

    if len(labels) != source[
        "expected_rows"
    ]:
        raise RuntimeError(
            "Los labels finales no conservan "
            "el dominio analítico."
        )

    methods = set(
        labels[
            "selected_method"
        ].dropna().astype(str)
    )

    if methods != {
        source[
            "selected_method"
        ]
    }:
        raise RuntimeError(
            "Los labels finales no corresponden "
            "al método seleccionado en 3.3."
        )

    if (
        labels["zone_id"].nunique()
        != source["selected_k"]
    ):
        raise RuntimeError(
            "Los labels no contienen K* zonas."
        )

    return labels


def load_features(source):
    features = pd.read_parquet(
        source[
            "features_path"
        ]
    )

    features["pixel_id"] = (
        features[
            "pixel_id"
        ].astype(str)
    )

    required = {
        "pixel_id",
        *source[
            "feature_columns"
        ],
    }

    missing = (
        required
        - set(features.columns)
    )

    if missing:
        raise RuntimeError(
            "Faltan descriptores de Act. 1.5: "
            f"{sorted(missing)}"
        )

    if features["pixel_id"].duplicated().any():
        raise RuntimeError(
            "Features con pixel_id duplicados."
        )

    return features[
        [
            "pixel_id",
            *source[
                "feature_columns"
            ],
        ]
    ].copy()


# ============================================================
# CONSTRUIR PRODUCTOS
# ============================================================

def build_products(
    source,
    grid,
    domain,
    labels,
    features,
):
    if (
        set(grid["pixel_id"])
        != set(domain["pixel_id"])
    ):
        raise RuntimeError(
            "Grilla y dominio climático no "
            "representan las mismas celdas espaciales."
        )

    full = grid.merge(
        domain,
        on="pixel_id",
        how="left",
        validate="one_to_one",
    )

    if (
        full["era5_available"]
        .isna()
        .any()
    ):
        raise RuntimeError(
            "Hay celdas sin estado ERA5."
        )

    full = full.merge(
        labels[
            [
                "pixel_id",
                "zone_id",
                "selected_method",
            ]
        ],
        on="pixel_id",
        how="left",
        validate="one_to_one",
    )

    full[
        "analysis_included"
    ] = (
        full[
            "zone_id"
        ].notna()
    )

    full[
        "zoning_status"
    ] = np.where(
        full[
            "analysis_included"
        ],
        "zoned",
        "excluded_no_era5",
    )

    full["zone_id"] = (
        full["zone_id"]
        .astype("Int64")
    )

    full[
        "zone_label"
    ] = np.where(
        full[
            "analysis_included"
        ],
        "Zona "
        + full[
            "zone_id"
        ].astype(
            "string"
        ),
        "Sin zonificación ERA5",
    )

    official_rows = int(
        len(full)
    )

    climate_rows = int(
        full[
            "era5_available"
        ].sum()
    )

    zoned_rows = int(
        full[
            "analysis_included"
        ].sum()
    )

    excluded_rows = int(
        official_rows
        - zoned_rows
    )

    if (
        climate_rows
        != source[
            "expected_rows"
        ]
    ):
        raise RuntimeError(
            "El número de celdas ERA5 disponibles "
            "no coincide con el dominio analítico."
        )

    if (
        zoned_rows
        != source[
            "expected_rows"
        ]
    ):
        raise RuntimeError(
            "No todas las celdas climáticas "
            "recibieron zonificación."
        )

    bad_available = full[
        (
            full[
                "era5_available"
            ]
        )
        & (
            ~full[
                "analysis_included"
            ]
        )
    ]

    if not bad_available.empty:
        raise RuntimeError(
            "Existen celdas ERA5 disponibles "
            "sin zona final."
        )

    bad_unavailable = full[
        (
            ~full[
                "era5_available"
            ]
        )
        & (
            full[
                "analysis_included"
            ]
        )
    ]

    if not bad_unavailable.empty:
        raise RuntimeError(
            "Una celda no disponible fue "
            "incluida en la zonificación."
        )

    analysis = full[
        full[
            "analysis_included"
        ]
    ].copy()

    analysis = analysis.merge(
        features,
        on="pixel_id",
        how="left",
        validate="one_to_one",
    )

    if analysis[
        source[
            "feature_columns"
        ]
    ].isna().any().any():
        raise RuntimeError(
            "Producto analítico con "
            "descriptores faltantes."
        )

    counts = {
        "official_spatial_cells": (
            official_rows
        ),
        "climate_available_cells": (
            climate_rows
        ),
        "zoned_cells": (
            zoned_rows
        ),
        "excluded_no_era5_cells": (
            excluded_rows
        ),
    }

    return (
        analysis,
        full,
        counts,
    )


# ============================================================
# PERFILES Y RESUMEN DE ZONAS
# ============================================================

def build_zone_outputs(
    source,
    labels,
):
    profiles = pd.read_csv(
        source[
            "profiles_path"
        ]
    )

    profile_z = pd.read_csv(
        source[
            "profile_z_path"
        ]
    )

    method = (
        source[
            "selected_method"
        ]
    )

    profiles = profiles[
        profiles[
            "method"
        ]
        == method
    ].copy()

    profile_z = profile_z[
        profile_z[
            "method"
        ]
        == method
    ].copy()

    if (
        profiles[
            "zone"
        ].nunique()
        != source[
            "selected_k"
        ]
    ):
        raise RuntimeError(
            "Los perfiles no contienen K* zonas."
        )

    zone_counts = (
        labels[
            "zone_id"
        ]
        .value_counts()
        .sort_index()
        .rename_axis(
            "zone_id"
        )
        .reset_index(
            name="n_cells"
        )
    )

    signature_records = []

    for zone in sorted(
        profile_z[
            "zone"
        ].unique()
    ):
        zone_data = (
            profile_z[
                profile_z[
                    "zone"
                ]
                == zone
            ]
        )

        highest = (
            zone_data
            .sort_values(
                "mean_z",
                ascending=False,
            )
            .iloc[0]
        )

        lowest = (
            zone_data
            .sort_values(
                "mean_z",
                ascending=True,
            )
            .iloc[0]
        )

        signature_records.append(
            {
                "zone_id": int(
                    zone
                ),
                "strongest_above_feature": (
                    highest[
                        "feature"
                    ]
                ),
                "strongest_above_z": float(
                    highest[
                        "mean_z"
                    ]
                ),
                "strongest_below_feature": (
                    lowest[
                        "feature"
                    ]
                ),
                "strongest_below_z": float(
                    lowest[
                        "mean_z"
                    ]
                ),
            }
        )

    signatures = pd.DataFrame(
        signature_records
    )

    summary = zone_counts.merge(
        signatures,
        on="zone_id",
        how="left",
        validate="one_to_one",
    )

    summary[
        "zone_label"
    ] = (
        "Zona "
        + summary[
            "zone_id"
        ].astype(str)
    )

    summary[
        "selected_method"
    ] = method

    return (
        profiles,
        profile_z,
        summary,
    )


# ============================================================
# FIGURA FINAL
# ============================================================

def save_final_map(
    full,
    source,
    counts,
    output_path,
):
    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    unavailable = full[
        ~full[
            "analysis_included"
        ]
    ]

    zoned = full[
        full[
            "analysis_included"
        ]
    ].copy()

    if not unavailable.empty:
        unavailable.plot(
            ax=ax,
            color="lightgray",
            edgecolor="black",
            linewidth=0.25,
            label="Sin ERA5",
        )

    zoned[
        "zone_id_plot"
    ] = (
        zoned[
            "zone_id"
        ].astype(int)
    )

    zoned.plot(
        column="zone_id_plot",
        categorical=True,
        legend=True,
        cmap="tab10",
        edgecolor="black",
        linewidth=0.25,
        ax=ax,
    )

    ax.set_title(
        "Zonificación climática final del Maule\n"
        f"{source['selected_method']} · "
        f"K={source['selected_k']} · "
        f"{counts['zoned_cells']} celdas zonificadas"
    )

    ax.set_axis_off()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=260,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# REPORTE
# ============================================================

def write_report(
    path,
    run_id,
    source,
    counts,
    zone_summary,
):
    lines = [
        "# OE3 - Actividad 3.4",
        "",
        "# Producto final reproducible",
        "",
        f"Run: `{run_id}`",
        "",
        "## Decisión final",
        "",
        (
            f"- Método: "
            f"**{source['selected_method']}**"
        ),
        (
            f"- Número de zonas: "
            f"**{source['selected_k']}**"
        ),
        "",
        "## Dominio",
        "",
        (
            "- Celdas del dominio espacial oficial: "
            f"{counts['official_spatial_cells']}"
        ),
        (
            "- Celdas con disponibilidad climática: "
            f"{counts['climate_available_cells']}"
        ),
        (
            "- Celdas zonificadas: "
            f"{counts['zoned_cells']}"
        ),
        (
            "- Celdas conservadas espacialmente "
            "pero sin zonificación climática: "
            f"{counts['excluded_no_era5_cells']}"
        ),
        "",
        (
            "El producto territorial conserva "
            "todas las celdas del dominio espacial. "
            "Las celdas sin disponibilidad ERA5-Land "
            "se mantienen explícitamente como no "
            "zonificadas y no se imputan."
        ),
        "",
        "## Trazabilidad",
        "",
        (
            f"- Actividad 3.3: "
            f"`{source['act33_run']}`"
        ),
        (
            f"- Matriz climática de perfiles: "
            f"`{source['feature_run']}`"
        ),
        "",
        "## Zonas",
        "",
        (
            "| Zona | Celdas | Mayor desviación positiva | "
            "z | Mayor desviación negativa | z |"
        ),
        "|---:|---:|---|---:|---|---:|",
    ]

    for row in zone_summary.itertuples(
        index=False
    ):
        lines.append(
            f"| {row.zone_id} "
            f"| {row.n_cells} "
            f"| `{row.strongest_above_feature}` "
            f"| {row.strongest_above_z:.2f} "
            f"| `{row.strongest_below_feature}` "
            f"| {row.strongest_below_z:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Productos",
            "",
            (
                "Se generan dos versiones complementarias: "
                "una matriz analítica limitada al dominio "
                "climático zonificado y un producto espacial "
                "completo que conserva el dominio oficial."
            ),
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
    print("OE3 - ACTIVIDAD 3.4")
    print("PRODUCTO FINAL REPRODUCIBLE")
    print("===========================")

    git_info = get_git_info()

    short_commit = (
        git_info["commit"][:7]
        if git_info["commit"]
        else "unknown"
    )

    run_id = (
        f"final_product_{short_commit}"
    )

    data_dir = (
        PROCESSED_ROOT
        / run_id
    )

    run_dir = (
        RUNS_ROOT
        / run_id
    )

    figures_dir = (
        run_dir
        / "figures"
    )

    data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    source = resolve_source()

    print()
    print("DECISIÓN DE 3.3")
    print("===============")
    print(
        f"Método: "
        f"{source['selected_method']}"
    )
    print(
        f"K*: "
        f"{source['selected_k']}"
    )
    print(
        f"Dominio analítico esperado: "
        f"{source['expected_rows']}"
    )

    grid = load_grid()
    domain = load_climate_domain()
    labels = load_labels(source)
    features = load_features(source)

    (
        analysis,
        full,
        counts,
    ) = build_products(
        source,
        grid,
        domain,
        labels,
        features,
    )

    (
        selected_profiles,
        selected_profile_z,
        zone_summary,
    ) = build_zone_outputs(
        source,
        labels,
    )

    print()
    print("DOMINIO FINAL")
    print("=============")

    for key, value in counts.items():
        print(
            f"{key}: {value}"
        )

    print()
    print("RESUMEN DE ZONAS")
    print("================")

    print(
        zone_summary.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Archivos
    # --------------------------------------------------------

    analysis_parquet = (
        data_dir
        / "final_zonation_analysis.parquet"
    )

    analysis_csv = (
        data_dir
        / "final_zonation_analysis.csv"
    )

    analysis_gpkg = (
        data_dir
        / "final_zonation_analysis.gpkg"
    )

    full_parquet = (
        data_dir
        / "final_zonation_full_domain.parquet"
    )

    full_csv = (
        data_dir
        / "final_zonation_full_domain.csv"
    )

    full_gpkg = (
        data_dir
        / "final_zonation_full_domain.gpkg"
    )

    profiles_path = (
        run_dir
        / "final_zone_profiles.csv"
    )

    profile_z_path = (
        run_dir
        / "final_zone_profile_zscores.csv"
    )

    zone_summary_path = (
        run_dir
        / "final_zone_summary.csv"
    )

    map_path = (
        figures_dir
        / "final_zonation.png"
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

    # --------------------------------------------------------
    # Producto analítico
    # --------------------------------------------------------

    analysis.to_parquet(
        analysis_parquet,
        index=False,
    )

    analysis.drop(
        columns="geometry"
    ).to_csv(
        analysis_csv,
        index=False,
    )

    if analysis_gpkg.exists():
        analysis_gpkg.unlink()

    analysis.to_file(
        analysis_gpkg,
        driver="GPKG",
    )

    # --------------------------------------------------------
    # Producto espacial completo
    # --------------------------------------------------------

    full.to_parquet(
        full_parquet,
        index=False,
    )

    full.drop(
        columns="geometry"
    ).to_csv(
        full_csv,
        index=False,
    )

    if full_gpkg.exists():
        full_gpkg.unlink()

    full.to_file(
        full_gpkg,
        driver="GPKG",
    )

    selected_profiles.to_csv(
        profiles_path,
        index=False,
    )

    selected_profile_z.to_csv(
        profile_z_path,
        index=False,
    )

    zone_summary.to_csv(
        zone_summary_path,
        index=False,
    )

    save_final_map(
        full,
        source,
        counts,
        map_path,
    )

    metadata = {
        "run_id": run_id,
        "objective": "OE3",
        "activity": "3.4",
        "created_utc": (
            datetime.now(UTC).isoformat()
        ),
        "selected_method": (
            source[
                "selected_method"
            ]
        ),
        "selected_k": (
            source[
                "selected_k"
            ]
        ),
        "domain": counts,
        "feature_columns": (
            source[
                "feature_columns"
            ]
        ),
        "source_runs": {
            **source[
                "source_runs"
            ],
            "act_3_3": (
                source[
                    "act33_run"
                ]
            ),
        },
        "policy": {
            "preserve_full_spatial_domain": True,
            "interpolate_missing_era5": False,
            "unavailable_cells_are_zoned": False,
        },
        "status": "PASS",
        "git": git_info,
        "artifacts": {
            "analysis_parquet": (
                relative_path(
                    analysis_parquet
                )
            ),
            "analysis_csv": (
                relative_path(
                    analysis_csv
                )
            ),
            "analysis_gpkg": (
                relative_path(
                    analysis_gpkg
                )
            ),
            "full_domain_parquet": (
                relative_path(
                    full_parquet
                )
            ),
            "full_domain_csv": (
                relative_path(
                    full_csv
                )
            ),
            "full_domain_gpkg": (
                relative_path(
                    full_gpkg
                )
            ),
            "zone_profiles": (
                relative_path(
                    profiles_path
                )
            ),
            "zone_profile_zscores": (
                relative_path(
                    profile_z_path
                )
            ),
            "zone_summary": (
                relative_path(
                    zone_summary_path
                )
            ),
            "final_map": (
                relative_path(
                    map_path
                )
            ),
            "report": (
                relative_path(
                    report_path
                )
            ),
        },
    }

    write_json(
        metadata_path,
        metadata,
    )

    manifest = {
        "run_id": run_id,
        "objective": "OE3",
        "activity": "3.4",
        "title": (
            "Producto final de "
            "zonificación climática del Maule"
        ),
        "status": "PASS",
        "git_commit": (
            git_info["commit"]
        ),
        "git_branch": (
            git_info["branch"]
        ),
        "selected_method": (
            source[
                "selected_method"
            ]
        ),
        "selected_k": (
            source[
                "selected_k"
            ]
        ),
        "domain": counts,
        "artifacts": (
            metadata[
                "artifacts"
            ]
        ),
    }

    write_json(
        manifest_path,
        manifest,
    )

    write_report(
        report_path,
        run_id,
        source,
        counts,
        zone_summary,
    )

    print()
    print("RESULTADO")
    print("=========")
    print("Estado: PASS")
    print(
        f"Método final: "
        f"{source['selected_method']}"
    )
    print(
        f"K*: "
        f"{source['selected_k']}"
    )

    print()
    print("PRODUCTO ANALÍTICO")
    print("==================")
    print(
        f"Celdas: {len(analysis)}"
    )
    print(
        f"Parquet: {analysis_parquet}"
    )
    print(
        f"GeoPackage: {analysis_gpkg}"
    )

    print()
    print("PRODUCTO ESPACIAL COMPLETO")
    print("=========================")
    print(
        f"Celdas: {len(full)}"
    )
    print(
        "Sin zonificación climática: "
        f"{counts['excluded_no_era5_cells']}"
    )
    print(
        f"Parquet: {full_parquet}"
    )
    print(
        f"GeoPackage: {full_gpkg}"
    )

    print()
    print("RUN REGISTRADO")
    print("==============")
    print(f"Run ID: {run_id}")
    print(
        f"Resumen zonas: "
        f"{zone_summary_path}"
    )
    print(
        f"Mapa final: {map_path}"
    )
    print(
        f"Metadata: {metadata_path}"
    )
    print(
        f"Reporte: {report_path}"
    )


if __name__ == "__main__":
    main()
