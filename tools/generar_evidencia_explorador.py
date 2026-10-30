from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]

OUTPUTS = ROOT / "outputs"

EXPLORER_DIR = (
    OUTPUTS
    / "explorer"
)

ASSETS_DIR = (
    EXPLORER_DIR
    / "evidence_assets"
)

EVIDENCE_PATH = (
    EXPLORER_DIR
    / "evidencia.html"
)

INDEX_PATH = (
    EXPLORER_DIR
    / "index.html"
)


# ============================================================
# UTILIDADES
# ============================================================


def read_json(path: Path) -> dict:
    with open(
        path,
        encoding="utf-8",
    ) as file:
        return json.load(file)


def relative_to_root(
    path: Path,
) -> str:
    try:
        return path.relative_to(
            ROOT
        ).as_posix()
    except ValueError:
        return str(path)


def output_url(
    path: Path,
) -> str | None:
    """
    evidencia.html vive en outputs/explorer/.

    Los archivos bajo outputs se pueden enlazar mediante ../.
    Los archivos bajo data se muestran como ruta, pero no
    como href porque el servidor HTTP está sirviendo outputs/.
    """

    try:
        rel = path.relative_to(
            OUTPUTS
        )

        return (
            "../"
            + rel.as_posix()
        )

    except ValueError:
        return None


def latest_metadata(
    root: Path,
    prefix: str | None = None,
) -> tuple[Path, dict]:
    if not root.exists():
        raise FileNotFoundError(
            root
        )

    candidates = []

    pattern = (
        f"{prefix}*/metadata.json"
        if prefix
        else "*/metadata.json"
    )

    for metadata_path in (
        root.glob(pattern)
    ):
        try:
            metadata = read_json(
                metadata_path
            )
        except (
            json.JSONDecodeError,
            OSError,
        ):
            continue

        if (
            metadata.get(
                "status"
            )
            != "PASS"
        ):
            continue

        candidates.append(
            (
                metadata_path.stat().st_mtime,
                metadata_path,
                metadata,
            )
        )

    if not candidates:
        raise FileNotFoundError(
            "No encontré metadata PASS en "
            f"{root}"
        )

    (
        _mtime,
        metadata_path,
        metadata,
    ) = max(
        candidates,
        key=lambda item: item[0],
    )

    return (
        metadata_path,
        metadata,
    )


def safe_latest_metadata(
    root: Path,
    prefix: str | None = None,
):
    try:
        return latest_metadata(
            root,
            prefix,
        )
    except FileNotFoundError:
        return (
            None,
            None,
        )


def first_existing(
    paths,
) -> Path | None:
    for path in paths:
        if (
            path is not None
            and path.exists()
        ):
            return path

    return None


def first_parquet(
    directory: Path,
) -> Path | None:
    if not directory.exists():
        return None

    files = sorted(
        directory.glob(
            "*.parquet"
        )
    )

    if files:
        return files[0]

    files = sorted(
        directory.rglob(
            "*.parquet"
        )
    )

    return (
        files[0]
        if files
        else None
    )


def dataset_info(
    path: Path,
) -> dict:
    suffix = (
        path.suffix.lower()
    )

    if suffix == ".parquet":
        parquet = pq.ParquetFile(
            path
        )

        rows = int(
            parquet.metadata.num_rows
        )

        columns = list(
            parquet.schema.names
        )

        batch = next(
            parquet.iter_batches(
                batch_size=8,
            )
        )

        preview = (
            batch.to_pandas()
            .head(8)
        )

        return {
            "rows": rows,
            "columns": columns,
            "preview": preview,
            "format": "Parquet",
        }

    if suffix == ".csv":
        preview = pd.read_csv(
            path,
            nrows=8,
        )

        return {
            "rows": None,
            "columns": list(
                preview.columns
            ),
            "preview": preview,
            "format": "CSV",
        }

    raise ValueError(
        f"Formato no soportado: {path}"
    )


def format_scalar(value):
    if pd.isna(value):
        return ""

    if isinstance(
        value,
        (float, np.floating),
    ):
        value = float(value)

        if (
            value != 0
            and (
                abs(value) >= 100000
                or abs(value) < 0.001
            )
        ):
            return (
                f"{value:.4e}"
            )

        return (
            f"{value:.4f}"
        )

    return str(value)


def preview_html(
    path: Path | None,
    title: str,
    description: str = "",
) -> str:
    if (
        path is None
        or not path.exists()
    ):
        return f"""
        <section class="subsection">
            <h4>{html.escape(title)}</h4>
            <div class="warning">
                Archivo no encontrado para esta vista.
            </div>
        </section>
        """

    info = dataset_info(
        path
    )

    preview = (
        info["preview"]
        .copy()
    )

    for column in preview.columns:
        preview[column] = (
            preview[column]
            .map(
                format_scalar
            )
        )

    table_html = (
        preview.to_html(
            index=False,
            border=0,
            classes="data-table",
            escape=True,
        )
    )

    row_text = (
        f"{info['rows']:,}"
        if info["rows"]
        is not None
        else "—"
    )

    column_count = len(
        info["columns"]
    )

    column_names = (
        ", ".join(
            info["columns"]
        )
    )

    return f"""
    <section class="subsection">
        <h4>{html.escape(title)}</h4>

        <p>{html.escape(description)}</p>

        <div class="artifact-box">
            <div>
                <strong>Archivo</strong>
                <code>{html.escape(path.name)}</code>
            </div>

            <div>
                <strong>Ruta</strong>
                <code>{html.escape(relative_to_root(path))}</code>
            </div>

            <div>
                <strong>Formato</strong>
                {html.escape(info["format"])}
            </div>

            <div>
                <strong>Filas</strong>
                {row_text}
            </div>

            <div>
                <strong>Columnas</strong>
                {column_count}
            </div>
        </div>

        <details>
            <summary>
                Ver nombres de columnas
            </summary>

            <pre>{html.escape(column_names)}</pre>
        </details>

        <h5>Primeras filas reales</h5>

        <div class="table-scroll">
            {table_html}
        </div>
    </section>
    """


def artifact_html(
    title: str,
    path: Path | None,
    description: str = "",
) -> str:
    if (
        path is None
        or not path.exists()
    ):
        return f"""
        <div class="artifact-card missing">
            <strong>{html.escape(title)}</strong>
            <span>No encontrado</span>
        </div>
        """

    url = output_url(
        path
    )

    if url:
        filename = (
            f'<a href="{html.escape(url)}" '
            f'target="_blank">'
            f'{html.escape(path.name)}</a>'
        )
    else:
        filename = (
            f"<code>"
            f"{html.escape(path.name)}"
            f"</code>"
        )

    return f"""
    <div class="artifact-card">
        <strong>{html.escape(title)}</strong>

        <div>
            {filename}
        </div>

        <code>
            {html.escape(relative_to_root(path))}
        </code>

        {
            f'<small>{html.escape(description)}</small>'
            if description
            else ''
        }
    </div>
    """


def image_html(
    title: str,
    path: Path | None,
    description: str = "",
) -> str:
    if (
        path is None
        or not path.exists()
    ):
        return f"""
        <figure class="figure-card missing">
            <figcaption>
                {html.escape(title)}:
                archivo no encontrado.
            </figcaption>
        </figure>
        """

    url = output_url(
        path
    )

    if url is None:
        return ""

    return f"""
    <figure class="figure-card">
        <a
            href="{html.escape(url)}"
            target="_blank"
        >
            <img
                src="{html.escape(url)}"
                loading="lazy"
                alt="{html.escape(title)}"
            >
        </a>

        <figcaption>
            <strong>
                {html.escape(title)}
            </strong>

            {
                f'<br>{html.escape(description)}'
                if description
                else ''
            }

            <br>

            <code>
                {html.escape(relative_to_root(path))}
            </code>
        </figcaption>
    </figure>
    """


def generate_corr_heatmap(
    csv_path: Path,
    output_path: Path,
    title: str,
):
    matrix = pd.read_csv(
        csv_path,
        index_col=0,
    )

    values = matrix.to_numpy(
        dtype=float
    )

    n = len(
        matrix.columns
    )

    figure_size = max(
        8,
        n * 0.65,
    )

    fig, ax = plt.subplots(
        figsize=(
            figure_size,
            figure_size,
        )
    )

    image = ax.imshow(
        values,
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
    )

    ax.set_xticks(
        range(n)
    )

    ax.set_yticks(
        range(n)
    )

    ax.set_xticklabels(
        matrix.columns,
        rotation=70,
        ha="right",
        fontsize=8,
    )

    ax.set_yticklabels(
        matrix.index,
        fontsize=8,
    )

    for i in range(n):
        for j in range(n):
            value = values[
                i,
                j,
            ]

            if (
                i == j
                or abs(value) >= 0.90
            ):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                )

    ax.set_title(
        title
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlación de Pearson",
        fraction=0.046,
        pad=0.04,
    )

    fig.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# ============================================================
# RESOLVER RUNS ACTUALES
# ============================================================


def resolve():
    runs = {}

    # -------------------------
    # OE1
    # -------------------------

    _, runs["act12"] = (
        safe_latest_metadata(
            OUTPUTS
            / "runs"
            / "oe1"
            / "act_1_2"
        )
    )

    _, runs["act13"] = (
        safe_latest_metadata(
            OUTPUTS
            / "runs"
            / "oe1"
            / "act_1_3"
        )
    )

    _, runs["act14"] = (
        safe_latest_metadata(
            OUTPUTS
            / "runs"
            / "oe1"
            / "act_1_4"
        )
    )

    _, runs["act15"] = (
        safe_latest_metadata(
            OUTPUTS
            / "runs"
            / "oe1"
            / "act_1_5"
        )
    )

    # -------------------------
    # OE2
    # -------------------------

    redundancy_meta_path, redundancy = (
        latest_metadata(
            OUTPUTS
            / "runs"
            / "oe2"
            / "act_2_1",
            "m0_redundancy_",
        )
    )

    standardized_meta_path, standardized = (
        latest_metadata(
            OUTPUTS
            / "runs"
            / "oe2"
            / "act_2_1",
            "m0_standardized_",
        )
    )

    _, pca = (
        latest_metadata(
            OUTPUTS
            / "runs"
            / "oe2"
            / "act_2_2",
            "m0_pca_",
        )
    )

    _, k_selection = (
        latest_metadata(
            OUTPUTS
            / "runs"
            / "oe2"
            / "act_2_5",
            "m0_k_selection_",
        )
    )

    hac_run = (
        k_selection[
            "source_runs"
        ][
            "hac"
        ]
    )

    skater_run = (
        k_selection[
            "source_runs"
        ][
            "skater"
        ]
    )

    hac_dir = (
        OUTPUTS
        / "runs"
        / "oe2"
        / "act_2_3"
        / hac_run
    )

    skater_dir = (
        OUTPUTS
        / "runs"
        / "oe2"
        / "act_2_4"
        / skater_run
    )

    hac = read_json(
        hac_dir
        / "metadata.json"
    )

    skater = read_json(
        skater_dir
        / "metadata.json"
    )

    runs.update(
        {
            "redundancy": redundancy,
            "redundancy_meta_path": redundancy_meta_path,
            "standardized": standardized,
            "standardized_meta_path": standardized_meta_path,
            "pca": pca,
            "k_selection": k_selection,
            "hac": hac,
            "skater": skater,
            "hac_dir": hac_dir,
            "skater_dir": skater_dir,
        }
    )

    # -------------------------
    # OE3 / final
    # -------------------------

    _, final_product = (
        latest_metadata(
            OUTPUTS
            / "runs"
            / "oe3"
            / "act_3_4",
            "final_product_",
        )
    )

    runs[
        "final_product"
    ] = final_product

    return runs


# ============================================================
# DATASETS
# ============================================================


def resolve_datasets(
    runs,
):
    result = {}

    # --------------------------------------------------------
    # Act. 1.3 baseline
    # --------------------------------------------------------

    act13 = runs.get(
        "act13"
    )

    baseline_run = (
        act13.get(
            "run_id"
        )
        if act13
        else None
    )

    if baseline_run:
        result["baseline"] = (
            first_parquet(
                ROOT
                / "data"
                / "raw"
                / "era5"
                / "1991-2020"
                / baseline_run
            )
        )
    else:
        candidates = sorted(
            (
                ROOT
                / "data"
                / "raw"
                / "era5"
                / "1991-2020"
            ).glob(
                "era5_1991_2020_*/*.parquet"
            ),
            key=lambda p:
                p.stat().st_mtime,
        )

        result["baseline"] = (
            candidates[-1]
            if candidates
            else None
        )

    # --------------------------------------------------------
    # Act. 1.4 processed
    # --------------------------------------------------------

    act14 = runs.get(
        "act14"
    )

    transform_run = (
        act14.get(
            "run_id"
        )
        if act14
        else None
    )

    if transform_run:
        result["processed"] = (
            first_parquet(
                ROOT
                / "data"
                / "processed"
                / "era5"
                / "act_1_4"
                / transform_run
            )
        )
    else:
        candidates = sorted(
            (
                ROOT
                / "data"
                / "processed"
                / "era5"
                / "act_1_4"
            ).glob(
                "era5_transform_*/*.parquet"
            ),
            key=lambda p:
                p.stat().st_mtime,
        )

        result["processed"] = (
            candidates[-1]
            if candidates
            else None
        )

    # --------------------------------------------------------
    # Act. 1.5 features
    # --------------------------------------------------------

    feature_run = (
        runs[
            "standardized"
        ][
            "source_run"
        ]
    )

    result["features"] = (
        ROOT
        / "data"
        / "processed"
        / "era5"
        / "act_1_5"
        / feature_run
        / "m0_features_1991_2020.parquet"
    )

    # --------------------------------------------------------
    # Act. 2.1
    # --------------------------------------------------------

    standardized_run = (
        runs[
            "standardized"
        ][
            "run_id"
        ]
    )

    standardized_dir = (
        ROOT
        / "data"
        / "processed"
        / "m0"
        / "act_2_1"
        / standardized_run
    )

    result["selected_raw"] = (
        standardized_dir
        / "m0_selected_raw.parquet"
    )

    result["standardized"] = (
        standardized_dir
        / "m0_standardized.parquet"
    )

    result["standardized_csv"] = (
        standardized_dir
        / "m0_standardized.csv"
    )

    # --------------------------------------------------------
    # Act. 2.2
    # --------------------------------------------------------

    pca_run = (
        runs[
            "pca"
        ][
            "run_id"
        ]
    )

    pca_dir = (
        ROOT
        / "data"
        / "processed"
        / "m0"
        / "act_2_2"
        / pca_run
    )

    result["pca"] = (
        first_existing(
            [
                pca_dir
                / "m0_pca_scores.parquet",

                pca_dir
                / "m0_pca_scores_selected.parquet",
            ]
        )
    )

    # --------------------------------------------------------
    # Act. 3.4
    # --------------------------------------------------------

    final = runs[
        "final_product"
    ]

    result["final_analysis"] = (
        ROOT
        / final[
            "artifacts"
        ][
            "analysis_parquet"
        ]
    )

    result["final_full"] = (
        ROOT
        / final[
            "artifacts"
        ][
            "full_domain_parquet"
        ]
    )

    return result


# ============================================================
# OE1 / DATASET HTML
# ============================================================


def build_dataset_section(
    runs,
    datasets,
):
    act12_artifacts = ""

    act12 = runs.get(
        "act12"
    )

    if act12:
        act12_run = (
            act12.get(
                "run_id"
            )
        )

        if act12_run:
            act12_dir = (
                OUTPUTS
                / "runs"
                / "oe1"
                / "act_1_2"
                / act12_run
            )

            for path in sorted(
                act12_dir.rglob(
                    "*.csv"
                )
            ):
                act12_artifacts += (
                    artifact_html(
                        path.name,
                        path,
                        "Archivo QA de disponibilidad.",
                    )
                )

    return f"""
    <section id="datasets">
        <h2>
            1. Datasets intermedios
        </h2>

        <div class="intro">
            Esta sección muestra el contenido real de los archivos
            utilizados por el pipeline. Las tablas son solamente una
            vista previa de las primeras filas; no son datos simulados.
        </div>

        <h3>
            Actividad 1.2 — QA de disponibilidad ERA5-Land
        </h3>

        <div class="artifact-grid">
            {act12_artifacts}
        </div>

        {
            preview_html(
                datasets["baseline"],
                "Actividad 1.3 — Línea base ERA5-Land 1991–2020",
                (
                    "Dataset diario consolidado después de definir "
                    "el dominio climático disponible."
                ),
            )
        }

        {
            preview_html(
                datasets["processed"],
                "Actividad 1.4 — Dataset físicamente transformado",
                (
                    "Ejemplo del dataset posterior a conversiones "
                    "de unidades y derivación de variables físicas."
                ),
            )
        }

        {
            preview_html(
                datasets["features"],
                "Actividad 1.5 — Matriz de 15 descriptores climáticos",
                (
                    "Una fila por celda climática y una columna "
                    "por descriptor utilizado para caracterización."
                ),
            )
        }

        {
            preview_html(
                datasets["selected_raw"],
                "Actividad 2.1 — Variables seleccionadas antes de Z-score",
                (
                    "Subconjunto de variables que pasa al proceso "
                    "de estandarización y PCA."
                ),
            )
        }

        {
            preview_html(
                datasets["standardized"],
                "Actividad 2.1 — Dataset después de StandardScaler",
                (
                    "Las variables utilizadas por PCA quedan "
                    "centradas aproximadamente en 0 y escaladas "
                    "a desviación estándar aproximadamente 1."
                ),
            )
        }

        {
            preview_html(
                datasets["pca"],
                "Actividad 2.2 — Scores PCA",
                (
                    "Representación reducida que reciben HAC-Ward "
                    "y SKATER."
                ),
            )
        }

        {
            preview_html(
                datasets["final_analysis"],
                "Actividad 3.4 — Producto analítico final",
                (
                    "Dataset zonificado con los descriptores "
                    "climáticos interpretativos."
                ),
            )
        }

        {
            preview_html(
                datasets["final_full"],
                "Actividad 3.4 — Producto espacial completo",
                (
                    "Conserva todo el dominio espacial oficial, "
                    "incluidas las celdas sin zonificación climática."
                ),
            )
        }
    </section>
    """


# ============================================================
# CORRELACIONES
# ============================================================


def build_correlation_section(
    runs,
):
    redundancy_dir = (
        runs[
            "redundancy_meta_path"
        ].parent
    )

    standardized_dir = (
        runs[
            "standardized_meta_path"
        ].parent
    )

    full_corr = (
        redundancy_dir
        / "full_correlation_matrix.csv"
    )

    selected_corr = (
        standardized_dir
        / "selected_correlation_matrix.csv"
    )

    high_pairs = (
        redundancy_dir
        / "high_correlation_pairs_ge_090.csv"
    )

    variability = (
        redundancy_dir
        / "feature_variability.csv"
    )

    scaler = (
        standardized_dir
        / "scaler_parameters.csv"
    )

    full_heatmap = (
        ASSETS_DIR
        / "correlation_15_features.png"
    )

    selected_heatmap = (
        ASSETS_DIR
        / "correlation_selected_features.png"
    )

    if full_corr.exists():
        generate_corr_heatmap(
            full_corr,
            full_heatmap,
            (
                "Matriz de correlación — "
                "descriptores originales"
            ),
        )

    if selected_corr.exists():
        generate_corr_heatmap(
            selected_corr,
            selected_heatmap,
            (
                "Matriz de correlación — "
                "variables retenidas"
            ),
        )

    pairs_html = ""

    if high_pairs.exists():
        pairs = pd.read_csv(
            high_pairs
        )

        pairs_html = (
            pairs.to_html(
                index=False,
                border=0,
                classes="data-table",
                escape=True,
            )
        )

    return f"""
    <section id="correlation">
        <h2>
            2. Redundancia y estandarización
        </h2>

        <div class="intro">
            La selección de variables se basa en el diagnóstico
            explícito de redundancia. La matriz completa permite
            observar la estructura de correlaciones antes de
            reducir el conjunto de descriptores.
        </div>

        <div class="gallery two">
            {
                image_html(
                    "Correlación de los descriptores originales",
                    full_heatmap,
                    (
                        "Se anotan la diagonal y las correlaciones "
                        "con |r| ≥ 0,90."
                    ),
                )
            }

            {
                image_html(
                    "Correlación después de selección",
                    selected_heatmap,
                    (
                        "Matriz de las variables retenidas para PCA."
                    ),
                )
            }
        </div>

        <h3>
            Pares marcados para revisión por alta correlación
        </h3>

        <div class="table-scroll">
            {pairs_html}
        </div>

        <h3>
            Archivos de Actividad 2.1
        </h3>

        <div class="artifact-grid">
            {
                artifact_html(
                    "Matriz de correlación completa",
                    full_corr,
                )
            }

            {
                artifact_html(
                    "Pares |r| ≥ 0,90",
                    high_pairs,
                )
            }

            {
                artifact_html(
                    "Variabilidad por feature",
                    variability,
                )
            }

            {
                artifact_html(
                    "Matriz correlación seleccionada",
                    selected_corr,
                )
            }

            {
                artifact_html(
                    "Parámetros StandardScaler",
                    scaler,
                )
            }
        </div>
    </section>
    """


# ============================================================
# HAC
# ============================================================


def build_hac_section(
    runs,
):
    run_dir = (
        runs[
            "hac_dir"
        ]
    )

    metrics_path = (
        run_dir
        / "hac_metrics.csv"
    )

    metrics = pd.read_csv(
        metrics_path
    )

    metrics_display = (
        metrics.copy()
    )

    for column in [
        "silhouette",
        "davies_bouldin",
        "wss",
    ]:
        metrics_display[
            column
        ] = (
            metrics_display[
                column
            ].round(4)
        )

    table_html = (
        metrics_display.to_html(
            index=False,
            border=0,
            classes="data-table",
            escape=True,
        )
    )

    return f"""
    <section id="hac">
        <h2>
            3. HAC-Ward — evidencia completa
        </h2>

        <div class="intro">
            HAC-Ward fue evaluado para todos los valores candidatos
            de K. La selección de K no se realiza dentro de esta
            actividad.
        </div>

        <div class="gallery two">
            {
                image_html(
                    "Dendrograma HAC-Ward",
                    (
                        run_dir
                        / "figures"
                        / "dendrogram.png"
                    ),
                )
            }

            {
                image_html(
                    "Silhouette vs K",
                    (
                        run_dir
                        / "figures"
                        / "silhouette_vs_k.png"
                    ),
                )
            }

            {
                image_html(
                    "Davies–Bouldin vs K",
                    (
                        run_dir
                        / "figures"
                        / "davies_bouldin_vs_k.png"
                    ),
                )
            }

            {
                image_html(
                    "WSS / WCSS vs K",
                    (
                        run_dir
                        / "figures"
                        / "wss_vs_k.png"
                    ),
                    (
                        "WSS corresponde al Within-Cluster "
                        "Sum of Squares, también llamado WCSS."
                    ),
                )
            }
        </div>

        <h3>
            Métricas por K
        </h3>

        <div class="table-scroll">
            {table_html}
        </div>

        <h3>
            Mapas HAC para todos los K
        </h3>

        <div class="gallery three">
            {
                "".join(
                    image_html(
                        f"HAC-Ward — K={int(k)}",
                        (
                            run_dir
                            / "figures"
                            / "maps"
                            / f"hac_k{int(k)}.png"
                        ),
                    )
                    for k
                    in metrics[
                        "k"
                    ]
                )
            }
        </div>
    </section>
    """


# ============================================================
# SKATER
# ============================================================


def build_skater_section(
    runs,
):
    run_dir = (
        runs[
            "skater_dir"
        ]
    )

    metrics_path = (
        run_dir
        / "skater_metrics.csv"
    )

    metrics = pd.read_csv(
        metrics_path
    )

    display = (
        metrics.copy()
    )

    for column in [
        "silhouette",
        "davies_bouldin",
        "wss",
    ]:
        display[
            column
        ] = (
            display[
                column
            ].round(4)
        )

    table_html = (
        display.to_html(
            index=False,
            border=0,
            classes="data-table",
            escape=True,
        )
    )

    return f"""
    <section id="skater">
        <h2>
            4. SKATER — evidencia completa
        </h2>

        <div class="intro">
            SKATER utiliza la misma representación PCA y el mismo
            rango de K, incorporando explícitamente la contigüidad
            espacial Rook.
        </div>

        <div class="gallery three">
            {
                image_html(
                    "Silhouette vs K",
                    (
                        run_dir
                        / "figures"
                        / "silhouette_vs_k.png"
                    ),
                )
            }

            {
                image_html(
                    "Davies–Bouldin vs K",
                    (
                        run_dir
                        / "figures"
                        / "davies_bouldin_vs_k.png"
                    ),
                )
            }

            {
                image_html(
                    "WSS / WCSS vs K",
                    (
                        run_dir
                        / "figures"
                        / "wss_vs_k.png"
                    ),
                )
            }
        </div>

        <h3>
            Métricas por K
        </h3>

        <div class="table-scroll">
            {table_html}
        </div>

        <h3>
            Mapas SKATER para todos los K
        </h3>

        <div class="gallery three">
            {
                "".join(
                    image_html(
                        f"SKATER — K={int(k)}",
                        (
                            run_dir
                            / "figures"
                            / "maps"
                            / f"skater_k{int(k)}.png"
                        ),
                    )
                    for k
                    in metrics[
                        "k"
                    ]
                )
            }
        </div>
    </section>
    """


# ============================================================
# HAC VS SKATER PARA CADA K
# ============================================================


def build_k_comparison_section(
    runs,
):
    hac_dir = (
        runs[
            "hac_dir"
        ]
    )

    skater_dir = (
        runs[
            "skater_dir"
        ]
    )

    k_values = [
        int(k)
        for k in runs[
            "k_selection"
        ][
            "k_values"
        ]
    ]

    selected_k = int(
        runs[
            "k_selection"
        ][
            "selected_k"
        ]
    )

    blocks = []

    for k in k_values:
        selected = (
            " selected-k"
            if k
            == selected_k
            else ""
        )

        badge = (
            '<span class="selected-badge">'
            'K* seleccionado'
            '</span>'
            if k
            == selected_k
            else ""
        )

        blocks.append(
            f"""
            <div class="k-block{selected}">
                <h3>
                    K = {k}
                    {badge}
                </h3>

                <div class="gallery two">
                    {
                        image_html(
                            f"HAC-Ward K={k}",
                            (
                                hac_dir
                                / "figures"
                                / "maps"
                                / f"hac_k{k}.png"
                            ),
                        )
                    }

                    {
                        image_html(
                            f"SKATER K={k}",
                            (
                                skater_dir
                                / "figures"
                                / "maps"
                                / f"skater_k{k}.png"
                            ),
                        )
                    }
                </div>
            </div>
            """
        )

    return f"""
    <section id="k-comparison">
        <h2>
            5. Comparación visual HAC-Ward vs SKATER
        </h2>

        <div class="intro">
            Cada fila compara ambos algoritmos con exactamente el
            mismo K. Esto permite observar directamente qué cambia
            al imponer contigüidad espacial.
        </div>

        {"".join(blocks)}
    </section>
    """


# ============================================================
# SELECCIÓN K
# ============================================================


def build_k_selection_section(
    runs,
):
    metadata = (
        runs[
            "k_selection"
        ]
    )

    run_dir = (
        OUTPUTS
        / "runs"
        / "oe2"
        / "act_2_5"
        / metadata[
            "run_id"
        ]
    )

    summary_path = (
        run_dir
        / "k_selection_summary.csv"
    )

    summary = pd.read_csv(
        summary_path
    )

    display = (
        summary.copy()
    )

    for column in [
        "hac_silhouette",
        "hac_davies_bouldin",
        "skater_silhouette",
        "skater_davies_bouldin",
        "mean_evidence_rank",
    ]:
        if column in display:
            display[
                column
            ] = (
                display[
                    column
                ].round(4)
            )

    table_html = (
        display.to_html(
            index=False,
            border=0,
            classes="data-table",
            escape=True,
        )
    )

    return f"""
    <section id="k-selection">
        <h2>
            6. Selección multicriterio de K
        </h2>

        <div class="summary-banner">
            K* seleccionado:
            <strong>
                {int(metadata["selected_k"])}
            </strong>

            · Codo HAC:
            <strong>
                {int(metadata["wss_elbows"]["hac"])}
            </strong>

            · Codo SKATER:
            <strong>
                {int(metadata["wss_elbows"]["skater"])}
            </strong>
        </div>

        <div class="gallery three">
            {
                image_html(
                    "Silhouette HAC vs SKATER",
                    (
                        run_dir
                        / "figures"
                        / "silhouette_comparison.png"
                    ),
                )
            }

            {
                image_html(
                    "Davies–Bouldin HAC vs SKATER",
                    (
                        run_dir
                        / "figures"
                        / "davies_bouldin_comparison.png"
                    ),
                )
            }

            {
                image_html(
                    "WSS / WCSS y codos",
                    (
                        run_dir
                        / "figures"
                        / "wss_comparison.png"
                    ),
                )
            }
        </div>

        <h3>
            Tabla multicriterio completa
        </h3>

        <div class="table-scroll">
            {table_html}
        </div>
    </section>
    """


# ============================================================
# ARCHIVOS / ARTEFACTOS
# ============================================================


def build_artifact_section(
    runs,
    datasets,
):
    hac_dir = (
        runs[
            "hac_dir"
        ]
    )

    skater_dir = (
        runs[
            "skater_dir"
        ]
    )

    pca_run = (
        runs[
            "pca"
        ][
            "run_id"
        ]
    )

    pca_run_dir = (
        OUTPUTS
        / "runs"
        / "oe2"
        / "act_2_2"
        / pca_run
    )

    items = [
        (
            "Baseline ERA5-Land",
            datasets[
                "baseline"
            ],
        ),
        (
            "Dataset transformado",
            datasets[
                "processed"
            ],
        ),
        (
            "15 descriptores",
            datasets[
                "features"
            ],
        ),
        (
            "7 variables seleccionadas",
            datasets[
                "selected_raw"
            ],
        ),
        (
            "7 variables estandarizadas",
            datasets[
                "standardized"
            ],
        ),
        (
            "Scores PCA",
            datasets[
                "pca"
            ],
        ),
        (
            "Varianza PCA",
            pca_run_dir
            / "explained_variance.csv",
        ),
        (
            "Loadings PCA",
            pca_run_dir
            / "loadings.csv",
        ),
        (
            "Métricas HAC",
            hac_dir
            / "hac_metrics.csv",
        ),
        (
            "Métricas SKATER",
            skater_dir
            / "skater_metrics.csv",
        ),
        (
            "Producto final analítico",
            datasets[
                "final_analysis"
            ],
        ),
        (
            "Producto final dominio completo",
            datasets[
                "final_full"
            ],
        ),
    ]

    return f"""
    <section id="artifacts">
        <h2>
            7. Índice de archivos principales
        </h2>

        <div class="intro">
            Aquí se resume qué archivo contiene cada producto
            importante del pipeline. Se muestran rutas relativas
            al repositorio para mantener reproducibilidad.
        </div>

        <div class="artifact-grid">
            {
                "".join(
                    artifact_html(
                        title,
                        path,
                    )
                    for (
                        title,
                        path,
                    )
                    in items
                )
            }
        </div>
    </section>
    """


# ============================================================
# CSS / PÁGINA
# ============================================================


STYLE = """
<style>
:root {
    --bg: #f4f6f8;
    --panel: #ffffff;
    --text: #18202a;
    --muted: #667085;
    --border: #d8dee7;
    --accent: #245c36;
    --accent-soft: #e8f2eb;
    --warning: #fff5cc;
}

* {
    box-sizing: border-box;
}

html {
    scroll-behavior: smooth;
}

body {
    margin: 0;
    font-family:
        Inter,
        system-ui,
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        sans-serif;
    background: var(--bg);
    color: var(--text);
}

header {
    background: #173d25;
    color: white;
    padding: 1.3rem 2rem;
    position: sticky;
    top: 0;
    z-index: 20;
}

header h1 {
    margin: 0;
    font-size: 1.25rem;
}

header nav {
    margin-top: 0.7rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
}

header a {
    color: white;
    text-decoration: none;
    padding: 0.35rem 0.55rem;
    border: 1px solid rgba(255,255,255,.35);
    border-radius: 6px;
    font-size: 0.84rem;
}

main {
    max-width: 1500px;
    margin: auto;
    padding: 2rem;
}

section {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 2rem;
    padding: 1.5rem;
}

.subsection {
    border: 0;
    border-top: 1px solid var(--border);
    border-radius: 0;
    padding-left: 0;
    padding-right: 0;
    margin-top: 1.5rem;
}

h2 {
    margin-top: 0;
    color: #173d25;
}

h3 {
    margin-top: 1.8rem;
}

h4 {
    font-size: 1.05rem;
}

h5 {
    margin-bottom: .5rem;
}

code,
pre {
    font-family:
        "JetBrains Mono",
        "Fira Code",
        monospace;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.intro {
    padding: 1rem;
    background: var(--accent-soft);
    border-left: 5px solid var(--accent);
    margin-bottom: 1.5rem;
    line-height: 1.5;
}

.summary-banner {
    font-size: 1.15rem;
    padding: 1rem;
    background: var(--accent-soft);
    border-radius: 8px;
    margin-bottom: 1.5rem;
}

.warning {
    background: var(--warning);
    padding: 1rem;
    border-radius: 8px;
}

.artifact-box {
    display: grid;
    gap: .5rem;
    margin: 1rem 0;
    background: #f8fafc;
    border: 1px solid var(--border);
    padding: 1rem;
    border-radius: 8px;
}

.artifact-box div {
    display: grid;
    grid-template-columns: 120px 1fr;
    gap: 1rem;
}

.artifact-grid {
    display: grid;
    grid-template-columns:
        repeat(
            auto-fit,
            minmax(280px, 1fr)
        );
    gap: 1rem;
}

.artifact-card {
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 1rem;
    display: flex;
    flex-direction: column;
    gap: .5rem;
    background: #fafbfc;
    overflow-wrap: anywhere;
}

.artifact-card strong {
    color: #173d25;
}

.artifact-card code {
    font-size: .76rem;
    color: var(--muted);
}

.artifact-card small {
    color: var(--muted);
}

.gallery {
    display: grid;
    gap: 1rem;
    margin: 1rem 0 2rem;
}

.gallery.two {
    grid-template-columns:
        repeat(
            auto-fit,
            minmax(430px, 1fr)
        );
}

.gallery.three {
    grid-template-columns:
        repeat(
            auto-fit,
            minmax(320px, 1fr)
        );
}

.figure-card {
    margin: 0;
    padding: 1rem;
    border: 1px solid var(--border);
    border-radius: 9px;
    background: white;
}

.figure-card img {
    display: block;
    width: 100%;
    max-height: 720px;
    object-fit: contain;
}

.figure-card figcaption {
    margin-top: .7rem;
    font-size: .82rem;
    color: var(--muted);
    overflow-wrap: anywhere;
}

.table-scroll {
    overflow-x: auto;
    margin-bottom: 1rem;
}

.data-table {
    border-collapse: collapse;
    width: max-content;
    min-width: 100%;
    font-size: .78rem;
}

.data-table th,
.data-table td {
    border: 1px solid var(--border);
    padding: .45rem .55rem;
    white-space: nowrap;
}

.data-table th {
    background: #eef2f6;
    position: sticky;
    top: 0;
}

.k-block {
    border-top: 2px solid var(--border);
    padding-top: 1rem;
    margin-top: 2rem;
}

.k-block.selected-k {
    border: 3px solid #3b7d4e;
    padding: 1rem;
    border-radius: 10px;
    background: #f1f8f3;
}

.selected-badge {
    display: inline-block;
    margin-left: .7rem;
    background: #245c36;
    color: white;
    padding: .25rem .5rem;
    border-radius: 99px;
    font-size: .72rem;
}

.back {
    display: inline-block;
    margin-bottom: 1rem;
    color: #245c36;
    font-weight: 600;
}

@media (max-width: 700px) {
    main {
        padding: .8rem;
    }

    .gallery.two,
    .gallery.three {
        grid-template-columns: 1fr;
    }

    header {
        position: static;
    }
}
</style>
"""


def build_page(
    runs,
    datasets,
):
    return f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta
    name="viewport"
    content="width=device-width, initial-scale=1"
>
<title>
Evidencia y datasets — Zonificación climática del Maule
</title>

{STYLE}

</head>

<body>

<header>
    <h1>
        Evidencia, datasets y diagnósticos
    </h1>

    <nav>
        <a href="index.html">
            ← Explorador principal
        </a>

        <a href="#datasets">
            Datasets
        </a>

        <a href="#correlation">
            Correlaciones
        </a>

        <a href="#hac">
            HAC
        </a>

        <a href="#skater">
            SKATER
        </a>

        <a href="#k-comparison">
            HAC vs SKATER
        </a>

        <a href="#k-selection">
            Selección K
        </a>

        <a href="#artifacts">
            Archivos
        </a>
    </nav>
</header>

<main>

    <a
        class="back"
        href="index.html"
    >
        ← Volver al explorador metodológico
    </a>

    <section>
        <h2>
            ¿Qué muestra esta página?
        </h2>

        <div class="intro">
            Esta página complementa el explorador principal.
            No recalcula la zonificación: lee directamente los
            datasets, métricas, figuras y artefactos producidos por
            las actividades reproducibles del pipeline.
        </div>
    </section>

    {
        build_dataset_section(
            runs,
            datasets,
        )
    }

    {
        build_correlation_section(
            runs,
        )
    }

    {
        build_hac_section(
            runs,
        )
    }

    {
        build_skater_section(
            runs,
        )
    }

    {
        build_k_comparison_section(
            runs,
        )
    }

    {
        build_k_selection_section(
            runs,
        )
    }

    {
        build_artifact_section(
            runs,
            datasets,
        )
    }

</main>

</body>
</html>
"""


# ============================================================
# ENLACE DESDE INDEX
# ============================================================


def patch_main_index():
    if not INDEX_PATH.exists():
        print(
            "No existe index.html; "
            "no se agrega enlace todavía."
        )
        return

    text = INDEX_PATH.read_text(
        encoding="utf-8"
    )

    marker = (
        'href="evidencia.html"'
    )

    if marker in text:
        return

    link = """
    <a
        class="nav-item"
        href="evidencia.html"
        style="
            background:#173d25;
            color:white;
            font-weight:700;
        "
    >
        Evidencia y datasets<br>
        Gráficos · archivos · previews
    </a>
    """

    if "</aside>" in text:
        text = text.replace(
            "</aside>",
            link
            + "\n</aside>",
            1,
        )

    elif "<body" in text:
        body_end = text.find(
            ">",
            text.find(
                "<body"
            ),
        )

        text = (
            text[
                : body_end + 1
            ]
            + f"""
            <div style="
                padding:1rem;
                background:#173d25;
            ">
                <a
                    href="evidencia.html"
                    style="
                        color:white;
                        font-weight:bold;
                    "
                >
                    Evidencia y datasets
                </a>
            </div>
            """
            + text[
                body_end + 1 :
            ]
        )

    INDEX_PATH.write_text(
        text,
        encoding="utf-8",
    )


# ============================================================
# MAIN
# ============================================================


def main():
    EXPLORER_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ASSETS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(
        "GENERANDO EVIDENCIA DEL EXPLORADOR"
    )
    print(
        "=================================="
    )

    runs = resolve()

    datasets = resolve_datasets(
        runs
    )

    for key, path in (
        datasets.items()
    ):
        print(
            f"{key}: {path}"
        )

    page = build_page(
        runs,
        datasets,
    )

    EVIDENCE_PATH.write_text(
        page,
        encoding="utf-8",
    )

    patch_main_index()

    print()
    print(
        "EVIDENCIA GENERADA"
    )
    print(
        "=================="
    )

    print(
        f"Página: {EVIDENCE_PATH}"
    )

    print(
        f"Assets: {ASSETS_DIR}"
    )

    print()
    print(
        "El explorador principal quedó "
        "enlazado a evidencia.html"
    )


if __name__ == "__main__":
    main()
