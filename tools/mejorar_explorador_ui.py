from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPLORER_DIR = (
    ROOT
    / "outputs"
    / "explorer"
)

INDEX_PATH = (
    EXPLORER_DIR
    / "index.html"
)

EVIDENCE_PATH = (
    EXPLORER_DIR
    / "evidencia.html"
)


STYLE_START = (
    "<!-- EXPLORER_UI_V3_STYLE_START -->"
)

STYLE_END = (
    "<!-- EXPLORER_UI_V3_STYLE_END -->"
)

SCRIPT_START = (
    "<!-- EXPLORER_UI_V3_SCRIPT_START -->"
)

SCRIPT_END = (
    "<!-- EXPLORER_UI_V3_SCRIPT_END -->"
)

EVIDENCE_SIDEBAR_START = (
    "<!-- EXPLORER_UI_V3_EVIDENCE_SIDEBAR_START -->"
)

EVIDENCE_SIDEBAR_END = (
    "<!-- EXPLORER_UI_V3_EVIDENCE_SIDEBAR_END -->"
)


# ============================================================
# CSS COMPARTIDO
# ============================================================

SHARED_STYLE = r"""
<style id="explorer-ui-v3">
:root {
    --ui-sidebar-width: 282px;
    --ui-sidebar-bg: #f7f9f7;
    --ui-sidebar-border: #d8e1d8;
    --ui-sidebar-text: #29352d;
    --ui-sidebar-muted: #6f7b72;
    --ui-green: #245c36;
    --ui-green-dark: #173d25;
    --ui-green-soft: #e8f2eb;
    --ui-hover: #edf4ef;
    --ui-main-bg: #ffffff;
}


/* =========================================================
   SIDEBAR COMÚN
   ========================================================= */

aside {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    bottom: 0 !important;

    width: var(--ui-sidebar-width) !important;
    max-width: var(--ui-sidebar-width) !important;

    overflow-y: auto !important;
    overflow-x: hidden !important;

    padding-top: 64px !important;
    padding-bottom: 28px !important;

    background:
        var(--ui-sidebar-bg) !important;

    border-right:
        1px solid
        var(--ui-sidebar-border) !important;

    box-shadow:
        5px 0 20px
        rgba(0, 0, 0, 0.035) !important;

    z-index: 900 !important;

    transition:
        transform .22s ease,
        box-shadow .22s ease !important;
}


/* Links normales del sidebar */

aside a.nav-item {
    display: block !important;

    margin:
        3px 10px !important;

    padding:
        10px 12px !important;

    border-radius:
        8px !important;

    color:
        var(--ui-sidebar-text) !important;

    text-decoration:
        none !important;

    line-height:
        1.25 !important;

    transition:
        background .14s ease,
        color .14s ease,
        transform .14s ease !important;
}


aside a.nav-item:hover {
    background:
        var(--ui-hover) !important;

    color:
        var(--ui-green-dark) !important;

    transform:
        translateX(2px);
}


aside a.nav-item.ui-active {
    background:
        var(--ui-green) !important;

    color:
        #ffffff !important;

    box-shadow:
        0 3px 10px
        rgba(36, 92, 54, .18);
}


/* La pestaña Evidencia se ve igual que las actividades */

aside a.nav-item[href="evidencia.html"],
aside a.nav-item[href$="/evidencia.html"] {
    margin-top:
        15px !important;

    border-top:
        1px solid
        var(--ui-sidebar-border);

    border-radius:
        0 0 8px 8px !important;

    padding-top:
        15px !important;
}


/* =========================================================
   BOTÓN PLEGAR / DESPLEGAR
   ========================================================= */

#explorer-sidebar-toggle {
    position: fixed;

    top: 14px;
    left: 14px;

    width: 40px;
    height: 40px;

    border: 0;
    border-radius: 10px;

    background:
        var(--ui-green-dark);

    color:
        #ffffff;

    font-size:
        21px;

    cursor: pointer;

    display: flex;
    align-items: center;
    justify-content: center;

    z-index: 1500;

    box-shadow:
        0 4px 13px
        rgba(0, 0, 0, .18);

    transition:
        background .15s ease,
        transform .15s ease;
}


#explorer-sidebar-toggle:hover {
    background:
        var(--ui-green);

    transform:
        scale(1.04);
}


#explorer-sidebar-toggle:focus-visible {
    outline:
        3px solid
        rgba(36, 92, 54, .28);

    outline-offset:
        3px;
}


/* =========================================================
   SIDEBAR PLEGADO
   ========================================================= */

body.sidebar-collapsed aside {
    transform:
        translateX(
            calc(
                -1 * var(--ui-sidebar-width)
            )
        ) !important;
}


body.sidebar-collapsed main {
    margin-left:
        0 !important;

    width:
        100% !important;

    max-width:
        none !important;
}


/* En evidencia también expandimos el header */

body.sidebar-collapsed[data-ui-page="evidence"]
> header {
    margin-left:
        0 !important;
}


/* =========================================================
   VISTA ÚNICA DE ACTIVIDAD
   ========================================================= */

[hidden] {
    display:
        none !important;
}


.ui-activity-view {
    animation:
        uiViewEnter .16s ease;
}


@keyframes uiViewEnter {
    from {
        opacity: .55;
        transform:
            translateY(5px);
    }

    to {
        opacity: 1;
        transform:
            translateY(0);
    }
}


/* Evitar páginas demasiado angostas */

body.sidebar-collapsed main > section {
    max-width:
        1600px;
}


/* =========================================================
   EVIDENCIA — MISMO SHELL QUE EXPLORADOR
   ========================================================= */

body[data-ui-page="evidence"] {
    background:
        #f4f6f5 !important;
}


/* El header de evidencia ahora se siente como encabezado
   de una vista del mismo explorador */

body[data-ui-page="evidence"]
> header {
    position:
        relative !important;

    top:
        auto !important;

    margin-left:
        var(--ui-sidebar-width) !important;

    padding:
        28px 38px 20px !important;

    background:
        #ffffff !important;

    color:
        var(--ui-sidebar-text) !important;

    border-bottom:
        1px solid
        var(--ui-sidebar-border) !important;

    box-shadow:
        none !important;

    transition:
        margin-left .22s ease !important;
}


body[data-ui-page="evidence"]
> header h1 {
    color:
        var(--ui-green-dark) !important;

    font-size:
        1.55rem !important;

    margin:
        0 0 12px !important;
}


/* Navegación interna de Evidencia como chips discretos */

body[data-ui-page="evidence"]
> header nav {
    display:
        flex !important;

    flex-wrap:
        wrap !important;

    gap:
        7px !important;

    margin:
        0 !important;
}


body[data-ui-page="evidence"]
> header nav a {
    color:
        var(--ui-green-dark) !important;

    background:
        var(--ui-green-soft) !important;

    border:
        1px solid
        #d4e4d8 !important;

    border-radius:
        999px !important;

    padding:
        6px 11px !important;

    text-decoration:
        none !important;

    font-size:
        .80rem !important;
}


body[data-ui-page="evidence"]
> header nav a:hover {
    background:
        #dbeadf !important;
}


/* Main de evidencia */

body[data-ui-page="evidence"]
main {
    margin-left:
        var(--ui-sidebar-width) !important;

    max-width:
        none !important;

    width:
        auto !important;

    padding:
        28px 34px 60px !important;

    transition:
        margin-left .22s ease !important;
}


/* La flecha "volver" deja de ser necesaria porque
   ya tenemos sidebar completo */

body[data-ui-page="evidence"]
main > a.back {
    display:
        none !important;
}


/* Tarjetas evidencia más parecidas al explorador */

body[data-ui-page="evidence"]
main > section {
    max-width:
        1500px;

    margin-left:
        auto;

    margin-right:
        auto;

    border:
        1px solid
        #dbe3dd !important;

    border-radius:
        12px !important;

    box-shadow:
        0 3px 14px
        rgba(0, 0, 0, .035);
}


body[data-ui-page="evidence"]
main > section h2 {
    color:
        var(--ui-green-dark) !important;
}


body[data-ui-page="evidence"]
.intro {
    background:
        #eef5f0 !important;

    border-left:
        4px solid
        var(--ui-green) !important;

    border-radius:
        0 8px 8px 0 !important;
}


/* =========================================================
   RESPONSIVE
   ========================================================= */

@media (
    max-width: 900px
) {

    aside {
        box-shadow:
            8px 0 24px
            rgba(0, 0, 0, .15) !important;
    }

    body:not(.sidebar-mobile-open)
    aside {
        transform:
            translateX(
                calc(
                    -1
                    * var(--ui-sidebar-width)
                )
            ) !important;
    }

    body.sidebar-mobile-open
    aside {
        transform:
            translateX(0)
            !important;
    }

    main {
        margin-left:
            0 !important;
    }

    body[data-ui-page="evidence"]
    > header {
        margin-left:
            0 !important;

        padding:
            65px 18px 18px
            !important;
    }

    body[data-ui-page="evidence"]
    main {
        margin-left:
            0 !important;

        padding:
            18px 10px 45px
            !important;
    }

}
</style>
"""


# ============================================================
# JAVASCRIPT COMPARTIDO
# ============================================================

SHARED_SCRIPT = r"""
<script id="explorer-ui-v3-script">
(() => {

    const body = document.body;

    const page =
        body.dataset.uiPage || "index";

    const sidebar =
        document.querySelector("aside");


    /* =====================================================
       BOTÓN SIDEBAR
       ===================================================== */

    if (
        sidebar
        && !document.getElementById(
            "explorer-sidebar-toggle"
        )
    ) {

        const button =
            document.createElement(
                "button"
            );

        button.id =
            "explorer-sidebar-toggle";

        button.type =
            "button";

        button.setAttribute(
            "aria-label",
            "Plegar o desplegar menú lateral"
        );

        button.title =
            "Plegar / desplegar menú";

        document.body.appendChild(
            button
        );


        const isMobile = () =>
            window.matchMedia(
                "(max-width: 900px)"
            ).matches;


        const renderButton = () => {

            let opened;

            if (
                isMobile()
            ) {

                opened =
                    body.classList.contains(
                        "sidebar-mobile-open"
                    );

            } else {

                opened =
                    !body.classList.contains(
                        "sidebar-collapsed"
                    );
            }

            button.textContent =
                opened
                ? "×"
                : "☰";

            button.setAttribute(
                "aria-expanded",
                opened
                    ? "true"
                    : "false"
            );
        };


        button.addEventListener(
            "click",
            () => {

                if (
                    isMobile()
                ) {

                    body.classList.toggle(
                        "sidebar-mobile-open"
                    );

                } else {

                    body.classList.toggle(
                        "sidebar-collapsed"
                    );
                }

                renderButton();
            }
        );


        window.addEventListener(
            "resize",
            renderButton
        );


        renderButton();
    }


    /* =====================================================
       EXPLORADOR PRINCIPAL:
       UNA SOLA ACTIVIDAD VISIBLE
       ===================================================== */

    if (
        page === "index"
        && sidebar
    ) {

        const navItems =
            Array.from(
                sidebar.querySelectorAll(
                    'a.nav-item[href^="#"]'
                )
            );


        const entries =
            navItems
            .map(
                anchor => {

                    const href =
                        anchor.getAttribute(
                            "href"
                        );

                    if (
                        !href
                        || href === "#"
                    ) {
                        return null;
                    }

                    const id =
                        href.slice(1);

                    const target =
                        document.getElementById(
                            id
                        );

                    if (
                        !target
                    ) {
                        return null;
                    }

                    target.classList.add(
                        "ui-activity-view"
                    );

                    return {
                        anchor,
                        id,
                        target,
                    };
                }
            )
            .filter(Boolean);


        if (
            entries.length
        ) {

            const showView = (
                id,
                pushHash = true
            ) => {

                let selected =
                    entries.find(
                        entry =>
                            entry.id === id
                    );

                if (
                    !selected
                ) {
                    selected =
                        entries[0];
                }


                for (
                    const entry
                    of entries
                ) {

                    const active =
                        entry === selected;

                    entry.target.hidden =
                        !active;

                    entry.anchor
                        .classList
                        .toggle(
                            "ui-active",
                            active
                        );
                }


                if (
                    pushHash
                    && window.location.hash
                    !== `#${selected.id}`
                ) {

                    history.replaceState(
                        null,
                        "",
                        `#${selected.id}`
                    );
                }


                window.scrollTo({
                    top: 0,
                    behavior: "instant",
                });


                if (
                    window.matchMedia(
                        "(max-width: 900px)"
                    ).matches
                ) {

                    body.classList.remove(
                        "sidebar-mobile-open"
                    );
                }
            };


            for (
                const entry
                of entries
            ) {

                entry.anchor
                    .addEventListener(
                        "click",
                        event => {

                            event.preventDefault();

                            showView(
                                entry.id,
                                true
                            );
                        }
                    );
            }


            window.addEventListener(
                "hashchange",
                () => {

                    const id =
                        window.location.hash
                        .replace(
                            /^#/,
                            ""
                        );

                    showView(
                        id,
                        false
                    );
                }
            );


            const initialId =
                window.location.hash
                    .replace(
                        /^#/,
                        ""
                    );

            showView(
                initialId,
                false
            );
        }
    }


    /* =====================================================
       PÁGINA EVIDENCIA:
       MARCAR LA PESTAÑA COMO ACTIVA
       ===================================================== */

    if (
        page === "evidence"
        && sidebar
    ) {

        const navItems =
            Array.from(
                sidebar.querySelectorAll(
                    "a.nav-item"
                )
            );


        for (
            const anchor
            of navItems
        ) {

            const href =
                anchor.getAttribute(
                    "href"
                ) || "";

            const active =
                href.endsWith(
                    "evidencia.html"
                );

            anchor
                .classList
                .toggle(
                    "ui-active",
                    active
                );
        }
    }

})();
</script>
"""


# ============================================================
# HELPERS
# ============================================================


def remove_marked_block(
    text: str,
    start: str,
    end: str,
) -> str:

    pattern = (
        re.escape(start)
        + r".*?"
        + re.escape(end)
    )

    return re.sub(
        pattern,
        "",
        text,
        flags=re.S,
    )


def set_body_page(
    text: str,
    page: str,
) -> str:

    match = re.search(
        r"<body\b[^>]*>",
        text,
        flags=re.I,
    )

    if not match:
        raise RuntimeError(
            "No encontré <body>."
        )

    tag = match.group(0)

    tag = re.sub(
        r'\sdata-ui-page="[^"]*"',
        "",
        tag,
        flags=re.I,
    )

    tag = (
        tag[:-1]
        + f' data-ui-page="{page}">'
    )

    return (
        text[:match.start()]
        + tag
        + text[match.end():]
    )


def inject_shared_ui(
    text: str,
) -> str:

    text = remove_marked_block(
        text,
        STYLE_START,
        STYLE_END,
    )

    text = remove_marked_block(
        text,
        SCRIPT_START,
        SCRIPT_END,
    )


    style_block = (
        "\n"
        + STYLE_START
        + "\n"
        + SHARED_STYLE
        + "\n"
        + STYLE_END
        + "\n"
    )


    script_block = (
        "\n"
        + SCRIPT_START
        + "\n"
        + SHARED_SCRIPT
        + "\n"
        + SCRIPT_END
        + "\n"
    )


    if "</head>" not in text:
        raise RuntimeError(
            "No encontré </head>."
        )

    text = text.replace(
        "</head>",
        style_block
        + "\n</head>",
        1,
    )


    if "</body>" not in text:
        raise RuntimeError(
            "No encontré </body>."
        )

    text = text.replace(
        "</body>",
        script_block
        + "\n</body>",
        1,
    )

    return text


def extract_sidebar(
    index_text: str,
) -> str:

    match = re.search(
        r"<aside\b[^>]*>.*?</aside>",
        index_text,
        flags=(
            re.S
            | re.I
        ),
    )

    if not match:
        raise RuntimeError(
            "No encontré sidebar <aside> "
            "en index.html."
        )

    return match.group(0)


def sidebar_for_evidence(
    sidebar: str,
) -> str:

    # En evidencia, los links internos
    # deben volver a index.html.

    sidebar = re.sub(
        r'href="#([^"]+)"',
        r'href="index.html#\1"',
        sidebar,
    )

    return sidebar


def inject_evidence_sidebar(
    evidence_text: str,
    sidebar: str,
) -> str:

    evidence_text = (
        remove_marked_block(
            evidence_text,
            EVIDENCE_SIDEBAR_START,
            EVIDENCE_SIDEBAR_END,
        )
    )


    block = (
        "\n"
        + EVIDENCE_SIDEBAR_START
        + "\n"
        + sidebar
        + "\n"
        + EVIDENCE_SIDEBAR_END
        + "\n"
    )


    match = re.search(
        r"<body\b[^>]*>",
        evidence_text,
        flags=re.I,
    )

    if not match:
        raise RuntimeError(
            "No encontré body "
            "en evidencia.html."
        )


    return (
        evidence_text[
            :match.end()
        ]
        + block
        + evidence_text[
            match.end():
        ]
    )


# ============================================================
# INDEX
# ============================================================


def improve_index():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            INDEX_PATH
        )

    text = INDEX_PATH.read_text(
        encoding="utf-8"
    )

    text = set_body_page(
        text,
        "index",
    )

    text = inject_shared_ui(
        text
    )

    INDEX_PATH.write_text(
        text,
        encoding="utf-8",
    )

    print(
        "index.html: UI por vistas aplicada."
    )

    return text


# ============================================================
# EVIDENCIA
# ============================================================


def improve_evidence(
    index_text: str,
):
    if not EVIDENCE_PATH.exists():
        raise FileNotFoundError(
            EVIDENCE_PATH
        )

    evidence = (
        EVIDENCE_PATH.read_text(
            encoding="utf-8"
        )
    )

    sidebar = extract_sidebar(
        index_text
    )

    sidebar = sidebar_for_evidence(
        sidebar
    )

    evidence = set_body_page(
        evidence,
        "evidence",
    )

    evidence = inject_evidence_sidebar(
        evidence,
        sidebar,
    )

    evidence = inject_shared_ui(
        evidence
    )

    EVIDENCE_PATH.write_text(
        evidence,
        encoding="utf-8",
    )

    print(
        "evidencia.html: "
        "sidebar y estética unificados."
    )


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print(
        "MEJORANDO UI DEL EXPLORADOR"
    )
    print(
        "==========================="
    )

    index_text = improve_index()

    improve_evidence(
        index_text
    )

    print()
    print(
        "RESULTADO UI"
    )
    print(
        "============"
    )

    print(
        "- Una actividad visible a la vez."
    )

    print(
        "- Sidebar plegable."
    )

    print(
        "- Evidencia integrada visualmente."
    )

    print(
        "- Navegación por hash preservada."
    )


if __name__ == "__main__":
    main()
