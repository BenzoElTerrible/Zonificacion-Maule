from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(script: str):
    path = (
        ROOT
        / "tools"
        / script
    )

    print()
    print(
        "=" * 70
    )

    print(
        f"EJECUTANDO: {script}"
    )

    print(
        "=" * 70
    )

    environment = (
        os.environ.copy()
    )

    src = str(
        ROOT
        / "src"
    )

    current_pythonpath = (
        environment.get(
            "PYTHONPATH",
            "",
        )
    )

    environment[
        "PYTHONPATH"
    ] = (
        src
        if not current_pythonpath
        else (
            src
            + os.pathsep
            + current_pythonpath
        )
    )

    subprocess.run(
        [
            sys.executable,
            str(path),
        ],
        cwd=ROOT,
        env=environment,
        check=True,
    )


def main():

    run(
        "generar_explorador.py"
    )

    run(
        "generar_evidencia_explorador.py"
    )

    run(
        "mejorar_explorador_ui.py"
    )

    print()
    print(
        "=" * 70
    )

    print(
        "EXPLORADOR COMPLETO RECONSTRUIDO"
    )

    print(
        "=" * 70
    )

    print(
        "Principal:"
    )

    print(
        ROOT
        / "outputs"
        / "explorer"
        / "index.html"
    )

    print()
    print(
        "Evidencia:"
    )

    print(
        ROOT
        / "outputs"
        / "explorer"
        / "evidencia.html"
    )


if __name__ == "__main__":
    main()
