"""Ejecuta los cuadernos del proyecto en orden, de la Actividad 1.1 a la 3.3.

Uso (desde la carpeta raíz del repositorio):
    uv run python reproducir.py                      # todos, de 1.1 a 3.3 (1.1 y 1.2 usan Google Earth Engine)
    uv run python reproducir.py --desde 1_3          # sin descargar: de 1.3 a 3.3 (necesita datos/1_2)
    uv run python reproducir.py --desde 1_5 --saltar 2_3   # solo con los archivos incluidos en el repositorio
    uv run python reproducir.py --solo 2_1 2_2       # solo algunas actividades
    uv run python reproducir.py --versiones          # escribe VERSIONES.md con las versiones instaladas

Cada cuaderno se ejecuta completo, de arriba abajo, en la carpeta notebooks/, y se guarda con sus salidas.
Después de ejecutar, comprobar los resultados con:  uv run python verificar_resultados.py
"""
import argparse
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
NOTEBOOKS = RAIZ / "notebooks"
ORDEN = [
    "1_1_grilla", "1_2_extraccion_era5", "1_3_procesamiento", "1_4_descriptores", "1_5_estandarizacion",
    "2_1_hac", "2_2_pca", "2_3_ventanas",
    "3_1_cortes", "3_2_estabilidad", "3_3_producto_final",
]
USAN_GEE = {"1_1_grilla", "1_2_extraccion_era5"}
LIBRERIAS = ["earthengine-api", "pandas", "pyarrow", "numpy", "geopandas", "shapely", "pyogrio", "scikit-learn",
             "scipy", "matplotlib", "libpysal", "ipykernel", "nbclient", "nbformat", "jupyterlab", "notebook"]


def escribir_versiones():
    filas = [f"| Python | {platform.python_version()} |"]
    for lib in LIBRERIAS:
        try:
            filas.append(f"| {lib} | {metadata.version(lib)} |")
        except metadata.PackageNotFoundError:
            pass
    texto = ("# Versiones usadas\n\nGenerado con `uv run python reproducir.py --versiones`. "
             "Las versiones exactas de todas las dependencias están fijadas en `uv.lock`.\n\n"
             f"Sistema: {platform.system()} {platform.release()}\n\n| Librería | Versión |\n|---|---|\n" + "\n".join(filas) + "\n")
    (RAIZ / "VERSIONES.md").write_text(texto, encoding="utf-8")
    print(texto)


def elegir(args):
    def nombre(prefijo):
        encontrados = [n for n in ORDEN if n.startswith(prefijo)]
        if not encontrados:
            sys.exit(f"No existe la actividad '{prefijo}'. Opciones: {', '.join(ORDEN)}")
        return encontrados[0]
    if args.solo:
        return [nombre(p) for p in args.solo]
    inicio = ORDEN.index(nombre(args.desde)) if args.desde else 0
    fin = ORDEN.index(nombre(args.hasta)) + 1 if args.hasta else len(ORDEN)
    saltar = {nombre(p) for p in (args.saltar or [])}
    return [n for n in ORDEN[inicio:fin] if n not in saltar]


def ejecutar(nombres):
    try:
        import nbformat
        from nbclient import NotebookClient
    except ImportError:
        sys.exit("Faltan nbclient y nbformat. Instálalos con:  uv add --dev nbclient nbformat ipykernel")
    for n in nombres:
        ruta = NOTEBOOKS / f"{n}.ipynb"
        if not ruta.exists():
            sys.exit(f"No se encuentra {ruta}")
        aviso = "  (usa Google Earth Engine)" if n in USAN_GEE else ""
        print(f"→ {n}{aviso} ...", end=" ", flush=True)
        inicio = time.time()
        nb = nbformat.read(ruta, as_version=4)
        NotebookClient(nb, timeout=None, kernel_name="python3",
                       resources={"metadata": {"path": str(NOTEBOOKS)}}).execute()
        nbformat.write(nb, ruta)
        print(f"listo en {time.time() - inicio:.0f} s")
    print("\nTerminado. Comprueba los resultados con:  uv run python verificar_resultados.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--desde", help="primera actividad, por ejemplo 1_3")
    p.add_argument("--hasta", help="última actividad, por ejemplo 2_1")
    p.add_argument("--solo", nargs="+", help="solo estas actividades, por ejemplo 2_1 2_2")
    p.add_argument("--saltar", nargs="+", help="no ejecutar estas actividades, por ejemplo 2_3")
    p.add_argument("--versiones", action="store_true", help="escribe VERSIONES.md y termina")
    a = p.parse_args()
    if a.versiones:
        escribir_versiones()
    else:
        ejecutar(elegir(a))
