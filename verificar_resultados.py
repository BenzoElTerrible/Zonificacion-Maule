"""Comprueba que los resultados principales de la memoria se reproducen.

Uso (desde la carpeta raíz del repositorio, después de ejecutar los cuadernos):
    uv run python verificar_resultados.py

Compara los archivos de datos/ con los valores informados en la memoria (redondeados como en el escrito).
Muestra OK o FALLA por cada valor y termina con código 1 si alguno no coincide.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
D = RAIZ / "datos"
resultados = []


def revisar(nombre, obtenido, esperado, tol=0.006):
    if obtenido is None:
        resultados.append(("FALTA", nombre, "archivo no encontrado", esperado))
        return
    ok = abs(obtenido - esperado) <= tol if isinstance(esperado, float) else obtenido == esperado
    resultados.append(("OK" if ok else "FALLA", nombre, obtenido, esperado))


def leer(ruta, **kw):
    return pd.read_csv(ruta, **kw) if ruta.exists() else None


def fila_k(tabla, k):
    for clave in (k, f"K{k}", str(k)):
        if clave in tabla.index:
            return tabla.loc[clave]
    raise KeyError(k)


# OE1: celdas y descriptores
try:
    import geopandas as gpd
    g = D / "1_1/grilla.gpkg"
    revisar("Celdas de la grilla", len(gpd.read_file(g)) if g.exists() else None, 353)
except ImportError:
    pass
m = leer(D / "1_5/matriz_estandarizada.csv", index_col=0)
revisar("Celdas con datos", None if m is None else len(m), 340)
revisar("Descriptores conservados", None if m is None else m.shape[1], 9)
s = leer(D / "1_4/seleccion_descriptores.csv")
revisar("Descriptores propuestos", None if s is None else len(s), 15)

# OE2: PCA (se recalcula desde la matriz, el cuaderno 2.2 no guarda la varianza en un archivo)
if m is not None:
    from sklearn.decomposition import PCA
    pct = 100 * PCA().fit(m).explained_variance_ratio_
    revisar("PCA, % explicado por la CP1", round(pct[0], 2), 57.87, 0.006)
    revisar("PCA, % explicado por la CP2", round(pct[1], 2), 25.89, 0.006)
    revisar("PCA, % acumulado CP1 + CP2", round(pct[0] + pct[1], 2), 83.76, 0.011)

# OE2: evaluación interna del HAC
mk = leer(D / "2_1/metricas_k.csv", index_col=0)
for k, sil in [(2, 0.48), (3, 0.51), (4, 0.46), (5, 0.36)]:
    revisar(f"Silueta K = {k}", None if mk is None else round(float(fila_k(mk, k)["silueta"]), 2), sil, 0.001)
for k, db in [(3, 0.71), (4, 0.78)]:
    revisar(f"Davies-Bouldin K = {k}", None if mk is None else round(float(fila_k(mk, k)["davies_bouldin"]), 2), db, 0.001)

# OE3: estabilidad en el tiempo
es = leer(D / "3_2/estabilidad.csv", index_col=0)
for k, ari in [(2, 0.86), (3, 0.84), (4, 0.79), (10, 0.55)]:
    revisar(f"ARI promedio K = {k}", None if es is None else round(float(fila_k(es, k)["ari_promedio"]), 2), ari, 0.001)
ca = leer(D / "2_3/cambios_por_celda.csv", index_col=0)
for k, pct_s in [(2, 1.2), (3, 2.4), (4, 5.9), (10, 29.7)]:
    revisar(f"% celdas sensibles K = {k}", None if ca is None else round(100 * float((ca[f"K{k}"] >= 5).mean()), 1), pct_s, 0.05)

# OE3: producto final
fi = leer(D / "3_3/fichas_zonas.csv")
revisar("Zonas en las fichas (K = 2 a 10)", None if fi is None else len(fi), 54)
gp = D / "3_3/zonas_climaticas_maule.gpkg"
if gp.exists():
    import pyogrio
    capas = sorted(c[0] for c in pyogrio.list_layers(gp))
    revisar("Capas del GeoPackage", capas, ["celdas", "cortes", "zonas"])
else:
    revisar("Capas del GeoPackage", None, ["celdas", "cortes", "zonas"])

ancho = max(len(r[1]) for r in resultados)
for estado, nombre, obt, esp in resultados:
    print(f"{estado:6} {nombre:<{ancho}}  obtenido: {obt}   esperado: {esp}")
fallas = [r for r in resultados if r[0] == "FALLA"]
faltan = [r for r in resultados if r[0] == "FALTA"]
print(f"\n{len(resultados) - len(fallas) - len(faltan)} de {len(resultados)} valores coinciden con la memoria"
      + (f", {len(faltan)} sin archivo" if faltan else "") + (f", {len(fallas)} NO coinciden" if fallas else "") + ".")
sys.exit(1 if fallas else 0)
