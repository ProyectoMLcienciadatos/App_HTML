# Exportacion Python de IPYNB/0440_MoranResiduos_2.ipynb
# Las celdas Jupyter se conservan como bloques # %% para lectura en editor.
# Los cuadernos del repositorio se publican sin salidas (regla del proyecto); las salidas estan en HTMLS_NBs/
# Para uso en Databricks, configure el entorno, dbutils y las rutas de datos.

# %%
# Databricks/Jupyter magic (no Python standalone): %pip install "duckdb<2" scikit-learn

# %%
# CONFIGURACIÓN
import os, json, numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
PATH_DATABRICKS  = "/Volumes/proyectogrado/source/source/"
CARPETA_V4       = f"{PATH_DATABRICKS}LOG_CONSOLIDADO/REVISION_2026_11/V4/"
CARPETA_MODELADO = f"{CARPETA_V4}MODELADO/"
CARPETA_MODELOS  = f"{CARPETA_V4}MODELOS/"                                    # 0416_PruebaUnica_Reserva (sección 8)
RUTA_DECISION    = f"{CARPETA_V4}P4b_decision_v2.json"
RUTA_BASE        = f"{CARPETA_MODELADO}base_modelado.parquet"                  # 0411 v2
CARPETA_ESPACIAL = f"{CARPETA_V4}ESPACIAL/"
os.makedirs(CARPETA_ESPACIAL, exist_ok=True)

def ubicar(nombre):
    """Busca el archivo en V4/ESPACIAL/ y, si no está, en entrega/ junto al cuaderno."""
    for r in [f"{CARPETA_ESPACIAL}{nombre}", os.path.join("entrega", nombre)]:
        if os.path.exists(r): return r
    raise FileNotFoundError(f"Falta {nombre}: subir la carpeta entrega/ junto al cuaderno o copiarlo a {CARPETA_ESPACIAL}")
RUTA_ZONAS   = ubicar("zona_localidad_v2.csv")       # 0430, tabla versionada del 03-11
RUTA_VEC_UPZ = ubicar("vecindad_upz_reina.csv")      # 0430, contigüidad tipo reina entre UPZ

MIN_GUIAS     = 30        # mínimo de guías de una zona en el mes para entrar al cálculo
K_PRINCIPAL   = 5
K_SENSIBLE    = 10
PERMUTACIONES = 999
SEMILLA       = 42
ALFA          = 0.05
try:
    display
except NameError:
    display = print

# %%
# 1. Residuos de validación por guía, con su zona
dec = json.load(open(RUTA_DECISION))
VERSION = dec["version"]
MODELOS = {t: list(dict.fromkeys([dec[f"modelo_{t}"], "Lineal"])) for t in ["clf", "reg"]}
print("Modelos evaluados:", MODELOS, "· versión", VERSION)
COLS = ["version", "tarea", "bloque", "guia", "y", "modelo", "pred"]
partes = []
for nombre in sorted({m for ms in MODELOS.values() for m in ms}):
    p = pd.read_parquet(f"{CARPETA_MODELADO}pred_val_{nombre}.parquet", columns=COLS, filters=[("version", "==", VERSION)])
    partes.append(p[[m in MODELOS[t] for t, m in zip(p.tarea, p.modelo)]])
pred = pd.concat(partes, ignore_index=True); del partes
pred["y"], pred["pred"] = pred.y.astype(float), pred.pred.astype(float)
base = pd.read_parquet(RUTA_BASE, columns=["guia", "zona_urbana"]).drop_duplicates("guia")
res = pred.merge(base, on="guia", how="left"); del pred
assert res.zona_urbana.notna().mean() > 0.95, "Muchas predicciones sin zona: revisar que 0411 y 0412–0415 sean de la misma corrida"
res["residuo"] = res.y - res.pred                      # reg: horas reales − predichas; clf: 1/0 − probabilidad
res["mes"] = pd.to_datetime(res.bloque).dt.strftime("%Y-%m")
print(res.groupby(["tarea", "modelo", "mes"]).size().unstack())

# %%
# 2. Promedio por zona×mes y ubicación de la zona (0430)
zonas = pd.read_csv(RUTA_ZONAS)[["zona_urbana", "lon", "lat", "upz", "estado"]]
agg = (res.groupby(["tarea", "modelo", "mes", "zona_urbana"])
          .agg(guias=("residuo", "size"), residuo_medio=("residuo", "mean"), y_medio=("y", "mean")).reset_index()
          .merge(zonas, on="zona_urbana", how="left"))
cob = (agg.assign(ubicada=agg.lon.notna(), suficiente=agg.guias >= MIN_GUIAS)
          .groupby(["tarea", "modelo", "mes", "ubicada", "suficiente"]).agg(zonas=("guias", "size"), guias=("guias", "sum")).reset_index())
cob.to_csv(f"{CARPETA_ESPACIAL}P8_cobertura_moran.csv", index=False)
display(cob[(cob.tarea == "reg") & (cob.modelo == dec["modelo_reg"])])

# %%
# 3. I de Moran con prueba de permutación
def w_knn(xy_m, k):
    '''Matriz kNN estandarizada por filas (densa; cientos de zonas). Zonas con el mismo punto quedan vecinas a 0 m.'''
    n = len(xy_m); k = min(k, n - 1)
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(xy_m).kneighbors(xy_m)
    W = np.zeros((n, n))
    for i, fila in enumerate(idx):
        vecinos = [j for j in fila if j != i][:k]
        W[i, vecinos] = 1.0 / k
    return W

def w_contiguidad(unidades, pares):
    '''Matriz de contigüidad estandarizada por filas a partir de pares (a, b). Unidades sin vecinos quedan en cero.'''
    pos = {u: i for i, u in enumerate(unidades)}
    W = np.zeros((len(unidades), len(unidades)))
    for a, b in pares:
        if a in pos and b in pos:
            W[pos[a], pos[b]] = W[pos[b], pos[a]] = 1.0
    s = W.sum(1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W), where=s > 0)

def moran(x, W, permutaciones=PERMUTACIONES, semilla=SEMILLA):
    z = np.asarray(x, float) - np.mean(x)
    S0 = W.sum()
    I = len(z) / S0 * (z @ W @ z) / (z @ z)
    rng = np.random.default_rng(semilla)
    sim = np.array([(lambda p: len(p) / S0 * (p @ W @ p) / (p @ p))(rng.permutation(z)) for _ in range(permutaciones)])
    p = (1 + np.sum(sim >= I)) / (permutaciones + 1)            # una cola: autocorrelación positiva
    return {"I": I, "E_I": -1 / (len(z) - 1), "p_permutacion": p, "z_sim": (I - sim.mean()) / sim.std()}

def a_metros(lon, lat):
    '''Proyección equirrectangular local (Bogotá): suficiente para vecinos más cercanos.'''
    return np.c_[np.radians(lon) * 6371000 * np.cos(np.radians(4.65)), np.radians(lat) * 6371000]

# %%
# 4. Moran por mes, tarea y modelo: W1 (k=5) y W2 (k=10) entre zonas
filas = []
for (tarea, modelo, mes), g in agg.groupby(["tarea", "modelo", "mes"]):
    g = g[(g.guias >= MIN_GUIAS) & g.lon.notna()].reset_index(drop=True)
    if len(g) < 20: continue
    xy = a_metros(g.lon.values, g.lat.values)
    for nombre_w, k in [("W1 zonas kNN k=5", K_PRINCIPAL), ("W2 zonas kNN k=10", K_SENSIBLE)]:
        filas.append({"tarea": tarea, "modelo": modelo, "mes": mes, "matriz": nombre_w, "unidades": len(g),
                      "guias": int(g.guias.sum()), **moran(g.residuo_medio.values, w_knn(xy, k))})
moran_zonas = pd.DataFrame(filas)

# %%
# 5. Sensibilidad W3: residuos por UPZ×mes con contigüidad tipo reina
filas = []
if os.path.exists(RUTA_VEC_UPZ):
    pares = pd.read_csv(RUTA_VEC_UPZ).itertuples(index=False, name=None)
    pares = list(pares)
    res_u = res.merge(zonas[["zona_urbana", "upz"]], on="zona_urbana", how="left").dropna(subset=["upz"])
    for (tarea, modelo, mes), g in res_u.groupby(["tarea", "modelo", "mes"]):
        u = g.groupby("upz").agg(guias=("residuo", "size"), residuo_medio=("residuo", "mean")).reset_index()
        u = u[u.guias >= MIN_GUIAS].reset_index(drop=True)
        if len(u) < 20: continue
        W = w_contiguidad(list(u.upz), pares)
        con_vecinos = W.sum(1) > 0
        u, W = u[con_vecinos].reset_index(drop=True), w_contiguidad(list(u.upz[con_vecinos]), pares)
        filas.append({"tarea": tarea, "modelo": modelo, "mes": mes, "matriz": "W3 UPZ reina", "unidades": len(u),
                      "guias": int(u.guias.sum()), **moran(u.residuo_medio.values, W)})
else:
    print("Sin P7_vecindad_upz.csv: se omite W3")
moran_tabla = pd.concat([moran_zonas, pd.DataFrame(filas)], ignore_index=True).round(4)
moran_tabla.to_csv(f"{CARPETA_ESPACIAL}P8_moran_residuos_validacion.csv", index=False)
display(moran_tabla)

# %%
# 6. Referencia: Moran del OBJETIVO (no del residuo) por zona×mes con W1
#    Si el objetivo tiene dependencia y el residuo no, el modelo ya la absorbe (zona×franja, historia).
filas = []
for (tarea, mes), g in agg[agg.modelo == "Lineal"].groupby(["tarea", "mes"]):
    g = g[(g.guias >= MIN_GUIAS) & g.lon.notna()].reset_index(drop=True)
    if len(g) < 20: continue
    filas.append({"tarea": tarea, "mes": mes, "matriz": "W1 zonas kNN k=5", "unidades": len(g),
                  **moran(g.y_medio.values, w_knn(a_metros(g.lon.values, g.lat.values), K_PRINCIPAL))})
moran_y = pd.DataFrame(filas).round(4)
moran_y.to_csv(f"{CARPETA_ESPACIAL}P8_moran_objetivo.csv", index=False)
display(moran_y)

# %%
# 7. Lectura con la regla fijada (mayoría de los meses de validación)
for tarea in ["reg", "clf"]:
    elegido = dec[f"modelo_{tarea}"]
    t = moran_tabla[(moran_tabla.tarea == tarea) & (moran_tabla.modelo == elegido) & (moran_tabla.matriz == "W1 zonas kNN k=5")]
    n_meses = t.mes.nunique(); meses_sig = int(((t.I > 0) & (t.p_permutacion < ALFA)).sum())
    veredicto = ("HAY dependencia espacial en los residuos: proponer rezago W·X de la historia y errores agrupados por zona"
                 if meses_sig > n_meses / 2 else "Sin dependencia espacial detectable en los residuos: se sostiene la independencia condicional")
    print(f"{tarea} · {elegido}: I por mes = {list(t.I.round(3))}, p = {list(t.p_permutacion.round(3))} → {meses_sig}/{n_meses} meses significativos")
    print("   ", veredicto)

# %%
filas = []
for tarea in ["clf", "reg"]:
    ruta = f"{CARPETA_MODELOS}prueba_{tarea}.parquet"
    if not os.path.exists(ruta): print("Sin", ruta); continue
    p = pd.read_parquet(ruta, columns=["y", "pred", "dia", "zona_urbana"])
    p["residuo"] = p.y.astype(float) - p.pred.astype(float); p["mes"] = pd.to_datetime(p.dia).dt.strftime("%Y-%m")
    a = (p.groupby(["mes", "zona_urbana"]).agg(guias=("residuo", "size"), residuo_medio=("residuo", "mean")).reset_index()
          .merge(zonas, on="zona_urbana", how="left"))
    for mes, g in a.groupby("mes"):
        g = g[(g.guias >= MIN_GUIAS) & g.lon.notna()].reset_index(drop=True)
        if len(g) < 20: continue
        xy = a_metros(g.lon.values, g.lat.values)
        for nombre_w, k in [("W1 zonas kNN k=5", K_PRINCIPAL), ("W2 zonas kNN k=10", K_SENSIBLE)]:
            filas.append({"tarea": tarea, "modelo": dec[f"modelo_{tarea}"], "mes": mes, "matriz": nombre_w, "unidades": len(g),
                          "guias": int(g.guias.sum()), "pct_guias_mes": round(100 * g.guias.sum() / (p.mes == mes).sum(), 1),
                          **moran(g.residuo_medio.values, w_knn(xy, k))})
moran_prueba = pd.DataFrame(filas).round(4)
moran_prueba.to_csv(f"{CARPETA_ESPACIAL}P8_moran_residuos_prueba.csv", index=False)
display(moran_prueba)
