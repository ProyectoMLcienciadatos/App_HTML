# Exportacion Python de IPYNB/0416_PruebaUnica_Reserva.ipynb
# Las celdas Jupyter se conservan como bloques # %% para lectura en editor.
# Los cuadernos del repositorio se publican sin salidas (regla del proyecto); las salidas estan en HTMLS_NBs/
# Para uso en Databricks, configure el entorno, dbutils y las rutas de datos.

# %%
# Databricks/Jupyter magic (no Python standalone): %pip install "duckdb<2" lightgbm xgboost
dbutils.library.restartPython()

# %%
import os, json, glob, sys, time, datetime, hashlib, warnings, gc
import numpy as np, pandas as pd, duckdb, joblib
import lightgbm as lgb, xgboost as xgb, sklearn
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_absolute_error, average_precision_score
warnings.filterwarnings("ignore")   # E1: sin avisos que impriman rutas del espacio de trabajo

# MODULOS/ debe estar junto al cuaderno
from MODULOS.modelado_temporal import (cargar_festivos, tabla_exclusiones, agregar_historia2, construir_modelo, predecir,
    metricas, metricas_por_segmento, tabla_capacidad, alertas_por_capacidad, diferencia_capacidad_por_bloques,
    diferencia_por_bloques, mediana_por_grupo, puntaje_menor_margen, sha256_archivo, huella)

# %%
PATH_DATABRICKS  = "/Volumes/proyectogrado/source/source/"
CARPETA_V4       = f"{PATH_DATABRICKS}LOG_CONSOLIDADO/REVISION_2026_11/V4/"
CARPETA_MODELADO = f"{CARPETA_V4}MODELADO/"
CARPETA_PRUEBA   = f"{CARPETA_V4}PRUEBA/"           # base de la reserva (0330_BaseReservaV4) y salidas P4d_*
CARPETA_MODELOS  = f"{CARPETA_V4}MODELOS/"          # para 0420
RUTA_DECISION    = f"{CARPETA_V4}P4b_decision_v2.json"
RUTA_GOLD_PRUEBA = f"{CARPETA_PRUEBA}GOLD_V4_ENVIO.parquet"
RUTA_MARCA       = f"{CARPETA_PRUEBA}P4d_EJECUTADA.json"
RUTA_CALENDARIO  = f"{PATH_DATABRICKS}PARAMETRICAS/DIM.VW_TIEMPO_CALENDARIO_Y_FESTIVOS.parquet"
os.makedirs(CARPETA_MODELOS, exist_ok=True)

INICIO_PRUEBA     = pd.Timestamp("2026-09-01")
B_BOOTSTRAP       = 1000
MAX_FILAS_CUANTIL = 30_000      # igual que 0412 v2
EJECUTAR_PRUEBA   = True       # poner True UNA sola vez

# %%
assert EJECUTAR_PRUEBA, "EJECUTAR_PRUEBA = False: la prueba no se ejecuta"
assert os.path.exists(RUTA_DECISION), "No hay P4b_decision_v2.json: primero registrar la decisión (0416_Comparacion_Decision_2)"
assert not os.path.exists(RUTA_MARCA), "La prueba ya se ejecutó (P4d_EJECUTADA.json): no se repite"
DEC = json.load(open(RUTA_DECISION))
SHA_DECISION = hashlib.sha256(open(RUTA_DECISION, "rb").read()).hexdigest()
HUELLA_BASE = sha256_archivo(f"{CARPETA_MODELADO}base_modelado.parquet")
assert HUELLA_BASE == DEC["huella_base_modelado_sha256"], "La base de desarrollo no es la que se validó para la decisión"
CORTE_PRUEBA = pd.Timestamp(json.load(open(f"{CARPETA_PRUEBA}P3_manifiesto.json"))["parametros"]["CORTE_OBSERVACION"])
P99 = float(DEC["p99_t0_a_entrega_h"])
FIN_PRUEBA = CORTE_PRUEBA - pd.Timedelta(hours=P99)
SEMILLA, USAR_VARIABLES_CLIENTE = DEC["semilla"], DEC["usar_variables_cliente"]
CAT, NUM = DEC["variables_categoricas"], DEC["variables_numericas"]
print(f"Decisión registrada el {DEC['fecha_registro']} · SHA-256 {SHA_DECISION}")
print(f"Clasificación: {DEC['modelo_clf']} · regresión: {DEC['modelo_reg']} · k = {DEC['regla_alertas']['k_por_dia']} alertas/día")
print(f"Prueba: T0 desde {INICIO_PRUEBA} hasta {FIN_PRUEBA} (corte de la reserva {CORTE_PRUEBA} − {P99} h)")

# %%
dev = pd.read_parquet(f"{CARPETA_MODELADO}base_modelado.parquet")
CFG = json.load(open(f"{CARPETA_MODELADO}configuracion.json"))
TAREAS = [tuple(t) for t in CFG["TAREAS"]]
dev["_prueba"] = False
print(f"Desarrollo: {len(dev):,} guías · T0 de {dev.t0.min()} a {dev.t0.max()}")

# %%
festivos = cargar_festivos(RUTA_CALENDARIO)
todo = duckdb.sql(f"SELECT * FROM read_parquet('{RUTA_GOLD_PRUEBA}')").df()
for col in ["t0", "FECHA_ENVIO", "fecha_entrega", "t_etiqueta_reg", "t_etiqueta_clf"]:
    todo[col] = pd.to_datetime(todo[col])
todo["entrega_sin_hora"] = todo.fecha_entrega.notna() & (todo.fecha_entrega == todo.fecha_entrega.dt.normalize())
SLA_PRINCIPAL = ["SLA_UNICO"] if CFG["SOLO_SLA_UNICO"] else ["SLA_UNICO", "SLA_POR_REGLA"]
pasos = [("Base de la reserva",                 pd.Series(True, index=todo.index)),
         (f"SLA en {' o '.join(SLA_PRINCIPAL)}", todo.origen_sla.isin(SLA_PRINCIPAL)),
         ("Sin devolución ni siniestro",        ~todo.estado_desenlace.isin(["DEVUELTO", "SINIESTRADO"])),
         ("Entrega no anterior a la admisión (A2)", todo.estado_desenlace != "ENTREGA_ANTES_DE_ADMISION"),
         ("No vencido antes de T0",             ~todo.vencido_antes_de_t0.fillna(False).astype(bool)),
         ("Con etiqueta al corte (no abierta sin vencer)", todo.incumplimiento_sla.notna()),
         ("T0 desde el 01-09-2026",             todo.t0 >= INICIO_PRUEBA),
         (f"T0 al menos {P99} h antes del corte de la reserva (C1)", todo.t0 <= FIN_PRUEBA)]
exclusiones, mask = tabla_exclusiones(todo, pasos)
display(exclusiones)
exclusiones.to_csv(f"{CARPETA_PRUEBA}P4d_exclusiones.csv", index=False)
te = todo[mask].copy(); del todo; gc.collect()
s = te.entrega_sin_hora.astype(bool)                       # A1: siguen en clasificación, sin valor de horas
te.loc[s, ["h_ultima_milla", "t_etiqueta_reg"]] = np.nan
te.loc[te.h_ultima_milla < 0, ["h_ultima_milla", "t_etiqueta_reg"]] = np.nan
# Variables derivadas, igual que 0411 v2 (celda 19)
te["franja"] = pd.cut(te.t0.dt.hour, [-1, 5, 11, 17, 23], labels=["MADRUGADA", "MANANA", "TARDE", "NOCHE"]).astype(str)
te["dia_semana"] = te.t0.dt.dayofweek.astype(str)
te["zona_franja"] = te["categoria_zona"].astype(str) + "_" + te["franja"]
te["dia"] = te.t0.dt.date
te["es_festivo"] = te.t0.dt.normalize().isin(festivos).astype(int)
vol = te.LARGO_ENVIO * te.ANCHO_ENVIO * te.ALTO_ENVIO
te["volumen_declarado_cm3"] = vol.where(vol > 0)
if USAR_VARIABLES_CLIENTE:
    te["ID_CLIENTE"] = te["ID_CLIENTE"].astype(str)
for col in CAT: te[col] = te[col].astype(str)
te["_prueba"] = True
print(f"Prueba: {len(te):,} guías · T0 de {te.t0.min()} a {te.t0.max()} · entregas sin hora: {int(s.sum()):,}")

# %%
cols = sorted(set(dev.columns) & set(te.columns))
d = pd.concat([dev[cols], te[cols]], ignore_index=True); del dev; gc.collect()
H = agregar_historia2(d, str(INICIO_PRUEBA), USAR_VARIABLES_CLIENTE)
for k, v in H.items(): d[k] = v
faltan = set(CAT + NUM) - set(d.columns)
assert not faltan, f"Faltan variables en la prueba: {faltan}"
print("Variables completas. Guías en prueba con historia de su zona×franja:",
      f"{d.loc[d._prueba, 'n_hist'].gt(0).mean():.1%}")

# %%
PR, MODELOS_FINALES = [], {}
for tarea, y_col, t_et in TAREAS:
    tr = d.index[~d._prueba & d[y_col].notna() & (d.t0 < INICIO_PRUEBA) & (d[t_et] < INICIO_PRUEBA)]
    ix = d.index[d._prueba & d[y_col].notna()]
    Xtr, ytr, Xte, yte = d.loc[tr, CAT + NUM], d.loc[tr, y_col], d.loc[ix, CAT + NUM], d.loc[ix, y_col]
    base = pd.DataFrame({"tarea": tarea, "y": yte.values, "dia": d.loc[ix, "dia"].astype(str).values,
                         "mes": d.loc[ix, "t0"].dt.strftime("%Y-%m").values, "dia_semana": d.loc[ix, "t0"].dt.dayofweek.values,
                         "categoria_zona": d.loc[ix, "categoria_zona"].values, "franja": d.loc[ix, "franja"].values,
                         "fila": ix.values})
    t_ini = time.time()
    nombre = DEC[f"modelo_{tarea}"]
    m = construir_modelo(tarea, nombre, NUM, CAT, DEC[f"params_{tarea}"], SEMILLA).fit(Xtr, ytr)
    MODELOS_FINALES[tarea] = dict(modelo=m, nombre=nombre, tr=tr, ix=ix, y_col=y_col)
    PR.append(base.assign(modelo=nombre, pred=predecir(m, Xte, tarea)))
    if nombre != "Lineal":
        lin = construir_modelo(tarea, "Lineal", NUM, CAT, {}, SEMILLA).fit(Xtr, ytr)
        PR.append(base.assign(modelo="Lineal", pred=predecir(lin, Xte, tarea)))
    if tarea == "clf":
        PR.append(base.assign(modelo="Referencia", pred=np.full(len(ix), ytr.mean())))
        PR.append(base.assign(modelo="Referencia_tasa_historica", pred=d.loc[ix, "hist_inc_zona_franja"].fillna(ytr.mean()).values))
        PR.append(base.assign(modelo="Referencia_menor_margen", pred=puntaje_menor_margen(d.loc[ix, "margen_sla_en_t0_h"].values)))
    else:
        PR.append(base.assign(modelo="Referencia", pred=d.loc[ix, "hist_h_zona_franja"].fillna(ytr.mean()).values))
        PR.append(base.assign(modelo="Referencia_mediana",
                              pred=mediana_por_grupo(ytr.values, d.loc[tr, "zona_franja"].values, d.loc[ix, "zona_franja"].values)))
        sub = np.arange(len(Xtr))
        if len(sub) > MAX_FILAS_CUANTIL:
            sub = np.sort(np.random.default_rng(SEMILLA).choice(sub, MAX_FILAS_CUANTIL, replace=False))
        mq = construir_modelo("reg", "Lineal", NUM, CAT, {}, SEMILLA)
        mq.set_params(modelo=QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs")).fit(Xtr.iloc[sub], ytr.iloc[sub])
        PR.append(base.assign(modelo="Lineal_mediana", pred=predecir(mq, Xte, "reg")))
    print(f"{tarea}: entrenamiento {len(tr):,} · prueba {len(ix):,} · {nombre} ({time.time() - t_ini:.0f} s)")
PR = pd.concat(PR, ignore_index=True)

# %%
def tabla(pr, por):
    return pd.DataFrame([{**dict(zip(por, k)), **metricas(k[0], g.y, g.pred)} for k, g in pr.groupby(por, sort=False)])
general = tabla(PR, ["tarea", "modelo"]);       display(general.round(4))
por_mes = tabla(PR, ["tarea", "modelo", "mes"]); display(por_mes.round(4))
general.to_csv(f"{CARPETA_PRUEBA}P4d_metricas.csv", index=False)
por_mes.to_csv(f"{CARPETA_PRUEBA}P4d_metricas_por_mes.csv", index=False)

# %%
K = DEC["regla_alertas"]["k_por_dia"]; KS = DEC["regla_alertas"]["sensibilidad_k"]
pc = PR[PR.tarea == "clf"]
capacidad = pd.concat([tabla_capacidad(g.y.values, g.pred.values, g.dia.values, KS).assign(modelo=m)
                       for m, g in pc.groupby("modelo", sort=False)], ignore_index=True)
display(capacidad.round(3)); capacidad.to_csv(f"{CARPETA_PRUEBA}P4d_capacidad.csv", index=False)
elegido = DEC["modelo_clf"]
pa = pc[pc.modelo == elegido]
dif_cap = []
for otro in [o for o in ["Lineal", "Referencia_tasa_historica", "Referencia_menor_margen"] if o != elegido]:
    pb = pc[pc.modelo == otro]; assert (pa.fila.values == pb.fila.values).all()
    for k in KS:
        dif_cap.append({"comparacion": f"{elegido} - {otro}", "k_por_dia": k,
                        **diferencia_capacidad_por_bloques(pa.y.values, pa.pred.values, pb.pred.values, pa.dia.values, k, B_BOOTSTRAP, SEMILLA)})
dif_cap = pd.DataFrame(dif_cap); display(dif_cap.round(4)); dif_cap.to_csv(f"{CARPETA_PRUEBA}P4d_capacidad_diferencias.csv", index=False)

# %%
difs = []
pares = [("clf", DEC["modelo_clf"], o) for o in ["Lineal", "Referencia_tasa_historica", "Referencia_menor_margen"]] + \
        [("reg", DEC["modelo_reg"], o) for o in ["Lineal", "Referencia", "Lineal_mediana", "Referencia_mediana"]]
for tarea, a, b in [x for x in pares if x[1] != x[2]]:
    A, Bm = PR[(PR.tarea == tarea) & (PR.modelo == a)], PR[(PR.tarea == tarea) & (PR.modelo == b)]
    assert (A.fila.values == Bm.fila.values).all()
    met = average_precision_score if tarea == "clf" else mean_absolute_error
    difs.append({"tarea": tarea, "metrica": "AP" if tarea == "clf" else "MAE_h", "comparacion": f"H1 · {a} - {b} (prueba)",
                 **diferencia_por_bloques(A.y.values, A.pred.values, Bm.pred.values, A.dia.values, met, B=B_BOOTSTRAP, semilla=SEMILLA)})
difs = pd.DataFrame(difs)
difs["favorece_al_elegido"] = np.where(difs.metrica == "AP", difs.ic95_inf > 0, difs.ic95_sup < 0)
display(difs.round(4)); difs.to_csv(f"{CARPETA_PRUEBA}P4d_diferencias.csv", index=False)

# %%
seg = metricas_por_segmento(PR[PR.modelo.isin([DEC["modelo_clf"], DEC["modelo_reg"], "Lineal"])], ["categoria_zona", "franja"])
seg.to_csv(f"{CARPETA_PRUEBA}P4d_por_segmento.csv", index=False)
sab = pa.assign(alerta_k=alertas_por_capacidad(pa.pred.values, pa.dia.values, K))
tabla_dia = sab.groupby("dia_semana").agg(guias=("y", "size"), dias=("dia", "nunique"), prevalencia=("y", "mean"),
                                          p_media=("pred", "mean"), alertas_k=("alerta_k", "sum"), incumplimientos=("y", "sum"),
                                          detectados=("alerta_k", lambda a: int((a & (sab.loc[a.index, "y"] == 1)).sum())))
tabla_dia["exhaustividad_k"] = tabla_dia.detectados / tabla_dia.incumplimientos.replace(0, np.nan)
tabla_dia.index = tabla_dia.index.map(dict(enumerate(["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"])))
display(tabla_dia.round(3)); tabla_dia.to_csv(f"{CARPETA_PRUEBA}P4d_dia_semana.csv")

# %%
for tarea, t in MODELOS_FINALES.items():
    joblib.dump(t["modelo"], f"{CARPETA_MODELOS}modelo_final_{tarea}.joblib")
    X = d.loc[t["ix"], CAT + NUM].copy()
    p = PR[(PR.tarea == tarea) & (PR.modelo == t["nombre"])]
    X["y"], X["pred"] = p.y.values, p.pred.values
    X["dia"] = d.loc[t["ix"], "dia"].astype(str).values
    if "zona_urbana" in d: X["zona_urbana"] = d.loc[t["ix"], "zona_urbana"].values
    X.to_parquet(f"{CARPETA_MODELOS}prueba_{tarea}.parquet", index=False)
    s = d.loc[t["tr"], CAT + NUM].sample(min(50_000, len(t["tr"])), random_state=SEMILLA)
    s[t["y_col"]] = d.loc[s.index, t["y_col"]].values
    s.to_parquet(f"{CARPETA_MODELOS}muestra_entrenamiento_{tarea}.parquet", index=False)
print("Guardado en", CARPETA_MODELOS)

# %%
manifiesto = {"fecha_ejecucion": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-5))).isoformat(timespec="seconds"),
              "decision_fecha_registro": DEC["fecha_registro"], "decision_sha256": SHA_DECISION,
              "huella_base_modelado_sha256": HUELLA_BASE, "gold_reserva": huella(RUTA_GOLD_PRUEBA),
              "corte_reserva": str(CORTE_PRUEBA), "inicio_prueba": str(INICIO_PRUEBA), "fin_prueba": str(FIN_PRUEBA),
              "guias_prueba": {t: int(len(v["ix"])) for t, v in MODELOS_FINALES.items()},
              "guias_entrenamiento": {t: int(len(v["tr"])) for t, v in MODELOS_FINALES.items()},
              "versiones": {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "lightgbm": lgb.__version__,
                            "pandas": pd.__version__, "duckdb": duckdb.__version__},
              "exclusiones": exclusiones.to_dict("records"), "B_bootstrap": B_BOOTSTRAP,
              "salidas": sorted(os.path.basename(f) for f in glob.glob(f"{CARPETA_PRUEBA}P4d_*"))}
with open(f"{CARPETA_PRUEBA}P4d_manifiesto.json", "w") as f: json.dump(manifiesto, f, indent=2, default=str)
with open(RUTA_MARCA, "w") as f: json.dump({"ejecutada": manifiesto["fecha_ejecucion"], "decision_sha256": SHA_DECISION}, f, indent=2)
print("Prueba ejecutada y marcada:", manifiesto["fecha_ejecucion"])
