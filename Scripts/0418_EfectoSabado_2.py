# Exportacion Python de IPYNB/0418_EfectoSabado_2.ipynb
# Las celdas Jupyter se conservan como bloques # %% para lectura en editor.
# Los cuadernos del repositorio se publican sin salidas (regla del proyecto); las salidas estan en HTMLS_NBs/
# Para uso en Databricks, configure el entorno, dbutils y las rutas de datos.

# %%
# Databricks/Jupyter magic (no Python standalone): %pip install "duckdb<2" lightgbm xgboost
dbutils.library.restartPython()

# %%
import os, json, numpy as np, pandas as pd, duckdb
from MODULOS.modelado_temporal import alertas_por_capacidad
from sklearn.metrics import average_precision_score

PATH_DATABRICKS  = os.environ.get("PATH_DATABRICKS_0418", "/Volumes/proyectogrado/source/source/")
CARPETA_SALIDAS  = f"{PATH_DATABRICKS}LOG_CONSOLIDADO/REVISION_2026_11/V4/"
CARPETA_MODELADO = f"{CARPETA_SALIDAS}MODELADO/"
RUTA_GOLD_V3     = f"{CARPETA_SALIDAS}GOLD_V4_ENVIO.parquet"   # 0330 v4 (se conserva el nombre de la variable)
RUTA_CALENDARIO  = f"{PATH_DATABRICKS}PARAMETRICAS/DIM.VW_TIEMPO_CALENDARIO_Y_FESTIVOS.parquet"
RUTA_PRUEBA_SEG  = f"{CARPETA_SALIDAS}INTERPRETACION/05_alertas_por_segmento.csv"   # salida agregada de 0420_5 (prueba sep–oct)
CARPETA_SAB      = f"{CARPETA_SALIDAS}SABADO/"
os.makedirs(CARPETA_SAB, exist_ok=True)

COL_FECHA_CAL   = "DATE"
HABIL_PRINCIPAL = "UPPER(TRIM(TIPO_DIA)) = 'DIA HABIL' AND FECHA_FESTIVA IS NULL"          # igual que 0330 y 0340
SIN_SABADO      = HABIL_PRINCIPAL + f' AND dayofweek(CAST("{COL_FECHA_CAL}" AS DATE)) <> 6'  # DuckDB: 6 = sábado
CORTE_OBSERVACION = json.load(open(f"{CARPETA_SALIDAS}P3_manifiesto.json"))["parametros"]["CORTE_OBSERVACION"]   # corte real de la v4
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]   # pandas: 0 = lunes

try:
    display
except NameError:
    display = print

def guardar(nombre, df, index=False):
    df.to_csv(f"{CARPETA_SAB}P9_{nombre}.csv", index=index)
    display(df)
    return df

# %%
# Decisión v2 registrada en 0416_2 (solo se lee)
DEC = json.load(open(f"{CARPETA_SALIDAS}P4b_decision_v2.json"))
MODELO_CLF, K = DEC["modelo_clf"], int(DEC["regla_alertas"]["k_por_dia"])
print(f"Modelo de clasificación: {MODELO_CLF} · capacidad: {K} alertas por día · corte: {CORTE_OBSERVACION}")

# Predicciones de validación del modelo elegido (versión 'internas'), abril a agosto
pv = pd.read_parquet(f"{CARPETA_MODELADO}pred_val_{MODELO_CLF}.parquet", filters=[("version", "==", "internas"), ("tarea", "==", "clf")])
pv = pv[pv.modelo == MODELO_CLF].copy()
pv["dia"] = pd.to_datetime(pv["dia"])
pv["dia_semana"] = pv.dia.dt.dayofweek
pv["alerta"] = alertas_por_capacidad(pv.pred, pv.dia, K)   # las K de mayor riesgo de cada día
print(f"{len(pv):,} guías de validación · {pv.dia.nunique()} días · bloques {sorted(pv.bloque.astype(str).unique())}")

# %%
def por_dia_semana(c, periodo):
    n_dias = c.dia.nunique()
    filas = []
    for ds, g in c.groupby("dia_semana"):
        filas.append({"periodo": periodo, "dia_semana": DIAS[int(ds)], "guias": len(g), "dias_de_ese_tipo": g.dia.nunique(),
                      "tasa_real": g.y.mean(), "alertas": int(g.alerta.sum()),
                      "alertas_por_dia": g.alerta.sum() / n_dias,
                      "alertas_por_dia_propio": g.alerta.sum() / g.dia.nunique(),
                      "precision": g.loc[g.alerta, "y"].mean() if g.alerta.any() else np.nan,
                      "exhaustividad": g.loc[g.y == 1, "alerta"].mean() if (g.y == 1).any() else np.nan})
    t = pd.DataFrame(filas)
    t["pct_de_las_alertas"] = 100 * t.alertas / t.alertas.sum()
    t["pct_de_las_guias"] = 100 * t.guias / t.guias.sum()
    return t

a_val = por_dia_semana(pv, "validación abr–ago")
a_bloques = pd.concat([por_dia_semana(g, f"validación {b}") for b, g in pv.groupby(pv.bloque.astype(str))], ignore_index=True)
guardar("a_validacion_dia_semana", pd.concat([a_val, a_bloques], ignore_index=True).round(4))

# %%
# Comparación con la prueba sep–oct (tabla agregada que ya dejó 0420_5; no se recalcula nada de la prueba)
if os.path.exists(RUTA_PRUEBA_SEG):
    pr = pd.read_csv(RUTA_PRUEBA_SEG)
    pr = pr[pr.segmento == "dia_semana"].copy()
    pr["dia_semana"] = pr.valor.astype(int).map(dict(enumerate(DIAS)))
    pr["pct_de_las_alertas"] = 100 * pr.alertas_por_dia / pr.alertas_por_dia.sum()
    comp = a_val[["dia_semana", "tasa_real", "alertas_por_dia", "pct_de_las_alertas", "precision", "exhaustividad"]].merge(
        pr[["dia_semana", "tasa_real", "alertas_por_dia", "pct_de_las_alertas", "precision_alertas", "exhaustividad"]],
        on="dia_semana", how="outer", suffixes=("_validacion", "_prueba"))
    comp = comp.sort_values("dia_semana", key=lambda s: s.map({d: i for i, d in enumerate(DIAS)}))
    guardar("a_validacion_vs_prueba", comp.round(4))
else:
    print("No está 05_alertas_por_segmento.csv de 0420_5: se omite la comparación con la prueba.")

sab = a_val[a_val.dia_semana == "Sábado"].iloc[0]
lv = a_val[a_val.dia_semana.isin(DIAS[:5])]
print(f"Validación · sábado: incumplimiento {sab.tasa_real:.1%}, precisión {sab.precision:.2f}, exhaustividad {sab.exhaustividad:.2f} · "
      f"lunes a viernes: incumplimiento {np.average(lv.tasa_real, weights=lv.guias):.1%}, precisión {lv.precision.min():.2f}–{lv.precision.max():.2f}")

# %%
G   = f"read_parquet('{RUTA_GOLD_V3}')"
CAL = f"read_parquet('{RUTA_CALENDARIO}')"
con = duckdb.connect()
con.register("val", pv[["guia", "bloque", "dia_semana", "y", "pred", "alerta"]].assign(bloque=pv.bloque.astype(str)))

b = con.execute(f"""
    SELECT V.dia_semana, COUNT(*) AS guias,
           AVG(G.sla_dias) AS plazo_medio_dias,
           AVG((G.sla_dias = 1)::INT) AS pct_plazo_1_dia,
           MEDIAN(G.margen_sla_en_t0_h) AS margen_mediano_h,
           AVG((G.margen_sla_en_t0_h < 12)::INT) AS pct_margen_menor_12h,
           AVG((dayofweek(CAST(G.vencimiento_sla AS DATE)) = 6)::INT) AS pct_vence_en_sabado
    FROM val V JOIN {G} G USING (guia)
    GROUP BY 1 ORDER BY 1""").df()
b["dia_semana"] = b.dia_semana.astype(int).map(dict(enumerate(DIAS)))
guardar("b_plazo_margen_dia_semana", b.round(4))

# %%
def limite_variante(condicion_habil):
    # Límite (inicio del día siguiente al vencimiento) por guía de validación con la regla de 0340, para un calendario dado.
    return con.execute(f"""
    WITH C AS (SELECT CAST("{COL_FECHA_CAL}" AS DATE) AS fecha, bool_and(COALESCE({condicion_habil}, FALSE)) AS es_habil
               FROM {CAL} GROUP BY 1),
    HAB AS (SELECT fecha, es_habil, SUM(es_habil::INT) OVER (ORDER BY fecha) AS n_hab FROM C),
    HABIL AS (SELECT fecha, n_hab FROM HAB WHERE es_habil),
    POB AS (SELECT V.guia, G.FECHA_ENVIO AS ini, G.fecha_entrega, G.t0, CAST(G.sla_dias AS INT) AS d
            FROM val V JOIN {G} G USING (guia))
    SELECT P.guia, P.t0, P.fecha_entrega, CAST(HV.fecha AS TIMESTAMP) + INTERVAL 1 DAY AS lim
    FROM POB P
    LEFT JOIN HAB H0 ON H0.fecha = CAST(P.ini AS DATE)
    LEFT JOIN HABIL HV ON HV.n_hab = H0.n_hab + GREATEST(P.d, 0)
                          + CASE WHEN P.d <= 0 AND NOT H0.es_habil THEN 1 ELSE 0 END""").df()

def etiqueta(t):
    lim, fe = pd.to_datetime(t.lim), pd.to_datetime(t.fecha_entrega)
    y = np.where(lim.isna(), np.nan,
                 np.where(fe.notna(), (fe >= lim).astype(float),
                          np.where(lim <= pd.Timestamp(CORTE_OBSERVACION), 1.0, np.nan)))
    return pd.Series(y, index=t.index)

def horas(a, b):
    return (pd.to_datetime(a) - pd.to_datetime(b)) / pd.Timedelta(hours=1)

base = limite_variante(HABIL_PRINCIPAL).rename(columns={"lim": "lim_principal"})
alt  = limite_variante(SIN_SABADO)[["guia", "lim"]].rename(columns={"lim": "lim_sin_sabado"})
c = pv[["guia", "dia", "dia_semana", "y", "pred", "alerta"]].merge(base, on="guia").merge(alt, on="guia")
c["y_principal"]   = etiqueta(c.rename(columns={"lim_principal": "lim"}))
c["y_sin_sabado"]  = etiqueta(c.rename(columns={"lim_sin_sabado": "lim"}))
c["margen_sin_sabado_h"] = horas(c.lim_sin_sabado, c.t0)

control = pd.DataFrame([{"guias_validacion": len(pv), "guias_unidas": len(c),
                         "pct_coincide_regla_principal": 100 * (c.y_principal == c.y).mean(),
                         "pct_sin_vencimiento_sin_sabado": 100 * c.lim_sin_sabado.isna().mean()}])
guardar("c_control", control.round(3))
assert control.pct_coincide_regla_principal.iloc[0] > 99, "La regla reproducida no coincide con la etiqueta del modelado: revisar antes de leer C"

# %%
cc = c.dropna(subset=["y_sin_sabado"])
filas = []
for ds, g in cc.groupby("dia_semana"):
    al = g.alerta
    filas.append({"dia_semana": DIAS[int(ds)], "guias": len(g),
                  "incumplimiento_principal": g.y.mean(), "incumplimiento_sin_sabado": g.y_sin_sabado.mean(),
                  "guias_que_dejan_de_incumplir": int(((g.y == 1) & (g.y_sin_sabado == 0)).sum()),
                  "margen_mediano_principal_h": horas(g.lim_principal, g.t0).median(),
                  "margen_mediano_sin_sabado_h": g.margen_sin_sabado_h.median(),
                  "alertas": int(al.sum()),
                  "precision_principal": g.loc[al, "y"].mean() if al.any() else np.nan,
                  "precision_sin_sabado": g.loc[al, "y_sin_sabado"].mean() if al.any() else np.nan,
                  "AP_principal": average_precision_score(g.y, g.pred) if g.y.nunique() == 2 else np.nan,
                  "AP_sin_sabado": average_precision_score(g.y_sin_sabado, g.pred) if g.y_sin_sabado.nunique() == 2 else np.nan})
c_tab = pd.DataFrame(filas)
guardar("c_etiqueta_sin_sabado_dia_semana", c_tab.round(4))

lab = c_tab[c_tab.dia_semana.isin(DIAS[:5])]
prom_lv = np.average(lab.incumplimiento_sin_sabado, weights=lab.guias)
sab = c_tab.loc[c_tab.dia_semana == "Sábado", "incumplimiento_sin_sabado"]
prom_lv_principal = np.average(lab.incumplimiento_principal, weights=lab.guias)
sab_principal = c_tab.loc[c_tab.dia_semana == "Sábado", "incumplimiento_principal"]
dif_principal = 100 * (float(sab_principal.iloc[0]) - prom_lv_principal) if len(sab_principal) else np.nan
dif = 100 * (float(sab.iloc[0]) - prom_lv) if len(sab) else np.nan
lectura_c = ("el efecto sábado se explica por el supuesto del calendario" if dif <= 2 else
             "queda un efecto propio del sábado")
resumen_c = pd.DataFrame([{"incumplimiento_global_principal": cc.y.mean(), "incumplimiento_global_sin_sabado": cc.y_sin_sabado.mean(),
                           "sabado_sin_sabado": float(sab.iloc[0]) if len(sab) else np.nan, "lunes_a_viernes_sin_sabado": prom_lv,
                           "diferencia_puntos_regla_principal": dif_principal,
                           "diferencia_puntos_sin_sabado": dif, "lectura": lectura_c}])
guardar("c_resumen", resumen_c.round(4))
print(f"Sábado frente a lunes–viernes: {dif_principal:+.1f} puntos con la regla principal; {dif:+.1f} con el sábado no hábil → {lectura_c}")
