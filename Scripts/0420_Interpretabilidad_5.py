# Exportacion Python de IPYNB/0420_Interpretabilidad_5.ipynb
# Las celdas Jupyter se conservan como bloques # %% para lectura en editor.
# Los cuadernos del repositorio se publican sin salidas (regla del proyecto); las salidas estan en HTMLS_NBs/
# Para uso en Databricks, configure el entorno, dbutils y las rutas de datos.

# %%
# Si faltan librerías:
# %pip install shap lightgbm xgboost scikit-learn joblib

# %%
# Databricks/Jupyter magic (no Python standalone): %pip install "duckdb<2" lightgbm xgboost shap
dbutils.library.restartPython()

# %%
import os, json, numpy as np, pandas as pd, joblib, matplotlib.pyplot as plt, shap
from sklearn.inspection import permutation_importance

# MODULOS/ debe estar junto al cuaderno, como en 0100 (MODULOS/conexion_sql.py)
from MODULOS.interpretabilidad import (shap_modelo, agregar_por_variable, estabilidad_importancias, resumen_shap_tarea,
                                       efectos_por_categoria, alertas_por_segmento, barras_horizontales)
from MODULOS.modelado_temporal import alertas_por_capacidad

# %%
PATH_DATABRICKS = "/Volumes/proyectogrado/source/source/"
CARPETA_SALIDAS = f"{PATH_DATABRICKS}LOG_CONSOLIDADO/REVISION_2026_11/V4/"
CARPETA_MODELOS = f"{CARPETA_SALIDAS}MODELOS/"
CARPETA_INT     = f"{CARPETA_SALIDAS}INTERPRETACION/"
os.makedirs(CARPETA_INT, exist_ok=True)
SEMILLA = 42
N_SHAP = 2000            # filas de prueba para SHAP (Random Forest es lento: bajar a 1000 si tarda)
N_PERMUTACION = 20_000   # filas de prueba para la importancia por permutación
TOP = 15                 # variables que se muestran en los gráficos
assert os.path.exists(f"{CARPETA_SALIDAS}PRUEBA/P4d_EJECUTADA.json"), "Primero debe haberse ejecutado 0416_PruebaUnica_Reserva"

# %%
# Decisión registrada (v2): modelos, regla de alertas y variables
DEC = json.load(open(f"{CARPETA_SALIDAS}P4b_decision_v2.json"))
CAT, NUM = DEC["variables_categoricas"], DEC["variables_numericas"]
K = DEC["regla_alertas"]["k_por_dia"]; KS = DEC["regla_alertas"]["sensibilidad_k"]
print(json.dumps({k: DEC[k] for k in ["modelo_clf", "modelo_reg", "version", "calibracion", "regla_alertas"]}, indent=1, ensure_ascii=False))

# %%
imp = pd.read_csv(f"{CARPETA_SALIDAS}P4b_importancia_pliegues.csv")
filas = []
for (tarea, modelo), g in imp.groupby(["tarea", "modelo"]):
    piv, resumen = estabilidad_importancias(g)
    filas.append({"tarea": tarea, "modelo": modelo, **resumen})
    piv.assign(media=piv.mean(axis=1)).sort_values("media", ascending=False).round(5) \
       .to_csv(f"{CARPETA_INT}01_permutacion_validacion_{tarea}_{modelo}.csv")

# %%
estabilidad = pd.DataFrame(filas); display(estabilidad)
estabilidad.to_csv(f"{CARPETA_INT}01_estabilidad_importancias.csv", index=False)

# %%
modelos, datos = {}, {}
for tarea in ["clf", "reg"]:
    modelos[tarea] = joblib.load(f"{CARPETA_MODELOS}modelo_final_{tarea}.joblib")
    datos[tarea] = pd.read_parquet(f"{CARPETA_MODELOS}prueba_{tarea}.parquet")
    print(f"{tarea}: {DEC['modelo_' + tarea]} · {len(datos[tarea]):,} guías de prueba")
    datos[tarea]["y"] = datos[tarea]["y"].astype(float)

# %%
perm = []
for tarea, scoring in [("clf", "average_precision"), ("reg", "neg_mean_absolute_error")]:
    d = datos[tarea].sample(min(N_PERMUTACION, len(datos[tarea])), random_state=SEMILLA)
    r = permutation_importance(modelos[tarea], d[CAT + NUM], d["y"], n_repeats=5, random_state=SEMILLA, scoring=scoring, n_jobs=1)
    t = pd.DataFrame({"tarea": tarea, "variable": CAT + NUM, "importancia": r.importances_mean, "desv": r.importances_std}) \
          .sort_values("importancia", ascending=False)
    perm.append(t)
perm = pd.concat(perm); perm.to_csv(f"{CARPETA_INT}02_permutacion_prueba.csv", index=False)
display(perm.groupby("tarea").head(10).round(4))

# %%
for tarea in ["clf", "reg"]:
    tt = perm[perm.tarea == tarea].head(TOP)[::-1]
    medida = "pérdida de AP" if tarea == "clf" else "aumento del MAE (h)"
    barras_horizontales(tt.variable, tt.importancia, f"Permutación en prueba · {DEC['modelo_' + tarea]} · {medida}",
                        f"{CARPETA_INT}02_permutacion_prueba_{tarea}.png", error=tt.desv)

# %%
SHAP, SHAP_COLUMNAS = {}, {}
for tarea in ["clf", "reg"]:
    d = datos[tarea].sample(min(N_SHAP, len(datos[tarea])), random_state=SEMILLA)
    fondo = pd.read_parquet(f"{CARPETA_MODELOS}muestra_entrenamiento_{tarea}.parquet").sample(500, random_state=SEMILLA)
    sv, nombres, Xt = shap_modelo(modelos[tarea], d[CAT + NUM], fondo[CAT + NUM], tarea)
    agg = agregar_por_variable(sv, nombres, CAT); agg.index = d.index
    SHAP[tarea] = (d, agg)                      # por variable original
    SHAP_COLUMNAS[tarea] = (sv, nombres, Xt)    # por columna transformada

# %%
resumen_shap = pd.concat([resumen_shap_tarea(tarea, *SHAP[tarea], NUM) for tarea in ["clf", "reg"]])
resumen_shap.to_csv(f"{CARPETA_INT}03_shap_por_variable.csv", index=False)
display(resumen_shap.groupby("tarea").head(10).round(4))

# %%
for tarea in ["clf", "reg"]:
    tt = resumen_shap[resumen_shap.tarea == tarea].head(TOP)[::-1]
    colores = np.where(tt.direccion_spearman > 0, "#E45756", np.where(tt.direccion_spearman < 0, "#4C78A8", "#999"))
    barras_horizontales(tt.variable, tt.media_abs_shap,
                        f"SHAP medio absoluto · {DEC['modelo_' + tarea]} ({tarea})\nrojo: aumenta con la variable · azul: disminuye · gris: categórica",
                        f"{CARPETA_INT}03_shap_barras_{tarea}.png", color=colores)

# %%
for tarea in ["clf", "reg"]:
    sv, nombres, Xt = SHAP_COLUMNAS[tarea]
    plt.figure(); shap.summary_plot(sv, Xt, feature_names=nombres, max_display=TOP, show=False)
    plt.title(f"SHAP por columna transformada ({tarea})"); plt.tight_layout()
    plt.savefig(f"{CARPETA_INT}03_shap_resumen_{tarea}.png", dpi=130, bbox_inches="tight"); plt.show()

# %%
for tarea in ["clf", "reg"]:
    d, agg = SHAP[tarea]
    top_num = [v for v in resumen_shap[resumen_shap.tarea == tarea].variable if v in NUM][:3]
    fig, axs = plt.subplots(1, len(top_num), figsize=(5 * len(top_num), 3.6), squeeze=False)
    for ax, v in zip(axs[0], top_num):
        ax.scatter(d[v], agg[v], s=4, alpha=0.4, color="#4C78A8"); ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel(v); ax.set_ylabel("SHAP")
    fig.suptitle(f"Dependencia SHAP · {tarea}"); plt.tight_layout()
    fig.savefig(f"{CARPETA_INT}04_dependencia_{tarea}.png", dpi=130); plt.show()

# %%
filas = []
for tarea in ["clf", "reg"]:
    filas += efectos_por_categoria(tarea, *SHAP[tarea], CAT)
efectos_cat = pd.DataFrame(filas).sort_values(["tarea", "variable", "shap_medio"])
efectos_cat.to_csv(f"{CARPETA_INT}04_shap_por_categoria.csv", index=False)
display(efectos_cat.round(4).head(30))

# %%
c = datos["clf"].copy()
c["mes"] = pd.to_datetime(c.dia).dt.strftime("%Y-%m")
dias = c.dia.nunique()
filas = []
for k in KS:
    a = alertas_por_capacidad(c.pred, c.dia, k)
    filas.append({"k_por_dia": k, "regla_registrada": k == K, "dias": dias, "alertas_por_dia_media": a.sum() / dias,
                  "precision": c.y[a].mean(), "exhaustividad": a[c.y == 1].mean(),
                  "incumplimientos_por_dia": c.y.sum() / dias,
                  "incumplimientos_no_alertados_por_dia": ((c.y == 1) & ~a).sum() / dias})
carga = pd.DataFrame(filas); display(carga.round(3)); carga.to_csv(f"{CARPETA_INT}05_carga_alertas.csv", index=False)
c["alerta"] = alertas_por_capacidad(c.pred, c.dia, K)      # regla registrada para el resto de la sección

# %%
seg = pd.concat([alertas_por_segmento(c, col, dias) for col in ["categoria_zona", "franja", "dia_semana", "regional_origen", "mes"]])
display(seg.round(3)); seg.to_csv(f"{CARPETA_INT}05_alertas_por_segmento.csv", index=False)

# %%
d, agg = SHAP["clf"]
alertadas = c.loc[d.index, "alerta"].to_numpy()
if alertadas.any():
    motivo = agg[alertadas].idxmax(axis=1)
    motivos = motivo.value_counts(normalize=True).rename("proporcion_de_alertas").to_frame()
    motivos["n"] = motivo.value_counts()
    display(motivos.round(3)); motivos.to_csv(f"{CARPETA_INT}06_motivos_alertas.csv")
else:
    print("Ninguna guía de la muestra SHAP quedó alertada.")

# %%
r = datos["reg"].copy(); r["error_abs"] = (r.y - r.pred).abs(); r["subestima"] = r.y > r.pred
banda = r.groupby(["categoria_zona", "franja"]).agg(guias=("y", "size"), horas_reales_mediana=("y", "median"),
          MAE_h=("error_abs", "mean"), P80_error_h=("error_abs", lambda s: s.quantile(0.8)),
          P90_error_h=("error_abs", lambda s: s.quantile(0.9)), pct_subestima=("subestima", "mean"))
banda = banda[banda.guias >= 30]
display(banda.round(2)); banda.to_csv(f"{CARPETA_INT}07_banda_error_tiempo.csv")
