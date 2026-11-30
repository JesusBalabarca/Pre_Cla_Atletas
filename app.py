import io

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from stacking_core import (ACCEPTANCE, BASE_MODEL_NAMES, DIMENSIONS, FEATURES, STACK_NAME,
                           available_dimensions, clean_dataframe, compute_learning_curve, generate_demo_data,
                           predict_athlete, template_dataframe, train_dimension)

st.set_page_config(page_title="Stacking · Rendimiento físico", page_icon="🏃", layout="wide")
st.title("Modelo híbrido de Machine Learning (Stacking)")
st.caption("Predicción y clasificación del rendimiento físico en atletas utilizando indicadores morfológicos")

ss = st.session_state
ss.setdefault("df", None)
ss.setdefault("source", None)
ss.setdefault("clean_report", None)
ss.setdefault("results", {})


def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")


# =============================================================================== barra lateral
with st.sidebar:
    st.header("1. Datos")
    source = st.radio("Origen de los datos", ["Subir archivo (CSV / Excel)", "Datos sintéticos de demostración"])
    st.download_button("Descargar plantilla CSV", to_csv_bytes(template_dataframe()), "plantilla_atletas.csv",
                       "text/csv", help="Columnas esperadas. Puedes agregar más; las desconocidas se ignoran.")

    new_df, new_source = None, None
    if source.startswith("Subir"):
        up = st.file_uploader("Archivo con los datos de los atletas", type=["csv", "xlsx"])
        if up is not None:
            try:
                new_df = pd.read_csv(up) if up.name.lower().endswith(".csv") else pd.read_excel(up)
                new_source = f"archivo:{up.name}:{up.size}"
            except Exception as e:
                st.error(f"No se pudo leer el archivo: {e}")
    else:
        new_df, new_source = generate_demo_data(), "demo"
        st.warning("Datos **sintéticos**: sirven solo para probar la app. No uses estos resultados en la tesis.")

    if new_df is not None and new_source != ss.source:
        ss.df, ss.clean_report = clean_dataframe(new_df)
        ss.source, ss.results = new_source, {}
    elif new_df is None and ss.source is not None and source.startswith("Subir"):
        ss.df, ss.source, ss.clean_report, ss.results = None, None, None, {}

    df = ss.df
    st.header("2. Configuración")
    if df is not None:
        dims = available_dimensions(df)
        feat_options = [f for f in FEATURES if f in df.columns]
        features = st.multiselect("Indicadores morfológicos", feat_options, default=feat_options,
                                  format_func=lambda f: FEATURES[f])
        k_features = st.slider("Selección de variables (k mejores)", 1, max(len(features), 1),
                               max(len(features), 1), disabled=len(features) < 2,
                               help="SelectKBest con información mutua; se ajusta solo con los datos de entrenamiento.")
        model_names = st.multiselect("Modelos base del stacking", BASE_MODEL_NAMES, default=BASE_MODEL_NAMES)
        n_levels = st.radio("Niveles de rendimiento", [3, 2], format_func=lambda n: "3 (Bajo / Medio / Alto)" if n == 3 else "2 (Bajo / Alto)",
                            horizontal=True)
        test_size = st.slider("Proporción para test", 0.10, 0.40, 0.20, 0.05)
        cv = st.slider("Folds de validación cruzada (stacking)", 3, 10, 5)
        seed = st.number_input("Semilla aleatoria", 0, 9999, 66)
        dim_sel = st.selectbox("Dimensión a entrenar", dims) if dims else None
        run_one = st.button("Entrenar dimensión seleccionada", type="primary", disabled=dim_sel is None)
        run_all = st.button("Entrenar las dimensiones disponibles", disabled=not dims)
    else:
        st.info("Sube un archivo o usa los datos de demostración.")
        run_one = run_all = False

df = ss.df

# =============================================================================== entrenamiento
def train_many(dim_list):
    bar = st.progress(0.0, text="Entrenando…")
    for i, d in enumerate(dim_list):
        bar.progress(i / len(dim_list), text=f"Entrenando {d} ({i + 1}/{len(dim_list)})…")
        try:
            ss.results[d] = train_dimension(df, d, features, k_features, n_levels, test_size, cv,
                                            model_names, int(seed))
        except ValueError as e:
            st.error(f"{d}: {e}")
    bar.empty()


if df is not None and (run_one or run_all):
    if len(features) < 1:
        st.error("Selecciona al menos un indicador morfológico.")
    else:
        train_many([dim_sel] if run_one else dims)

# =============================================================================== pestañas
tab_data, tab_res, tab_pred, tab_info = st.tabs(["Datos", "Resultados", "Predecir atleta", "Cómo funciona"])

with tab_data:
    if df is None:
        st.info("Aún no hay datos cargados.")
    else:
        rep = ss.clean_report
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Atletas (filas)", rep["filas_finales"])
        c2.metric("Duplicados eliminados", rep["duplicados_eliminados"])
        c3.metric("Filas vacías eliminadas", rep["filas_vacias_eliminadas"])
        c4.metric("Columnas con faltantes", len(rep["valores_faltantes"]))
        if rep["imc_calculado"]:
            st.caption("El IMC no venía en el archivo y se calculó con peso y talla.")
        if rep["valores_faltantes"]:
            st.caption(f"Faltantes: {rep['valores_faltantes']}. Se imputan con la mediana (solo con datos de train).")
        st.dataframe(df, width="stretch", height=300)
        st.subheader("Estadísticos descriptivos")
        num_cols = [c for c in list(FEATURES) + [d["col"] for d in DIMENSIONS.values()] if c in df.columns]
        st.dataframe(df[num_cols].describe().T.round(2), width="stretch")

with tab_res:
    res = ss.results
    if not res:
        st.info("Entrena una dimensión desde la barra lateral para ver los resultados.")
    else:
        # ---- resumen de dimensiones
        st.subheader("Resumen del stacking por dimensión")
        rows = []
        for d, r in res.items():
            m = r["metrics"]
            stack = m[m["Modelo"] == STACK_NAME].iloc[0]
            base = m[m["Modelo"] != STACK_NAME]
            best = base.loc[base["F1-Score"].idxmax()]
            rows.append({"Dimensión": d, "Accuracy": stack["Accuracy"], "Precision": stack["Precision"],
                         "Recall": stack["Recall"], "F1-Score": stack["F1-Score"], "ROC-AUC": stack["ROC-AUC"],
                         "Mejor modelo individual": f'{best["Modelo"]} (F1 {best["F1-Score"]:.3f})',
                         "Δ F1 vs mejor individual": stack["F1-Score"] - best["F1-Score"]})
        summ = pd.DataFrame(rows)
        st.dataframe(summ.style.format({c: "{:.3f}" for c in ACCEPTANCE}
                                       | {"Δ F1 vs mejor individual": "{:+.3f}"}), width="stretch", hide_index=True)
        st.caption("Criterios de aceptación: " + " · ".join(f"{k} > {v:.2f}" for k, v in ACCEPTANCE.items())
                   + ". Precision, recall, F1 y ROC-AUC son macro-promedio de las clases.")

        # ---- detalle de una dimensión
        st.divider()
        d = st.selectbox("Ver detalle de", list(res.keys()))
        r = res[d]
        st.write(f"**Objetivo:** {r['target_desc']}  ·  **Train:** {r['n_train']} atletas  ·  **Test:** {r['n_test']} atletas  ·  "
                 f"**Tiempo:** {r['seconds']:.0f} s")
        st.write("**Variables seleccionadas:** " + ", ".join(FEATURES[f] for f in r["selected_features"]))

        stack_row = r["metrics"][r["metrics"]["Modelo"] == STACK_NAME].iloc[0]
        cols = st.columns(len(ACCEPTANCE))
        for col, k in zip(cols, ACCEPTANCE):
            ok = stack_row[k] > ACCEPTANCE[k]
            col.metric(k, f"{stack_row[k]:.3f}", "cumple" if ok else "no cumple",
                       delta_color="normal" if ok else "inverse")

        left, right = st.columns([3, 2])
        with left:
            mt = r["metrics"]
            st.dataframe(mt.style.format({c: "{:.3f}" for c in ACCEPTANCE}), width="stretch", hide_index=True)
            fig, ax = plt.subplots(figsize=(7, 3.6))
            colors = ["#eb6834" if n == STACK_NAME else "#2a78d6" for n in mt["Modelo"]]
            ax.barh(mt["Modelo"], mt["F1-Score"], color=colors)
            ax.set_xlim(0, 1); ax.set_xlabel("F1-Score (test)"); ax.invert_yaxis()
            for y, v in enumerate(mt["F1-Score"]):
                ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=8)
            fig.tight_layout(); st.pyplot(fig)
        with right:
            fig2, ax2 = plt.subplots(figsize=(4, 3.6))
            ax2.imshow(r["confusion"], cmap="Blues")
            ax2.set_xticks(range(len(r["labels"])), r["labels"]); ax2.set_yticks(range(len(r["labels"])), r["labels"])
            ax2.set_xlabel("Predicho"); ax2.set_ylabel("Real"); ax2.set_title("Matriz de confusión (stacking)")
            mx = r["confusion"].max()
            for i in range(len(r["labels"])):
                for j in range(len(r["labels"])):
                    v = r["confusion"][i, j]
                    ax2.text(j, i, v, ha="center", va="center", color="white" if v > mx / 2 else "black")
            fig2.tight_layout(); st.pyplot(fig2)

        # ---- curva ROC
        st.subheader("Curva ROC")
        rd = r["roc"]
        c_left, c_right = st.columns(2)
        with c_left:
            fig3, ax3 = plt.subplots(figsize=(5, 4.2))
            for ci, (fpr, tpr, a_) in rd[STACK_NAME]["clases"].items():
                ax3.plot(fpr, tpr, lw=1.6, label=f'{r["labels"][ci]} (AUC = {a_:.2f})')
            fm, tm, am = rd[STACK_NAME]["macro"]
            ax3.plot(fm, tm, color="black", lw=2.4, label=f"Macro-promedio (AUC = {am:.2f})")
            ax3.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Azar (AUC = 0.50)")
            ax3.set_xlabel("Tasa de falsos positivos"); ax3.set_ylabel("Tasa de verdaderos positivos")
            ax3.set_title("Stacking: ROC por nivel (uno contra el resto)", fontsize=10)
            ax3.legend(loc="lower right", fontsize=8); ax3.grid(alpha=0.25)
            fig3.tight_layout(); st.pyplot(fig3)
        with c_right:
            fig4, ax4 = plt.subplots(figsize=(5, 4.2))
            for name, d_ in rd.items():
                f_, t_, a_ = d_["macro"]
                if name == STACK_NAME:
                    ax4.plot(f_, t_, color="#eb6834", lw=2.8, label=f"Stacking (AUC = {a_:.2f})", zorder=5)
                else:
                    ax4.plot(f_, t_, lw=1, alpha=0.75, label=f"{name} ({a_:.2f})")
            ax4.plot([0, 1], [0, 1], "--", color="gray", lw=1)
            ax4.set_xlabel("Tasa de falsos positivos"); ax4.set_ylabel("Tasa de verdaderos positivos")
            ax4.set_title("Comparación de modelos (macro-promedio)", fontsize=10)
            ax4.legend(loc="lower right", fontsize=6.5); ax4.grid(alpha=0.25)
            fig4.tight_layout(); st.pyplot(fig4)
        st.caption("La curva ROC (calculada sobre el conjunto de test) muestra qué tan bien separa el modelo cada nivel de "
                   "rendimiento: cuanto más se acerca a la esquina superior izquierda y mayor es el AUC, mejor discrimina. "
                   "Una curva cercana a la diagonal equivale a adivinar al azar.")

        # ---- curvas de pérdida del entrenamiento
        st.subheader("Curvas de pérdida del entrenamiento")
        lcs = r.get("loss_curves", {})
        if lcs:
            fig5, axes = plt.subplots(2, 2, figsize=(9, 6))
            for ax, (name, c) in zip(axes.ravel(), lcs.items()):
                x = np.arange(1, len(c["train"]) + 1)
                ax.plot(x, c["train"], color="#2a78d6", label="Entrenamiento")
                ax.plot(x, c["val"], color="#eb6834", label="Validación")
                best = int(np.argmin(c["val"]))
                ax.axvline(best + 1, ls=":", color="gray", lw=1)
                ax.set_title(f"{name} (mínimo de validación en {best + 1})", fontsize=9)
                ax.set_xlabel(c["xlabel"], fontsize=8); ax.set_ylabel("Pérdida (log-loss)", fontsize=8)
                ax.grid(alpha=0.25); ax.legend(fontsize=7)
            for ax in axes.ravel()[len(lcs):]:
                ax.axis("off")
            fig5.tight_layout(); st.pyplot(fig5)
            st.caption("La pérdida (log-loss) mide qué tan lejos están las probabilidades predichas del nivel real: menor es mejor. "
                       "Se calcula con una validación interna del 20% del entrenamiento, sin usar el test. Si la pérdida de "
                       "validación deja de bajar y sube mientras la de entrenamiento sigue bajando, el modelo está "
                       "sobreajustando (memorizando los datos). Solo se muestran los modelos que aprenden por iteraciones "
                       "(XGBoost, LightGBM, Gradient Boosting y Red Neuronal).")

        # ---- curva de aprendizaje del stacking
        st.subheader("Curva de aprendizaje del stacking")
        if st.button("Calcular curva de aprendizaje (tarda unos minutos)", key=f"lc_{d}"):
            with st.spinner("Entrenando el stacking con distintos tamaños de muestra…"):
                r["learning_curve"] = compute_learning_curve(r)
        lc = r.get("learning_curve")
        if lc:
            fig6, ax6 = plt.subplots(figsize=(6, 3.8))
            vm, vs = np.array(lc["val_mean"]), np.array(lc["val_std"])
            ax6.plot(lc["n"], vm, "o-", color="#eb6834", label="Validación cruzada")
            ax6.fill_between(lc["n"], vm - vs, vm + vs, color="#eb6834", alpha=0.2)
            ax6.set_xlabel("Atletas usados para entrenar"); ax6.set_ylabel("F1-Score (macro)")
            ax6.set_title("Curva de aprendizaje del stacking", fontsize=10)
            ax6.grid(alpha=0.25); ax6.legend(fontsize=8)
            fig6.tight_layout(); st.pyplot(fig6)
            st.caption("Muestra cómo cambia el F1 al entrenar con más atletas. Si la curva se aplana, reunir más atletas "
                       "aporta poco; si sigue subiendo, conviene reunir más datos. Se calcula solo con los datos de "
                       "entrenamiento, con validación cruzada de 3 folds (y 3 folds internos del stacking para ir más rápido). "
                       "No se muestra la curva de entrenamiento porque, en un stacking, el desempeño sobre los mismos datos "
                       "con que se entrenó no es comparable.")

        buf = io.BytesIO(); joblib.dump(r, buf)
        st.download_button("Descargar modelo entrenado (.joblib)", buf.getvalue(), f"stacking_{d.lower()}.joblib",
                           help="Para cargarlo hay que tener stacking_core.py en la misma carpeta.")

with tab_pred:
    res = ss.results
    if not res:
        st.info("Entrena al menos una dimensión para poder predecir.")
    else:
        any_r = next(iter(res.values()))
        feats = [f for f in any_r["features"] if f != "imc"] if {"peso_kg", "talla_cm"} <= set(any_r["features"]) else any_r["features"]
        st.write("Ingresa los indicadores morfológicos del atleta:")
        vals, cols = {}, st.columns(3)
        for i, f in enumerate(feats):
            default = float(any_r["defaults"].get(f, 0.0))
            vals[f] = cols[i % 3].number_input(FEATURES[f], value=round(default, 1), step=0.1, key=f"in_{f}")
        if "imc" in any_r["features"] and "imc" not in feats:
            imc = vals["peso_kg"] / (vals["talla_cm"] / 100) ** 2
            st.caption(f"IMC calculado automáticamente: {imc:.1f}")
        if st.button("Predecir rendimiento", type="primary"):
            out = []
            for d, r in res.items():
                label, probs = predict_athlete(r, vals)
                out.append({"Dimensión": d, "Nivel predicho": label,
                            **{f"P({k})": f"{v:.0%}" for k, v in probs.items()}})
            st.dataframe(pd.DataFrame(out), width="stretch", hide_index=True)
            st.caption("Herramienta de apoyo para el seguimiento y la planificación del entrenamiento; "
                       "no reemplaza la evaluación de profesionales del deporte.")

with tab_info:
    st.markdown("""
**Flujo del modelo (diagrama de solución)**

1. **Indicadores morfológicos**: peso, talla, IMC, masa muscular, % de grasa, perímetros de muslo y pantorrilla.
2. **Preparación de datos**: limpieza (tipos, duplicados, IMC), preprocesamiento (límites por rango intercuartil, imputación por mediana, estandarización) y selección de variables (SelectKBest). Todo se ajusta solo con los datos de entrenamiento para evitar fuga de información.
3. **Modelos base**: XGBoost, Random Forest, SVM, LightGBM, Regresión logística, Gradient Boosting, K-nearest neighbors y Red Neuronal.
4. **Entrenamiento y predicción sobre validación**: cada modelo base se entrena con validación cruzada estratificada y sus probabilidades *out-of-fold* se usan como entrada del metamodelo.
5. **Metamodelo XGBoost**: aprende a combinar las predicciones de los modelos base.
6. **Predicción sobre el conjunto de test** y cálculo de **Accuracy, Precision, Recall y F1-Score**, además de la **curva ROC** y el **ROC-AUC**.

**Variable objetivo.** Cada dimensión (velocidad, flexibilidad, fuerza, resistencia) se clasifica en niveles. Si tu archivo trae la prueba numérica (`sprint_s`, `sit_reach_cm`, `fuerza_kg`, `yoyo_m`), se dividen en niveles por cuantiles (en el Sprint, menor tiempo = mejor nivel). Si ya tienes niveles definidos, usa las columnas `nivel_velocidad`, `nivel_flexibilidad`, `nivel_fuerza`, `nivel_resistencia`.
""")
