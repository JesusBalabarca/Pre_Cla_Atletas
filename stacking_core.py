"""Núcleo del modelo híbrido (ensemble Stacking) para predecir y clasificar el rendimiento físico.

Flujo (igual al diagrama de solución):
  Indicadores morfológicos -> Preparación de datos (limpieza, preprocesamiento, selección de variables)
  -> Modelos base de Machine Learning entrenados con validación cruzada -> predicciones sobre validación (out-of-fold)
  -> Metamodelo XGBoost -> predicción sobre el conjunto de test -> Accuracy, Precision, Recall, F1-Score.
"""
import time
import warnings
from functools import partial

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.metrics import auc as area_under_curve
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------- configuración
FEATURES = {
    "peso_kg": "Peso corporal (kg)",
    "talla_cm": "Talla (cm)",
    "imc": "Índice de masa corporal",
    "masa_muscular_kg": "Masa muscular (kg)",
    "grasa_pct": "Porcentaje de grasa corporal (%)",
    "perimetro_muslo_cm": "Perímetro de muslo (cm)",
    "perimetro_pantorrilla_cm": "Perímetro de pantorrilla (cm)",
}

# dimensión -> columna numérica de la prueba, columna de nivel (opcional), ¿mayor valor = mejor?
DIMENSIONS = {
    "Velocidad":    {"col": "sprint_s",      "level_col": "nivel_velocidad",    "higher_is_better": False, "test": "Sprint (s)"},
    "Flexibilidad": {"col": "sit_reach_cm",  "level_col": "nivel_flexibilidad", "higher_is_better": True,  "test": "Sit-and-Reach (cm)"},
    "Fuerza":       {"col": "fuerza_kg",     "level_col": "nivel_fuerza",       "higher_is_better": True,  "test": "Prueba de fuerza (kg)"},
    "Resistencia":  {"col": "yoyo_m",        "level_col": "nivel_resistencia",  "higher_is_better": True,  "test": "Yo-Yo (m)"},
}

# criterios de aceptación de la matriz de consistencia
ACCEPTANCE = {"Accuracy": 0.90, "Precision": 0.85, "Recall": 0.85, "F1-Score": 0.85, "ROC-AUC": 0.90}

BASE_MODEL_NAMES = ["XGBoost", "Random Forest", "SVM", "LightGBM",
                    "Regresión logística", "Gradient Boosting", "K-nearest neighbors", "Red Neuronal"]
STACK_NAME = "Stacking (metamodelo XGBoost)"
LEVEL_LABELS = {2: ["Bajo", "Alto"], 3: ["Bajo", "Medio", "Alto"]}


# ----------------------------------------------------------------------------- 1) limpieza
def clean_dataframe(df: pd.DataFrame):
    """Limpieza básica: nombres de columnas, tipos numéricos, duplicados, filas vacías, IMC."""
    raw_rows = len(df)
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    known = list(FEATURES) + [d["col"] for d in DIMENSIONS.values()]
    for col in known:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(how="all")
    n_empty = raw_rows - len(df)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_dup = before - len(df)
    imc_calculado = False
    if "peso_kg" in df.columns and "talla_cm" in df.columns:
        calc = df["peso_kg"] / (df["talla_cm"] / 100.0) ** 2
        if "imc" not in df.columns:
            df["imc"] = calc.round(2)
            imc_calculado = True
        else:
            df["imc"] = df["imc"].fillna(calc.round(2))
    report = {
        "filas_originales": raw_rows,
        "filas_vacias_eliminadas": n_empty,
        "duplicados_eliminados": n_dup,
        "filas_finales": len(df),
        "imc_calculado": imc_calculado,
        "valores_faltantes": df.isna().sum()[lambda s: s > 0].to_dict(),
    }
    return df, report


class IQRClipper(BaseEstimator, TransformerMixin):
    """Preprocesamiento: limita valores atípicos con el criterio del rango intercuartil (ajustado solo con train)."""

    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.low_, self.high_ = q1 - self.k * iqr, q3 + self.k * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


# ----------------------------------------------------------------------------- 2) variable objetivo
def make_levels(series: pd.Series, higher_is_better=True, n_levels=3):
    """Convierte una prueba numérica en niveles (Bajo/Medio/Alto) por cuantiles."""
    s = pd.to_numeric(series, errors="coerce")
    s = s if higher_is_better else -s            # en el Sprint (segundos) menor tiempo = mejor
    ranks = s.rank(method="first")
    lv = pd.qcut(ranks, n_levels, labels=LEVEL_LABELS[n_levels])
    return lv.astype(object).where(s.notna())


def get_target(df, dim, n_levels):
    cfg = DIMENSIONS[dim]
    if cfg["level_col"] in df.columns and df[cfg["level_col"]].notna().any():
        return df[cfg["level_col"]].astype(object), f"columna «{cfg['level_col']}» (niveles ya definidos)"
    if cfg["col"] in df.columns:
        return make_levels(df[cfg["col"]], cfg["higher_is_better"], n_levels), \
            f"{cfg['test']} dividido en {n_levels} niveles por cuantiles"
    return None, None


def available_dimensions(df):
    return [d for d, c in DIMENSIONS.items() if c["col"] in df.columns or c["level_col"] in df.columns]


# ----------------------------------------------------------------------------- 3) modelos
def build_base_models(seed=42):
    return {
        "XGBoost": XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, subsample=0.9,
                                 eval_metric="mlogloss", random_state=seed, n_jobs=1, verbosity=0),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
        "SVM": SVC(kernel="rbf", C=2.0, probability=True, random_state=seed),
        "LightGBM": LGBMClassifier(n_estimators=150, num_leaves=15, min_child_samples=5, learning_rate=0.05,
                                   random_state=seed, n_jobs=1, verbose=-1),
        "Regresión logística": LogisticRegression(C=1.0, max_iter=2000),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.1,
                                                        random_state=seed),
        "K-nearest neighbors": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "Red Neuronal": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800, random_state=seed),
    }


def build_pipeline(model_names, n_features, k_features, cv, seed=42):
    base = build_base_models(seed)
    estimators = [(f"m{i}", base[n]) for i, n in enumerate(model_names)]
    meta = XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.1, eval_metric="mlogloss",
                         random_state=seed, n_jobs=1, verbosity=0)
    stack = StackingClassifier(estimators=estimators, final_estimator=meta,
                               cv=StratifiedKFold(cv, shuffle=True, random_state=seed),
                               stack_method="predict_proba", passthrough=False, n_jobs=1)
    pre = [
        ("outliers", IQRClipper()),
        ("imputar", SimpleImputer(strategy="median")),
        ("escalar", StandardScaler()),
        ("seleccion", SelectKBest(partial(mutual_info_classif, random_state=seed), k=min(k_features, n_features))),
    ]
    return Pipeline(pre + [("stack", stack)])


# ----------------------------------------------------------------------------- 4b) curvas de entrenamiento
def compute_loss_curves(Xtr_t, y_tr, n_classes, seed=42, n_epochs_mlp=150):
    """Pérdida (log-loss) de entrenamiento vs validación por iteración, para los modelos iterativos.
    Se usa una validación interna apartada del 20% del train; el conjunto de test NO interviene."""
    Xa, Xv, ya, yv = train_test_split(Xtr_t, y_tr, test_size=0.2, stratify=y_tr, random_state=seed)
    base = build_base_models(seed)
    curves = {}

    try:  # XGBoost
        m = clone(base["XGBoost"])
        m.fit(Xa, ya, eval_set=[(Xa, ya), (Xv, yv)], verbose=False)
        ev = m.evals_result()
        k = next(iter(ev["validation_0"]))
        curves["XGBoost"] = {"train": ev["validation_0"][k], "val": ev["validation_1"][k], "xlabel": "Árboles"}
    except Exception:
        pass

    try:  # LightGBM
        m = clone(base["LightGBM"])
        metric = "binary_logloss" if n_classes == 2 else "multi_logloss"
        m.fit(Xa, ya, eval_set=[(Xa, ya), (Xv, yv)], eval_metric=metric)
        ev = m.evals_result_
        names = list(ev)
        curves["LightGBM"] = {"train": ev[names[0]][metric], "val": ev[names[1]][metric], "xlabel": "Árboles"}
    except Exception:
        pass

    try:  # Gradient Boosting
        m = clone(base["Gradient Boosting"]).fit(Xa, ya)
        labels = m.classes_
        curves["Gradient Boosting"] = {
            "train": [log_loss(ya, p, labels=labels) for p in m.staged_predict_proba(Xa)],
            "val": [log_loss(yv, p, labels=labels) for p in m.staged_predict_proba(Xv)],
            "xlabel": "Árboles"}
    except Exception:
        pass

    try:  # Red Neuronal (una época por iteración)
        m = MLPClassifier(hidden_layer_sizes=(64, 32), random_state=seed)
        classes = np.unique(y_tr)
        tr, va = [], []
        for _ in range(n_epochs_mlp):
            m.partial_fit(Xa, ya, classes=classes)
            tr.append(log_loss(ya, m.predict_proba(Xa), labels=classes))
            va.append(log_loss(yv, m.predict_proba(Xv), labels=classes))
        curves["Red Neuronal"] = {"train": tr, "val": va, "xlabel": "Épocas"}
    except Exception:
        pass
    return curves


def compute_learning_curve(result, sizes=(0.2, 0.4, 0.6, 0.8, 1.0), folds=3):
    """Curva de aprendizaje del stacking: F1 macro (train vs validación) según la cantidad de atletas de entrenamiento.
    Solo usa los datos de entrenamiento. Usa 3 folds internos en el stacking para que sea más rápido."""
    X_tr, y_tr = result["train_raw"]
    p = result["params"]
    pipe = build_pipeline(p["model_names"], len(p["features"]), p["k_features"], min(p["cv"], 3), p["seed"])
    n, tr, va = learning_curve(pipe, X_tr, y_tr, train_sizes=list(sizes),
                               cv=StratifiedKFold(folds, shuffle=True, random_state=p["seed"]),
                               scoring="f1_macro", n_jobs=1, shuffle=True, random_state=p["seed"])
    return {"n": n.tolist(), "train_mean": tr.mean(1).tolist(), "train_std": tr.std(1).tolist(),
            "val_mean": va.mean(1).tolist(), "val_std": va.std(1).tolist()}


# ----------------------------------------------------------------------------- 4) entrenamiento y evaluación
def _auc(y_true, proba):
    try:
        if proba.shape[1] == 2:
            return roc_auc_score(y_true, proba[:, 1])
        return roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
    except ValueError:
        return float("nan")


def roc_data(y_true, proba):
    """Curvas ROC uno-contra-resto por clase y curva macro-promedio.
    Devuelve {"clases": {idx: (fpr, tpr, auc)}, "macro": (fpr, tpr, auc)}."""
    k = proba.shape[1]
    Y = np.eye(k)[np.asarray(y_true)]
    per_class = {}
    for c in range(k):
        if Y[:, c].sum() == 0 or Y[:, c].sum() == len(Y):
            continue
        fpr, tpr, _ = roc_curve(Y[:, c], proba[:, c])
        per_class[c] = (fpr, tpr, float(area_under_curve(fpr, tpr)))
    grid = np.unique(np.concatenate([v[0] for v in per_class.values()]))
    mean_tpr = np.mean([np.interp(grid, v[0], v[1]) for v in per_class.values()], axis=0)
    grid, mean_tpr = np.insert(grid, 0, 0.0), np.insert(mean_tpr, 0, 0.0)   # arranca en el origen
    macro = (grid, mean_tpr, float(np.mean([v[2] for v in per_class.values()])))
    if k == 2:                                  # binario: basta la clase positiva
        per_class = {1: per_class[1]}
    return {"clases": per_class, "macro": macro}


def _metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def train_dimension(df, dim, features, k_features=7, n_levels=3, test_size=0.2, cv=5,
                    model_names=None, seed=42):
    model_names = model_names or BASE_MODEL_NAMES
    if len(model_names) < 2:
        raise ValueError("Selecciona al menos 2 modelos base para el stacking.")
    y_raw, target_desc = get_target(df, dim, n_levels)
    if y_raw is None:
        raise ValueError(f"No hay datos para la dimensión {dim}: falta la columna "
                         f"«{DIMENSIONS[dim]['col']}» o «{DIMENSIONS[dim]['level_col']}».")
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas de indicadores morfológicos: {', '.join(missing)}")
    data = df[features].copy()
    mask = y_raw.notna()
    data, y_raw = data[mask], y_raw[mask]
    counts = y_raw.value_counts()
    if len(counts) < 2:
        raise ValueError("La variable objetivo tiene una sola clase; no se puede clasificar.")
    if counts.min() < max(cv, 2) + 2:
        raise ValueError(f"Hay muy pocos atletas en una clase ({counts.min()}). Reduce los niveles, "
                         f"los folds de validación cruzada o agrega más datos.")
    le = LabelEncoder().fit(y_raw)
    y = le.transform(y_raw)
    X_tr, X_te, y_tr, y_te = train_test_split(data, y, test_size=test_size, stratify=y, random_state=seed)

    pipe = build_pipeline(model_names, len(features), k_features, cv, seed)
    t0 = time.time()
    pipe.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    stack = pipe.named_steps["stack"]
    Xte_t = pipe[:-1].transform(X_te)
    rows, probas = [], {}
    for i, name in enumerate(model_names):
        est = stack.named_estimators_[f"m{i}"]
        pr = est.predict_proba(Xte_t)
        probas[name] = pr
        rows.append({"Modelo": name, **_metrics(y_te, est.predict(Xte_t)), "ROC-AUC": _auc(y_te, pr)})
    y_pred = pipe.predict(X_te)
    probas[STACK_NAME] = pipe.predict_proba(X_te)
    rows.append({"Modelo": STACK_NAME, **_metrics(y_te, y_pred), "ROC-AUC": _auc(y_te, probas[STACK_NAME])})
    metrics_df = pd.DataFrame(rows)
    roc = {name: roc_data(y_te, pr) for name, pr in probas.items()}

    try:
        loss_curves = compute_loss_curves(pipe[:-1].transform(X_tr), y_tr, len(le.classes_), seed)
    except Exception:
        loss_curves = {}
    sel = pipe.named_steps["seleccion"].get_support()
    return {
        "dimension": dim, "pipeline": pipe, "label_encoder": le, "features": list(features),
        "selected_features": [f for f, s in zip(features, sel) if s],
        "metrics": metrics_df, "labels": list(le.classes_),
        "confusion": confusion_matrix(y_te, y_pred), "target_desc": target_desc,
        "n_train": len(y_tr), "n_test": len(y_te), "class_counts": counts.to_dict(),
        "seconds": elapsed, "model_names": list(model_names), "roc": roc, "loss_curves": loss_curves,
        "train_raw": (X_tr.reset_index(drop=True), y_tr),
        "params": {"features": list(features), "k_features": k_features, "cv": cv, "seed": seed,
                   "model_names": list(model_names)},
        "defaults": data.median(numeric_only=True).to_dict(),
    }


def predict_athlete(result, values: dict):
    """Predice el nivel de rendimiento de un atleta a partir de sus indicadores morfológicos."""
    values = dict(values)
    if values.get("peso_kg") and values.get("talla_cm") and "imc" in result["features"]:
        values["imc"] = round(values["peso_kg"] / (values["talla_cm"] / 100.0) ** 2, 2)
    X = pd.DataFrame([values])[result["features"]]
    proba = result["pipeline"].predict_proba(X)[0]
    classes = result["label_encoder"].inverse_transform(np.arange(len(proba)))
    return classes[int(np.argmax(proba))], {c: float(p) for c, p in zip(classes, proba)}


# ----------------------------------------------------------------------------- datos de demostración
def generate_demo_data(n=240, seed=7):
    """Datos SINTÉTICOS solo para probar la aplicación. No son datos reales de atletas."""
    rng = np.random.RandomState(seed)
    talla = np.clip(rng.normal(172, 8, n), 150, 195)
    peso = np.clip(rng.normal(68, 10, n) + 0.35 * (talla - 172), 45, 110)
    imc = peso / (talla / 100) ** 2
    grasa = np.clip(14 + 1.1 * (imc - 22) + rng.normal(0, 3, n), 5, 35)
    masa = np.clip(peso * (1 - grasa / 100) * 0.52 + rng.normal(0, 1.5, n), 15, 60)
    muslo = np.clip(40 + 0.25 * (peso - 68) + rng.normal(0, 2.5, n), 35, 75)
    pantorrilla = np.clip(34 + 0.12 * (peso - 68) + rng.normal(0, 1.8, n), 28, 50)
    z = lambda a: (a - a.mean()) / a.std()
    sprint = 4.6 - 0.28 * z(masa) + 0.30 * z(grasa) + rng.normal(0, 0.2, n)
    fuerza = 38 + 6 * z(masa) + 1.5 * z(talla) - 2 * z(grasa) + rng.normal(0, 4, n)
    yoyo = np.clip(1100 - 240 * z(grasa) + 90 * z(masa) + rng.normal(0, 160, n), 200, 2400)
    sit = 24 - 2.0 * z(grasa) + rng.normal(0, 6, n)
    return pd.DataFrame({
        "codigo": [f"S{i + 1:03d}" for i in range(n)],
        "peso_kg": peso.round(1), "talla_cm": talla.round(1), "imc": imc.round(2),
        "masa_muscular_kg": masa.round(1), "grasa_pct": grasa.round(1),
        "perimetro_muslo_cm": muslo.round(1), "perimetro_pantorrilla_cm": pantorrilla.round(1),
        "sprint_s": sprint.round(2), "sit_reach_cm": sit.round(1),
        "fuerza_kg": fuerza.round(1), "yoyo_m": (np.round(yoyo / 40) * 40).astype(int),
    })


def template_dataframe():
    return generate_demo_data(n=3, seed=1).assign(codigo=["A001", "A002", "A003"])
