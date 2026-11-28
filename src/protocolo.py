"""Protocolo experimental definitivo (70/15/15, test congelado, multisemilla).

Este módulo NO sobrescribe artefactos históricos. Todo lo nuevo se escribe en:
  resultados/nuevo_experimento/particiones/   IDs de las particiones y scaler
  resultados/nuevo_experimento/final/         métricas, historiales, predicciones, modelos

El entrenamiento solo ocurre en `ejecutar_experimento_final()`, que se invoca
explícitamente (scripts/entrenar_experimento_final.py --confirmar-entrenamiento o la
celda marcada del notebook 09). Importar el módulo nunca entrena.
"""
from pathlib import Path
import hashlib
import json
import os
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

from src.experimento import ORIGINAL, RESULTADOS, VARIABLES, cargar_datos, reglas_calidad

ROOT = Path(__file__).resolve().parents[1]
PARTICIONES = RESULTADOS / "particiones"
FINAL = RESULTADOS / "final"

# ---- Parámetros fijados ANTES del experimento final (docs/protocolo_experimental.md) ----
SEMILLA_MUESTRA = 42
SEMILLA_PARTICION = 42
N_MUESTRA = 15000
FRACCIONES = {"train": .70, "validation": .15, "test": .15}
SEEDS = [42, 123, 2026, 7, 99]
UMBRAL = 0.5
METRICAS = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
CNN_CONFIG = {"optimizador": "Adam", "learning_rate": 0.001, "perdida": "binary_crossentropy",
              "metricas_compilacion": ["accuracy", "AUC"], "batch_size": 32, "epocas_maximas": 100,
              "early_stopping": {"monitor": "val_loss", "patience": 10, "restore_best_weights": True,
                                 "min_delta": 0.0}}
LR_CONFIG = {"C": 1.0, "penalty": "l2", "solver": "lbfgs", "max_iter": 1000}
RF_CONFIG = {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "n_jobs": -1}


# --------------------------------------------------------------------------- datos
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def cargar_original():
    return cargar_datos(ORIGINAL)


def limpiar(original):
    """Criterios operacionales de consistencia del experimento (no son límites médicos universales)."""
    return original.loc[~reglas_calidad(original).any(axis=1)].reset_index(drop=True)


def cargar_muestra():
    """Muestra estratificada de 15 000. Se verifica que coincide con su reconstrucción
    a partir del dataset limpio con random_state=42; no se vuelve a escribir."""
    from sklearn.model_selection import train_test_split
    muestra = cargar_datos(RESULTADOS / "cardio_15000.csv")
    limpio = limpiar(cargar_original())
    esperado, _ = train_test_split(limpio, train_size=N_MUESTRA, stratify=limpio.cardio,
                                   random_state=SEMILLA_MUESTRA)
    assert set(esperado.id) == set(muestra.id), "La muestra guardada no coincide con la reconstruida"
    assert len(muestra) == N_MUESTRA and muestra.id.is_unique
    return muestra


def a_modelado(df):
    """Copia para modelado: edad en años (age/365.25); id y cardio quedan fuera de X."""
    X = df[VARIABLES].copy()
    X["age"] = X["age"] / 365.25
    return X, df["cardio"].astype(int)


# ------------------------------------------------------------------- particiones
def calcular_particiones(muestra):
    """Primero dividir (estratificado), después ajustar cualquier scaler solo con train."""
    from sklearn.model_selection import train_test_split
    ids_tr, ids_tmp, y_tr, y_tmp = train_test_split(
        muestra.id.to_numpy(), muestra.cardio.to_numpy(), test_size=FRACCIONES["validation"] + FRACCIONES["test"],
        stratify=muestra.cardio.to_numpy(), random_state=SEMILLA_PARTICION)
    ids_va, ids_te = train_test_split(
        ids_tmp, test_size=FRACCIONES["test"] / (FRACCIONES["validation"] + FRACCIONES["test"]),
        stratify=y_tmp, random_state=SEMILLA_PARTICION)
    return {"train": ids_tr, "validation": ids_va, "test": ids_te}


def asegurar_particiones():
    """Escribe los IDs si no existen; si existen, verifica que son idénticos (no reemplaza)."""
    muestra = cargar_muestra()
    calculadas = calcular_particiones(muestra)
    PARTICIONES.mkdir(parents=True, exist_ok=True)
    estado = {}
    for nombre, ids in calculadas.items():
        ruta = PARTICIONES / f"{nombre}_ids.csv"
        if ruta.exists():
            guardados = pd.read_csv(ruta)["id"].to_numpy()
            if not np.array_equal(guardados, ids):
                raise RuntimeError(f"{ruta.name} existe y difiere del cálculo; no se reemplaza.")
            estado[nombre] = "existente verificado"
        else:
            pd.DataFrame({"id": ids}).to_csv(ruta, index=False)
            estado[nombre] = "creado"
    verificar_particiones(muestra)
    return estado


def verificar_particiones(muestra=None):
    muestra = cargar_muestra() if muestra is None else muestra
    ids = {n: pd.read_csv(PARTICIONES / f"{n}_ids.csv")["id"].tolist() for n in FRACCIONES}
    assert [len(ids[n]) for n in FRACCIONES] == [10500, 2250, 2250]
    train_ids, val_ids, test_ids = (set(ids[n]) for n in FRACCIONES)
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0
    assert train_ids | val_ids | test_ids == set(muestra.id)
    assert all(len(ids[n]) == len(set(ids[n])) for n in FRACCIONES)
    return ids


def cargar_particiones():
    """DataFrames (con id y cardio) en el orden exacto de los archivos de IDs."""
    muestra = cargar_muestra().set_index("id")
    ids = verificar_particiones(muestra.reset_index())
    return {n: muestra.loc[v].reset_index() for n, v in ids.items()}


def resumen_particiones(partes):
    filas = []
    for n, d in partes.items():
        filas.append({"particion": n, "registros": len(d), "cardio=0": int((d.cardio == 0).sum()),
                      "cardio=1": int((d.cardio == 1).sum()),
                      "% cardio=1": round(100 * d.cardio.mean(), 2)})
    return pd.DataFrame(filas)


def patrones_compartidos(partes):
    """Coincidencias de contenido ENTRE particiones, ignorando id (informativo; no se eliminan)."""
    claves = {n: set(map(tuple, d[VARIABLES].to_numpy())) for n, d in partes.items()}
    pares = [("train", "validation"), ("train", "test"), ("validation", "test")]
    filas = []
    for a, b in pares:
        comun = claves[a] & claves[b]
        filas.append({"par": f"{a} / {b}", "patrones_compartidos": len(comun),
                      "filas_del_segundo_conjunto_con_patron_en_el_primero":
                          int(partes[b][VARIABLES].apply(tuple, axis=1).isin(comun).sum())})
    return pd.DataFrame(filas)


def ajustar_scaler(X_train):
    """MinMaxScaler ajustado EXCLUSIVAMENTE con X_train."""
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    scaler.fit(X_train)
    assert scaler.n_samples_seen_ == len(X_train)
    return scaler


def preparar_matrices(guardar_scaler=True):
    """Devuelve X/y por partición, ya escalados con el scaler de train. Test solo se transforma."""
    partes = cargar_particiones()
    datos = {n: a_modelado(d) for n, d in partes.items()}
    scaler = ajustar_scaler(datos["train"][0])
    salida = {"scaler": scaler, "ids": {n: d.id.to_numpy() for n, d in partes.items()}}
    for n, (X, y) in datos.items():
        salida[f"X_{n}"] = scaler.transform(X).astype("float32")   # transform, nunca refit
        salida[f"y_{n}"] = y.to_numpy()
    if guardar_scaler:
        guardar_scaler_train(scaler)
    return salida


def guardar_scaler_train(scaler):
    import joblib
    PARTICIONES.mkdir(parents=True, exist_ok=True)
    ruta = PARTICIONES / "scaler_minmax_train.joblib"
    info = {"tipo": "MinMaxScaler", "ajustado_con": "train_ids.csv (10 500 registros)",
            "variables": VARIABLES, "data_min": scaler.data_min_.tolist(),
            "data_max": scaler.data_max_.tolist(), "n_samples_seen": int(scaler.n_samples_seen_)}
    ruta_json = PARTICIONES / "scaler_minmax_train.json"
    if ruta_json.exists():
        previo = json.loads(ruta_json.read_text(encoding="utf-8"))
        assert np.allclose(previo["data_min"], info["data_min"]) and np.allclose(previo["data_max"], info["data_max"]), \
            "El scaler guardado difiere del recalculado; no se reemplaza."
    else:
        ruta_json.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    if not ruta.exists():
        joblib.dump(scaler, ruta)
    return ruta


# ------------------------------------------------------------------- métricas
def metricas_binarias(y, prob, umbral=UMBRAL):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    pred = (np.asarray(prob) >= umbral).astype(int)
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y, prob)}


def resumen_estadistico(por_ejecucion, particion="test"):
    """media, desviación estándar muestral (ddof=1), n e IC 95 % (t de Student, n-1 g.l.).
    El IC refleja la variabilidad entre ejecuciones (semillas), NO el muestreo del conjunto de prueba."""
    from scipy import stats
    d = por_ejecucion[por_ejecucion.particion == particion]
    filas = []
    for modelo, g in d.groupby("modelo", sort=False):
        for m in METRICAS:
            v = g[m].to_numpy(dtype=float)
            n = len(v)
            media = v.mean()
            if n > 1:
                sd = v.std(ddof=1)
                h = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
                lo, hi = media - h, media + h
            else:
                sd = lo = hi = np.nan
            filas.append({"modelo": modelo, "metrica": m, "n": n, "media": media, "sd": sd,
                          "ic95_inf": lo, "ic95_sup": hi})
    return pd.DataFrame(filas)


def wilson(aciertos, n, z=1.959964):
    p = aciertos / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    medio = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centro - medio, centro + medio


def bootstrap_auc(y, prob, n_boot=2000, semilla=2026, prob_otro=None):
    """IC 95 % percentil por remuestreo del conjunto de prueba. Con prob_otro, IC de la diferencia pareada."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(semilla)
    y = np.asarray(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        a = roc_auc_score(y[idx], prob[idx])
        vals.append(a - roc_auc_score(y[idx], prob_otro[idx]) if prob_otro is not None else a)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ------------------------------------------------------------ asociación (Semana 10)
def asociacion_categorica(df, variables, objetivo="cardio"):
    """Chi-cuadrado de independencia (sin corrección de Yates, para ser coherente con V) y V de Cramér."""
    from scipy.stats import chi2_contingency
    filas = []
    for v in variables:
        tabla = pd.crosstab(df[v], df[objetivo])
        chi2, p, gl, _ = chi2_contingency(tabla, correction=False)
        n = tabla.to_numpy().sum()
        k = min(tabla.shape) - 1
        V = float(np.sqrt(chi2 / (n * k)))
        magnitud = "despreciable" if V < .10 else "débil" if V < .30 else "moderada" if V < .50 else "fuerte"
        filas.append({"variable": v, "gl": gl, "chi2": chi2, "p-value": p, "V de Cramér": V,
                      "interpretación breve": f"asociación estadística {magnitud}; no implica causalidad"})
    return pd.DataFrame(filas)


# -------------------------------------------------------------------- entorno
def _cpu_nombre():
    try:
        if os.name == "nt":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            if out:
                return out
    except Exception:
        pass
    return platform.processor() or "desconocido"


def capturar_entorno():
    import sklearn, scipy, matplotlib
    try:
        import psutil
        ram = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except Exception:
        ram = None
    info = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
            "sistema_operativo": f"{platform.system()} {platform.release()} ({platform.version()})",
            "maquina": platform.machine(), "cpu": _cpu_nombre(), "nucleos_logicos": os.cpu_count(),
            "ram_gb": ram}
    try:
        import tensorflow as tf
        import keras
        info.update({"tensorflow": tf.__version__, "keras": keras.__version__,
                     "dispositivos_tf": [d.device_type for d in tf.config.list_physical_devices()]})
    except Exception as e:  # pragma: no cover
        info["tensorflow"] = f"no disponible ({type(e).__name__})"
    return info


# ----------------------------------------------------------------- entrenamiento
def _entrenar_cnn(seed, M, destino):
    """Entrena UNA ejecución de la CNN oficial. Valida con X_val (sin validation_split)."""
    import tensorflow as tf
    import keras
    from tensorflow.keras.callbacks import EarlyStopping
    from src.experimento import construir_cnn

    keras.utils.set_random_seed(seed)
    model = construir_cnn()                       # arquitectura oficial, 34 529 parámetros
    assert model.count_params() == 34529
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=CNN_CONFIG["learning_rate"]),
                  loss=CNN_CONFIG["perdida"],
                  metrics=["accuracy", keras.metrics.AUC(name="auc")])
    es = EarlyStopping(monitor="val_loss", patience=CNN_CONFIG["early_stopping"]["patience"],
                       restore_best_weights=True)
    Xtr, Xva, Xte = (M[f"X_{n}"][..., np.newaxis] for n in ("train", "validation", "test"))
    hist = model.fit(Xtr, M["y_train"], validation_data=(Xva, M["y_validation"]),
                     epochs=CNN_CONFIG["epocas_maximas"], batch_size=CNN_CONFIG["batch_size"],
                     callbacks=[es], shuffle=True, verbose=0)
    (destino / "historiales").mkdir(parents=True, exist_ok=True)
    (destino / "modelos").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist.history).to_csv(destino / "historiales" / f"historial_cnn_seed{seed}.csv", index=False)
    ruta_modelo = destino / "modelos" / f"modelo_cnn_final_seed{seed}.keras"
    model.save(ruta_modelo)
    prob_val = model.predict(Xva, verbose=0).ravel()
    prob_te = model.predict(Xte, verbose=0).ravel()     # test: UNA sola evaluación por semilla
    mejor = int(np.argmin(hist.history["val_loss"])) + 1
    extra = {"epocas_ejecutadas": len(hist.history["loss"]), "mejor_epoca": mejor,
             "parametros": int(model.count_params()), "sha256_modelo": sha256(ruta_modelo)}
    return prob_val, prob_te, extra


def _guardar_predicciones(destino, modelo, seed, ids, y, prob):
    (destino / "predicciones").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "y_true": y, "prob": prob}).to_csv(
        destino / "predicciones" / f"pred_test_{modelo}_seed{seed}.csv", index=False)


def ejecutar_experimento_final(seeds=SEEDS, destino=FINAL, modelos=("LogisticRegression", "RandomForest", "CNN")):
    """Experimento final. Reanuda por semilla y NO reemplaza resultados existentes."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    asegurar_particiones()
    M = preparar_matrices()
    ruta_metricas = destino / "metricas_por_ejecucion.csv"
    previas = pd.read_csv(ruta_metricas) if ruta_metricas.exists() else pd.DataFrame()
    hechas = set(zip(previas.modelo, previas.semilla)) if len(previas) else set()
    filas = previas.to_dict("records") if len(previas) else []

    def registrar(modelo, seed, prob_val, prob_te, extra):
        _guardar_predicciones(destino, modelo, seed, M["ids"]["test"], M["y_test"], prob_te)
        for particion, y, p in (("validation", M["y_validation"], prob_val), ("test", M["y_test"], prob_te)):
            filas.append({"modelo": modelo, "semilla": seed, "particion": particion,
                          **metricas_binarias(y, p), **(extra if particion == "test" else {})})
        pd.DataFrame(filas).to_csv(ruta_metricas, index=False)   # guardado incremental

    for seed in seeds:
        if "LogisticRegression" in modelos and ("LogisticRegression", seed) not in hechas and seed == seeds[0]:
            # Determinista: una sola ejecución (n=1); no se simula variabilidad inexistente.
            lr = LogisticRegression(**LR_CONFIG).fit(M["X_train"], M["y_train"])
            registrar("LogisticRegression", seed, lr.predict_proba(M["X_validation"])[:, 1],
                      lr.predict_proba(M["X_test"])[:, 1], {})
        if "RandomForest" in modelos and ("RandomForest", seed) not in hechas:
            rf = RandomForestClassifier(random_state=seed, **RF_CONFIG).fit(M["X_train"], M["y_train"])
            registrar("RandomForest", seed, rf.predict_proba(M["X_validation"])[:, 1],
                      rf.predict_proba(M["X_test"])[:, 1], {})
        if "CNN" in modelos and ("CNN", seed) not in hechas:
            pv, pt, extra = _entrenar_cnn(seed, M, destino)
            registrar("CNN", seed, pv, pt, extra)
        print(f"semilla {seed} completada", flush=True)

    config = {"semillas": list(seeds), "particiones": "70/15/15 estratificadas (resultados/nuevo_experimento/particiones)",
              "scaler": "MinMaxScaler ajustado solo con train", "umbral": UMBRAL, "cnn": CNN_CONFIG,
              "logistic_regression": LR_CONFIG, "random_forest": RF_CONFIG,
              "entorno": capturar_entorno(),
              "sha256": {"dataset": sha256(ORIGINAL), "muestra_15000": sha256(RESULTADOS / "cardio_15000.csv"),
                         **{f"{n}_ids": sha256(PARTICIONES / f"{n}_ids.csv") for n in FRACCIONES},
                         "scaler_json": sha256(PARTICIONES / "scaler_minmax_train.json")}}
    (destino / "config_y_entorno.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    por_ejecucion = pd.read_csv(ruta_metricas)
    resumen_estadistico(por_ejecucion, "test").to_csv(destino / "resumen_test.csv", index=False)
    resumen_estadistico(por_ejecucion, "validation").to_csv(destino / "resumen_validation.csv", index=False)
    return por_ejecucion
