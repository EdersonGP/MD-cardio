"""Verificación del proyecto SIN entrenar y SIN escribir archivos.

Comprueba: notebooks (JSON/nbformat, secuencia, rutas relativas, sin ajuste de modelos,
imports coherentes), integridad de artefactos históricos (hashes del manifiesto), cifras del
dataset, particiones, resultados finales recalculados desde predicciones y arquitectura = 34 529.

Uso: python scripts/verificar_proyecto.py        (con el entorno de requirements.txt)
"""
from pathlib import Path
import ast
import hashlib
import importlib
import importlib.util
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NB_DIR = ROOT / "notebooks/nuevo_experimento"
NOMBRES = ["01_exploracion_dataset", "02_auditoria_calidad", "03_limpieza_preprocesamiento", "04_preparacion_datos",
           "05_diseno_entrenamiento_cnn", "06_evaluacion_inicial", "07_auditoria_experimental", "08_nueva_arquitectura_cnn",
           "09_evaluacion_comparacion", "10_importancia_variables", "11_verificacion_arquitectura", "12_analisis_final"]
DOCS = ["datasheet_cardio_dataset", "model_card_cnn", "protocolo_experimental", "reproducibilidad", "checklist_neurips", "eje_logico"]
resultados, fallos = [], []


def comprobar(nombre, condicion, detalle=""):
    resultados.append((nombre, bool(condicion), detalle))
    if not condicion:
        fallos.append(nombre)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def notebooks():
    import nbformat
    comprobar("secuencia de notebooks = 01..12 exactos", sorted(p.stem for p in NB_DIR.glob("*.ipynb")) == NOMBRES)
    patron_abs = re.compile(r"[A-Za-z]:[\\/]{1,2}(?:Users|UNIVERSIDAD)", re.I)
    for n in NOMBRES:
        nb = nbformat.read(NB_DIR / f"{n}.ipynb", as_version=4)
        nbformat.validate(nb)
        texto = (NB_DIR / f"{n}.ipynb").read_text(encoding="utf-8")
        comprobar(f"{n}: sin rutas absolutas", not patron_abs.search(texto))
        comprobar(f"{n}: sin errores en salidas",
                  not any(o.output_type == "error" for c in nb.cells if c.cell_type == "code" for o in c.outputs))
        for i, c in enumerate(nb.cells):
            if c.cell_type != "code":
                continue
            arbol = ast.parse(c.source)
            for nodo in ast.walk(arbol):
                if isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Attribute) and nodo.func.attr in {"fit", "fit_generator", "train_on_batch"}:
                    dueno = nodo.func.value
                    nombre_dueno = dueno.id if isinstance(dueno, ast.Name) else (dueno.func.id if isinstance(dueno, ast.Call) and isinstance(dueno.func, ast.Name) else "")
                    permitido = nombre_dueno in {"scaler", "MinMaxScaler"} or (n.startswith("10_") and nombre_dueno == "tree")
                    comprobar(f"{n}[celda {i}]: sin ajuste de modelos activo", permitido, f"{nombre_dueno}.{nodo.func.attr}")
                if isinstance(nodo, ast.ImportFrom) and nodo.module and nodo.module.startswith("src"):
                    mod = importlib.import_module(nodo.module)
                    faltan = [a.name for a in nodo.names if not hasattr(mod, a.name)]
                    comprobar(f"{n}[celda {i}]: imports de {nodo.module} existen", not faltan, str(faltan))
                if isinstance(nodo, ast.Import):
                    for a in nodo.names:
                        comprobar(f"{n}: módulo {a.name} disponible", importlib.util.find_spec(a.name.split(".")[0]) is not None)
            comprobar(f"{n}[celda {i}]: no calcula Kappa", "cohen_kappa" not in c.source)
    nb9 = (NB_DIR / "09_evaluacion_comparacion.ipynb").read_text(encoding="utf-8")
    comprobar("09: EJECUTAR_ENTRENAMIENTO = False por defecto", "EJECUTAR_ENTRENAMIENTO = False" in nb9)


def integridad_historica():
    manifest = json.loads((ROOT / "docs/respaldo_reorganizacion.json").read_text(encoding="utf-8"))
    malos = [r for r, h in manifest["archivos_conservados"].items() if sha(ROOT / r) != h]
    comprobar(f"artefactos históricos intactos ({len(manifest['archivos_conservados'])})", not malos, str(malos))
    malos = [r for r, i in manifest["notebooks_originales"].items() if sha(ROOT / i["respaldo"]) != i["sha256"]]
    comprobar("respaldos de notebooks intactos", not malos, str(malos))


def datos_y_particiones():
    import numpy as np
    import pandas as pd
    from src.experimento import ORIGINAL, RESULTADOS, cargar_datos, reglas_calidad, verificar_predicciones, verificar_configuracion
    from src import protocolo as P
    o = cargar_datos(ORIGINAL)
    r = reglas_calidad(o)
    comprobar("original: 70 000 x 13, 0 nulos, 0 duplicados exactos",
              o.shape == (70000, 13) and o.isna().sum().sum() == 0 and o.duplicated().sum() == 0)
    comprobar("incumplimientos por criterio", r.sum().tolist() == [0, 53, 7, 229, 1012, 1236])
    comprobar("excluidos 1 385 / limpio 68 615", int(r.any(axis=1).sum()) == 1385 and int((~r.any(axis=1)).sum()) == 68615)
    limpio = o[~r.any(axis=1)]
    comprobar("limpio por clase 34 670 / 33 945", limpio.cardio.value_counts().sort_index().tolist() == [34670, 33945])
    muestra = P.cargar_muestra()
    comprobar("muestra 15 000 (7 579 / 7 421) reconstruible", muestra.cardio.value_counts().sort_index().tolist() == [7579, 7421])
    ids = P.verificar_particiones(muestra)
    comprobar("particiones 10 500/2 250/2 250 sin intersección", [len(ids[k]) for k in ids] == [10500, 2250, 2250])
    partes = P.cargar_particiones()
    comprobar("particiones estratificadas (±1 registro)",
              abs(partes["validation"].cardio.sum() - partes["test"].cardio.sum()) <= 1)
    M = P.preparar_matrices(guardar_scaler=False)
    comprobar("scaler ajustado solo con train (min=0, max=1 en train)",
              bool(np.allclose(M["X_train"].min(0), 0) and np.allclose(M["X_train"].max(0), 1)))
    comprobar("id y cardio no están en X", M["X_train"].shape[1] == 11)
    # históricos sin alterar
    A = pd.read_csv(RESULTADOS / "tablas/metricas_nueva_cnn.csv").valor.round(6).tolist()
    B = pd.read_csv(RESULTADOS / "tablas/metricas_evaluacion.csv").Valor.round(6).tolist()
    comprobar("métricas históricas A", A == [0.712444, 0.716141, 0.693621, 0.704701, 0.775738])
    comprobar("métricas históricas B", B == [0.731111, 0.732601, 0.718778, 0.725624, 0.788458])
    _, matriz = verificar_predicciones()
    comprobar("matriz de confusión histórica B", matriz.tolist() == [[845, 292], [313, 800]])
    comprobar("arquitectura guardada = 34 529", int(verificar_configuracion().parametros.sum()) == 34529)
    return P, partes


def resultados_finales(P):
    import pandas as pd
    ruta = P.FINAL / "metricas_por_ejecucion.csv"
    if not ruta.exists():
        comprobar("resultados finales", False, "PENDIENTE DE RESULTADO FINAL")
        return
    runs = pd.read_csv(ruta)
    test = runs[runs.particion == "test"]
    comprobar("n por modelo = CNN 5, RF 5, LogReg 1", test.groupby("modelo").size().to_dict() == {"CNN": 5, "LogisticRegression": 1, "RandomForest": 5})
    test_ids = pd.read_csv(P.PARTICIONES / "test_ids.csv").id.to_numpy()
    ok = True
    for f in (P.FINAL / "predicciones").glob("pred_test_*.csv"):
        p = pd.read_csv(f)
        modelo, seed = f.stem.replace("pred_test_", "").split("_seed")
        fila = test[(test.modelo == modelo) & (test.semilla == int(seed))].iloc[0]
        m = P.metricas_binarias(p.y_true, p.prob)
        ok &= bool((p.id.to_numpy() == test_ids).all() and all(abs(fila[k] - m[k]) < 1e-9 for k in P.METRICAS))
    comprobar("métricas finales = recalculadas desde predicciones; mismo test", ok)
    comprobar("parámetros de cada CNN = 34 529", test[test.modelo == "CNN"].parametros.eq(34529).all())
    cfg = json.loads((P.FINAL / "config_y_entorno.json").read_text(encoding="utf-8"))
    comprobar("hash de test_ids coincide con el registrado", cfg["sha256"]["test_ids"] == sha(P.PARTICIONES / "test_ids.csv"))
    comprobar("modelos finales guardados (5)", len(list((P.FINAL / "modelos").glob("modelo_cnn_final_seed*.keras"))) == 5)


def arquitectura_tf():
    if importlib.util.find_spec("tensorflow") is None:
        comprobar("TensorFlow disponible para construir la CNN", False, "no instalado en este intérprete (use .venv)")
        return
    from src.experimento import construir_cnn
    m = construir_cnn()
    comprobar("construir_cnn(): 34 529 parámetros en [30 000, 50 000]", m.count_params() == 34529 and 30000 <= m.count_params() <= 50000)


def documentos():
    for d in DOCS:
        comprobar(f"docs/{d}.md existe y no está vacío", (ROOT / "docs" / f"{d}.md").is_file() and (ROOT / "docs" / f"{d}.md").stat().st_size > 500)
    for d in DOCS:
        t = (ROOT / "docs" / f"{d}.md").read_text(encoding="utf-8")
        comprobar(f"docs/{d}.md: sin rutas absolutas", not re.search(r"[A-Za-z]:[\\/]{1,2}(?:Users|UNIVERSIDAD)", t, re.I))
    for f in ["main.tex", "bibliografia.bib"]:
        comprobar(f"articulo/articulo_propio/{f}", (ROOT / "articulo/articulo_propio" / f).is_file())
    comprobar("articulo/articulo_propio/figuras/", (ROOT / "articulo/articulo_propio/figuras").is_dir())


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    notebooks()
    integridad_historica()
    P, _ = datos_y_particiones()
    resultados_finales(P)
    arquitectura_tf()
    documentos()
    for nombre, ok, detalle in resultados:
        if not ok:
            print(f"FALLA  {nombre} {detalle}")
    print(f"\n{sum(ok for _, ok, _ in resultados)}/{len(resultados)} comprobaciones satisfactorias")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
