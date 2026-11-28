# Reproducibilidad

Todas las rutas son **relativas a la raíz del proyecto** (la carpeta que contiene `README.md`).
Los comandos se muestran para PowerShell en Windows; en otros sistemas cambia solo la activación del entorno.

## 0. Entorno de referencia

| Componente | Valor |
|---|---|
| Python | 3.11.9 |
| TensorFlow / Keras | 2.21.0 / 3.15.1 (CPU) |
| NumPy / pandas / scikit-learn / SciPy / Matplotlib | 2.1.3 / 2.2.3 / 1.6.1 / 1.15.1 / 3.9.4 |
| Hardware | Intel Core i5-4590 (4 núcleos), 15,9 GB RAM, sin GPU |
| Sistema | Windows 11 Pro, build 10.0.26100 (Python lo reporta como «Windows 10») |

El **Python global puede ser otro** (p. ej. 3.14, sin TensorFlow): use el del entorno virtual del proyecto.

## 1. Crear el entorno

```powershell
python -m venv .venv                 # el proyecto se ejecutó con Python 3.11.9
.\.venv\Scripts\Activate.ps1
```

## 2. Instalar dependencias

```powershell
pip install -r requirements.txt      # versiones fijadas
```

El cuaderno 11 comprueba que las versiones instaladas coinciden con `requirements.txt`.

## 3. Obtener el dataset

`data/nuevo_dataset/cardio_train.csv` ya está en el repositorio (separador `;`). Verifique su integridad:

```powershell
python -c "import hashlib,pathlib;print(hashlib.sha256(pathlib.Path('data/nuevo_dataset/cardio_train.csv').read_bytes()).hexdigest())"
# esperado: 21a705d23381b0dfd6a6416da701b490744f1fc3b47e9ff3db3968c420ffa10c
```

La procedencia y licencia del dataset están **pendientes de verificación documental** (`docs/datasheet_cardio_dataset.md`).

## 4. Ejecutar la auditoría

Notebooks `01`, `02` y `03` en `notebooks/nuevo_experimento/` (solo lectura; no entrenan). Producen, por ejemplo, los
1 385 registros excluidos (1,98 %) y verifican `resultados/nuevo_experimento/cardio_limpio.csv` sin sobrescribirlo.

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/nuevo_experimento/02_auditoria_calidad.ipynb
```

## 5. Crear las particiones

Notebook `04_preparacion_datos.ipynb`, o directamente:

```powershell
python -c "from src import protocolo as P; print(P.asegurar_particiones())"
```

Escribe `resultados/nuevo_experimento/particiones/{train,validation,test}_ids.csv` solo si no existen; si existen, verifica que son idénticos y **no** los reemplaza. El scaler (`MinMaxScaler`, ajustado solo con train) se guarda en `particiones/scaler_minmax_train.{json,joblib}`.

## 6. Entrenar los baselines

Regresión logística y Random Forest se entrenan dentro del mismo script que la CNN (sección 7), con las mismas matrices escaladas y las mismas particiones. Para ejecutar solo los baselines desde Python:

```powershell
python -c "from src import protocolo as P; P.ejecutar_experimento_final(modelos=('LogisticRegression','RandomForest'))"
```

## 7. Entrenar la CNN (multisemilla)

```powershell
python scripts/entrenar_experimento_final.py --confirmar-entrenamiento
```

- Costo: ≈ 3 min por semilla (≈ 15 min en total) en CPU.
- Semillas: `[42, 123, 2026, 7, 99]`. Operaciones deterministas de TensorFlow activadas.
- **No reemplaza** resultados: si `resultados/nuevo_experimento/final/metricas_por_ejecucion.csv` existe, solo completa las ejecuciones faltantes. Para repetir desde cero, mueva o renombre manualmente `final/` (no se borra automáticamente).
- Sin la bandera `--confirmar-entrenamiento` el script **no entrena**.

Salidas: `final/metricas_por_ejecucion.csv`, `final/resumen_{test,validation}.csv`, `final/historiales/`, `final/predicciones/` (con `id`), `final/modelos/modelo_cnn_final_seed{S}.keras`, `final/config_y_entorno.json` (versiones, hardware y SHA-256 de entradas).

## 8. Evaluar

Notebook `09_evaluacion_comparacion.ipynb`: deja `EJECUTAR_ENTRENAMIENTO = False` y lee los resultados guardados. Recalcula las métricas desde las predicciones guardadas, verifica que todos los modelos usan el mismo test y genera la tabla con media, desviación estándar, n e IC 95 %, y la comparación pareada (`final/comparacion_pareada.csv`).

## 9. Reproducir figuras y tablas

| Producto | Notebook | Salida |
|---|---|---|
| Distribuciones, Q1/Q3/RIC | 01 | en el propio cuaderno |
| Tabla de incumplimientos, chi-cuadrado, V de Cramér | 02, 03 | en el propio cuaderno |
| Particiones y chequeos de fuga | 04 | `particiones/` |
| Arquitectura y 34 529 parámetros | 05, 08, 11 | `figuras/reorganizacion/` (no se reescribe lo existente) |
| Resultados finales, ROC, curvas | 09 | `final/figuras/`, `final/*.csv` |
| Versiones, hashes, hardware | 11 | en el propio cuaderno |
| Análisis y conclusiones | 12 | en el propio cuaderno |

Ejecutar todos los notebooks en orden:

```powershell
cd notebooks/nuevo_experimento
Get-ChildItem *.ipynb | Sort-Object Name | ForEach-Object { jupyter nbconvert --to notebook --execute --inplace $_.Name }
cd ../..
```

## 10. Verificación automática sin entrenar

```powershell
python scripts/verificar_proyecto.py
```

Comprueba JSON válido de los notebooks, ausencia de rutas absolutas, ausencia de `fit` activo en los notebooks, arquitectura = 34 529 parámetros, integridad de los artefactos históricos, particiones y consistencia de los resultados finales.

## 11. Qué está verificado y qué no

- **Verificado:** reconstrucción exacta de la muestra de 15 000; ausencia de intersección de IDs; el scaler se ajusta solo con train; las métricas finales se recalculan desde las predicciones guardadas; los 5 modelos finales se cargan, tienen 34 529 parámetros y reproducen sus predicciones de test (diferencia máx. ≈ 3·10⁻⁸).
- **Reentrenamiento de la semilla 42** en el mismo entorno: mismas 20 épocas, misma ROC-AUC (0,7690) y probabilidades de test con diferencia máxima 3·10⁻⁸ (`final/verificacion_reproducibilidad_seed42.json`).
- **No garantizado:** igualdad bit a bit en otro hardware, sistema operativo o versión de TensorFlow/Keras. Con un entorno distinto, espere resultados similares, no idénticos.
- **No reproducibles:** los experimentos históricos A y B (no guardaron IDs de partición ni scaler; A tampoco predicciones). Se conservan como evidencia preliminar.
- **Pendiente:** licencia, URL y cita original del dataset.

## 12. Advertencia sobre los generadores antiguos

Los `crear_notebook_*.py` de la raíz y `scripts/reorganizar_experimento.py` pertenecen a la numeración anterior y **pueden sobrescribir los notebooks actuales**. No ejecutarlos.
