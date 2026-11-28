# Protocolo experimental definitivo

**Estado:** fijado el 2026-11-28, **antes** de ejecutar el experimento multisemilla final.
Cualquier cambio posterior a la observación de resultados debe registrarse como
desviación en la sección 16, sin borrar el texto original.

Documentos relacionados: `datasheet_cardio_dataset.md`, `model_card_cnn.md`,
`reproducibilidad.md`, `eje_logico.md`, `checklist_neurips.md`.

## 1. Pregunta de investigación

> ¿Mantiene una 1D-CNN de complejidad paramétrica reducida (34 529 parámetros) una capacidad
> discriminativa comparable a la de modelos baseline clásicos para clasificar la presencia de
> enfermedad cardiovascular (`cardio`) a partir de 11 variables clínicas y de estilo de vida,
> bajo un protocolo reproducible y una comparación justa sobre los mismos datos?

## 2. Hipótesis

- **H0:** la ROC-AUC media en test de la CNN no difiere de la de cada baseline.
- **H1:** la ROC-AUC media en test de la CNN difiere de la de al menos un baseline (en cualquier sentido).

No se pre-especifica que la CNN deba ser superior. Un resultado en el que un baseline iguale
o supere a la CNN es admisible y se reportará tal cual.

## 3. Unidad experimental y alcance

- **Unidad de observación:** registro del dataset (identificado por `id`, único). El dataset no
  documenta si un mismo paciente puede aparecer más de una vez; se informan las coincidencias de
  contenido entre particiones (24 filas repetidas sin `id` en el original) sin eliminarlas.
- **Unidad de réplica:** ejecución = (modelo, semilla).
- **Alcance de la inferencia:** variabilidad por inicialización/orden de minibatches y por
  semilla del bosque. **No** se re-muestrean particiones: hay una única partición fija 70/15/15.

## 4. Datos

| Etapa | Registros | cardio=0 | cardio=1 |
|---|---:|---:|---:|
| Original (`data/nuevo_dataset/cardio_train.csv`) | 70 000 | 35 021 | 34 979 |
| Limpio (criterios operacionales) | 68 615 | 34 670 | 33 945 |
| Muestra experimental (estratificada, `random_state=42`) | 15 000 | 7 579 | 7 421 |

Criterios operacionales de consistencia utilizados para este experimento (no son límites
médicos universales): edad 18–100 años; altura 120–220 cm; peso 30–250 kg; `ap_hi` 70–250;
`ap_lo` 40–200; `ap_hi > ap_lo`. Se excluyen 1 385 registros (1,98 %).

Predictores (11): `age` (en años = días/365,25), `gender`, `height`, `weight`, `ap_hi`, `ap_lo`,
`cholesterol`, `gluc`, `smoke`, `alco`, `active`. `id` se conserva para trazabilidad y **no** es
predictor. Objetivo: `cardio`.

## 5. Particiones

Estratificadas por `cardio`, `random_state=42`, primero dividir y luego preprocesar:

| Partición | Registros | Uso |
|---|---:|---|
| Train | 10 500 (70 %) | ajuste de pesos/árboles y del scaler |
| Validation | 2 250 (15 %) | solo `EarlyStopping` de la CNN; no se usa para ajustar baselines |
| Test | 2 250 (15 %) | **congelado**; una única evaluación por ejecución |

Los IDs exactos están en `resultados/nuevo_experimento/particiones/{train,validation,test}_ids.csv`.
No se usa `validation_split` de Keras. El test no se utiliza para elegir hiperparámetros,
umbral, época ni modelo.

## 6. Preprocesamiento

`MinMaxScaler` ajustado **solo con X_train** y aplicado (`transform`, sin refit) a validation y test.
Mismas matrices escaladas para los tres modelos (en el bosque el escalado monótono no altera el
ajuste; se mantiene por equivalencia de preprocesamiento). Para la CNN, la entrada es `(n, 11, 1)`.
El escalador se guarda en `particiones/scaler_minmax_train.{joblib,json}`.

La elección de MinMaxScaler es una decisión previa de protocolo (coherente con el procedimiento
sin fuga descrito en el notebook 04); **no** se afirma que sea superior a StandardScaler.

## 7. Tratamientos (modelos)

Hiperparámetros fijados a priori; **no hay búsqueda de hiperparámetros** para ningún modelo.

| Modelo | Configuración fija |
|---|---|
| Regresión logística | `LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000)`. Determinista: n = 1 |
| Random Forest | `RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=1, random_state=semilla)` |
| 1D-CNN propuesta | Arquitectura oficial sin cambios (34 529 parámetros): Input(11,1) → Conv1D(32,3,same,relu) → Conv1D(96,3,same,relu) → GlobalAveragePooling1D → Dense(256,relu) → Dropout(0,30) → Dense(1,sigmoid). Adam (lr 0,001), `binary_crossentropy`, batch 32, máx. 100 épocas, `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)`, validación = partición Validation |

## 8. Semillas y repeticiones

`SEEDS = [42, 123, 2026, 7, 99]` (n = 5 para CNN y Random Forest). La regresión logística es
determinista y se reporta con n = 1, sin desviación estándar ni IC: no se simula variabilidad
inexistente. Semilla de TensorFlow/Keras fijada con `keras.utils.set_random_seed(semilla)` y
operaciones deterministas (`enable_op_determinism`).

## 9. Métricas

Umbral de clasificación 0,5. Clase positiva: `cardio=1`.
Accuracy, Precision, Recall, F1 (clase positiva) y ROC-AUC (con probabilidades).
**Métrica primaria:** ROC-AUC (independiente del umbral). Las demás son secundarias.
Para cada modelo y métrica: **media, desviación estándar muestral (ddof = 1), n e IC 95 %**
(t de Student con n−1 g. l.). Complementos: IC de Wilson para accuracy (muestreo del test,
n = 2 250) e IC bootstrap percentil (2 000 remuestreos del test) de la ROC-AUC y de las
diferencias pareadas, con la ejecución de semilla 42.

## 10. Criterio de comparación (fijado antes de ver resultados)

Una diferencia entre dos modelos se declara **respaldada** solo si se cumplen ambas condiciones:

1. Los IC 95 % por semilla de la ROC-AUC media no se solapan (si un modelo tiene n = 1, su valor
   único se compara contra el IC del otro modelo).
2. El IC bootstrap pareado de la diferencia de ROC-AUC (semilla 42) excluye 0.

Si no se cumplen ambas: «sin evidencia suficiente de diferencia». Las diferencias de métricas
secundarias se describen, sin inferencia. No se declara equivalencia sin un margen
pre-especificado; no se fija uno. No se hacen contrastes múltiples con valores p.

## 11. Hardware y software previstos

CPU Intel Core i5-4590 (4 núcleos), 16 GB de RAM, Windows 11 Pro, sin GPU (TensorFlow en CPU).
Python 3.11.9 (`.venv`), TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.1.3, pandas 2.2.3,
scikit-learn 1.6.1, SciPy 1.15.1. El entorno efectivo se registra en
`resultados/nuevo_experimento/final/config_y_entorno.json`.

## 12. Criterios de exclusión

- De datos: los criterios operacionales de la sección 4 (aplicados antes de muestrear).
- De ejecuciones: **ninguna ejecución se descarta por su resultado.** Solo se repetiría una
  ejecución por fallo técnico verificable (interrupción), con la misma semilla, y se reportaría.

## 13. Artefactos y trazabilidad

Salidas en rutas nuevas: `resultados/nuevo_experimento/final/` (métricas por ejecución, resúmenes,
historiales, predicciones de test con `id`, modelos `modelo_cnn_final_seed{S}.keras`, entorno y
SHA-256 de entradas). Los artefactos históricos no se modifican.

## 14. Qué se declara conocido de antemano (riesgos)

- La arquitectura oficial se eligió tras dos experimentos históricos cuyas particiones de prueba
  se observaron; la nueva partición de test puede solaparse con registros usados entonces. Se
  declara posible sesgo optimista residual en favor de la CNN, no cuantificable.
- Los baselines no se ajustan por validación; la CNN usa Validation para detener el entrenamiento.
- Partición única: el IC refleja variabilidad entre semillas, no entre particiones.
- Posibles patrones repetidos entre particiones (se informan, no se eliminan).
- Sin validación externa. Las asociaciones no son causales.

## 15. Lo que este experimento NO pretende

No compara contra Honi y Szathmary (2024): otro dataset y protocolo. No atribuye efectos a
MinMaxScaler. No evalúa utilidad clínica ni calibración.

## 16. Desviaciones registradas

*(ninguna al momento de la redacción)*
