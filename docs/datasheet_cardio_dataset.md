# Datasheet: `cardio_train.csv` (dataset cardiovascular)

Formato inspirado en *Datasheets for Datasets* (Gebru et al., 2021). Todo lo que no pudo
verificarse con los archivos del repositorio o con las fuentes citadas se marca como
**Pendiente de verificación documental**; no se ha completado con suposiciones. La procedencia y
la cita del dataset están confirmadas (sección 2); su licencia **no** está verificada.

## 1. Motivación

- **Uso en este proyecto:** clasificación binaria de presencia/ausencia de enfermedad cardiovascular
  (`cardio`) con una 1D-CNN y baselines, para el curso IS-481 Metodología de la Investigación Científica.
- **Motivación y financiamiento de los creadores originales:** Pendiente de verificación documental.
- **Quién lo reutiliza aquí:** equipo del proyecto Cardio, con fines académicos.

## 2. Fuente, versión y licencia

| Aspecto | Estado |
|---|---|
| Archivo | `data/nuevo_dataset/cardio_train.csv`, separador `;` |
| Identificación de versión | SHA-256 `21a705d23381b0dfd6a6416da701b490744f1fc3b47e9ff3db3968c420ffa10c` (el repositorio no registra otra versión) |
| Procedencia | *Cardiovascular Disease Dataset*, publicado por Svetlana Ulianova en Kaggle; identificador alternativo en OpenML (ID 45547). Ver «Fuente y procedencia» |
| Licencia | **No especificada / no verificada documentalmente en la fuente original consultada.** Ver «Licencia y redistribución» |
| Referencia original (cita) | Ulianova, S. (2019), Kaggle; respaldo bibliográfico: Padmanabhan et al. (2019). Ver «Cita recomendada del dataset» |
| Fecha de descarga de la copia local | No registrada en el repositorio; la copia se identifica por su SHA-256 |

### Fuente y procedencia

El conjunto utilizado corresponde al *Cardiovascular Disease Dataset* publicado por Svetlana Ulianova en Kaggle
(`https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset`) y disponible también mediante OpenML con el
identificador 45547. La copia utilizada en este proyecto se encuentra localmente en
`data/nuevo_dataset/cardio_train.csv`. El archivo contiene 70 000 registros, 11 variables predictoras, una variable
objetivo binaria (`cardio`) y un identificador (`id`).

La correspondencia con el dataset descrito en la literatura se verificó mediante:

- número de registros (70 000);
- nombres de variables;
- distribución de la variable objetivo (`cardio=0`: 35 021; `cardio=1`: 34 979);
- estructura de características.

Estas cantidades coinciden además con la descripción publicada por Padmanabhan et al. (2019), que describen el mismo
*Cardiovascular Disease Dataset* de 70 000 registros. El repositorio no conserva constancia de la fecha de descarga ni
de la versión publicada en Kaggle en ese momento; la versión local queda identificada por su SHA-256 (arriba).

### Identificador alternativo (OpenML)

- OpenML dataset ID: `45547`
- Nombre: `Cardiovascular-Disease-dataset`
- URL: `https://www.openml.org/d/45547`

OpenML se utiliza como referencia alternativa de acceso e identificación del conjunto; **no** se presenta como evidencia
de una licencia distinta ni de una versión distinta.

### Licencia y redistribución

No se identificó en la fuente original consultada una licencia explícita de redistribución que pueda atribuirse con
seguridad al archivo utilizado. Por esta razón, este proyecto no asigna al dataset una licencia específica y registra su
estado como:

**Licencia no especificada / no verificada documentalmente.**

- El dataset se utiliza con fines académicos y de investigación; esta situación no afecta el análisis académico realizado
  localmente.
- Sí limita las afirmaciones de redistribución del archivo original: la ausencia de una licencia explícita debe
  distinguirse de la ausencia de restricciones y no debe interpretarse automáticamente como autorización para
  redistribuir el archivo.
- No se afirma que el dataset sea de dominio público ni que su publicación en Kaggle (u OpenML) conceda por sí misma
  permiso de redistribución.
- Mientras no se verifique, conviene no republicar `cardio_train.csv` fuera del uso académico del proyecto y remitir a la
  fuente original para su obtención.

### Cita recomendada del dataset

> Ulianova, S. (2019). *Cardiovascular Disease Dataset*. Kaggle.
> `https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset`

Respaldo bibliográfico: Padmanabhan, M., Yuan, P., Chada, G., & Nguyen, H. V. (2019). Physician-Friendly Machine Learning:
A Case Study with Cardiovascular Disease Risk Prediction. *Journal of Clinical Medicine*, 8(7), 1050.
DOI `10.3390/jcm8071050`.

## 3. Composición

- **Instancias:** 70 000 registros; cada fila es un registro identificado por `id` (único). El dataset no documenta si una misma persona puede aparecer más de una vez.
- **Columnas (13):** `id`, 11 predictoras y `cardio`.
- **Valores faltantes:** 0. **Duplicados exactos:** 0 (con `id`). Si se ignora `id`, 24 filas tienen contenido repetido; un `id` distinto no garantiza otra persona. No se eliminan.
- **Variable objetivo `cardio`:** 0 = ausencia (35 021), 1 = presencia (34 979) en el original.

| Variable | Tipo | Rol | Unidad / codificación (según el archivo; significado de códigos no verificado en el repo) |
|---|---|---|---|
| `id` | identificador | trazabilidad, **no predictor** | entero único |
| `age` | numérica | predictor | días (se convierte a años con `/365,25` en la copia de modelado) |
| `gender` | categórica | predictor | códigos 1/2 |
| `height` | numérica | predictor | cm |
| `weight` | numérica | predictor | kg |
| `ap_hi` | numérica | predictor | presión arterial sistólica |
| `ap_lo` | numérica | predictor | presión arterial diastólica |
| `cholesterol` | ordinal | predictor | códigos 1 < 2 < 3 |
| `gluc` | ordinal | predictor | códigos 1 < 2 < 3 |
| `smoke` | binaria | predictor | 0/1 |
| `alco` | binaria | predictor | 0/1 |
| `active` | binaria | predictor | 0/1 |
| `cardio` | binaria | **objetivo** | 0/1 |

- **Cómo se obtuvieron las mediciones y la etiqueta** (autorreporte, examen, historia clínica, criterio diagnóstico): Pendiente de verificación documental.
- **Anotación:** el archivo trae `cardio` directamente. No hay anotaciones individuales por especialista ni adjudicación, por lo que **no se puede calcular acuerdo interanotador** (no se calcula ni se inventa un Kappa).

## 4. Preprocesamiento y limpieza

Criterios operacionales de consistencia utilizados para este experimento (no son límites médicos universales):

| Criterio | Incumplen |
|---|---:|
| `age` 18–100 años | 0 |
| `height` 120–220 cm | 53 |
| `weight` 30–250 kg | 7 |
| `ap_hi` 70–250 | 229 |
| `ap_lo` 40–200 | 1 012 |
| `ap_hi > ap_lo` | 1 236 |
| **Registros con ≥ 1 incumplimiento (excluidos)** | **1 385 (1,98 %)** |

Dataset limpio: **68 615** (cardio=0: 34 670; cardio=1: 33 945). La exclusión no es neutra por clase: 1,00 % de `cardio=0` y 2,96 % de `cardio=1`. Archivo derivado: `resultados/nuevo_experimento/cardio_limpio.csv` (SHA-256 `1b16299f4bc88de10920b9b84915d54e41cb036b9d84141e21a0e4b9c46f825d`), verificado fila por fila contra la aplicación de los criterios.

## 5. Muestra y particiones del experimento

- **Muestra estratificada:** 15 000 registros (cardio=0: 7 579; cardio=1: 7 421), `train_test_split(limpio, train_size=15000, stratify=cardio, random_state=42)`; archivo `resultados/nuevo_experimento/cardio_15000.csv` (SHA-256 `6b4ede7be0c90e639541f7944c0a2979bd6133179a52f4d175f4da40154e2636`), reconstruido y verificado.
- **Particiones estratificadas 70/15/15** (`random_state=42`), con IDs exactos en `resultados/nuevo_experimento/particiones/`:

| Partición | Registros | SHA-256 del archivo de IDs |
|---|---:|---|
| train | 10 500 | `6fdb3e780a3b7ecf2c53e79ffb2d632ec922a51dd6ec6b1d92b4bf73fdd15d7e` |
| validation | 2 250 | `903ebb6496b6a409a43d8c03cc3196c156e8b4d7aa06ea91048daf2a2c04a650` |
| test (congelado) | 2 250 | `d7ba196851d572454b63e15d18dd245a37ccd20624d1cc803feb3b7d4e99f1e1` |

- Intersecciones de `id` entre particiones: 0. Patrones de contenido compartidos (ignorando `id`): 1 entre train y validation; 0 con test.
- Scaler: `MinMaxScaler` ajustado solo con train (`particiones/scaler_minmax_train.{json,joblib}`).

## 6. Aspectos éticos y de privacidad

- Son datos de salud. El repositorio no documenta si el conjunto fue anonimizado ni bajo qué consentimiento se recolectó: **Pendiente de verificación documental.**
- No hay identificadores directos entre las columnas; `id` es un código sin significado conocido. **No se debe intentar reidentificar personas ni cruzar con otras fuentes.**
- La edad, el sexo y otras variables podrían producir rendimientos distintos por subgrupo; no se auditó equidad por subgrupos.
- El modelo no debe usarse para decisiones clínicas.

## 7. Limitaciones conocidas

1. Etiqueta `cardio` sin verificación independiente ni documentación de su definición.
2. Valores extremos o imposibles en `ap_hi`, `ap_lo`, `height`, `weight`; los criterios de exclusión son operacionales.
3. Exclusión desbalanceada por clase (posible efecto de selección).
4. Licencia de redistribución no verificada y población de origen no documentada en las fuentes consultadas: la
   generalización a otras poblaciones no está respaldada y no se afirman derechos de redistribución del archivo.
5. Códigos de `gender`, `cholesterol` y `gluc` sin diccionario verificado en el repositorio.
6. Sin validación externa.

## 8. Uso recomendado y no recomendado

- **Recomendado:** docencia y reproducción de este experimento de aprendizaje automático; comparación de modelos bajo el protocolo de `docs/protocolo_experimental.md`.
- **No recomendado:** diagnóstico o triaje clínico; decisiones de salud individuales; inferencia causal (las asociaciones son estadísticas); estimación de prevalencia poblacional; redistribuir el archivo original o derivados que lo contengan íntegro (licencia no verificada documentalmente); cualquier otro uso que requiera una licencia explícita.

## 9. Trazabilidad

| Elemento | Dónde |
|---|---|
| Exploración y auditoría | `notebooks/nuevo_experimento/01`–`03` |
| Muestra, particiones, scaler | cuaderno `04`, `src/protocolo.py`, `resultados/nuevo_experimento/particiones/` |
| Protocolo fijado antes del experimento | `docs/protocolo_experimental.md` |
| Resultados históricos preservados | `resultados/nuevo_experimento/` (hashes en `docs/respaldo_reorganizacion.json`) |
| Resultados del experimento final | `resultados/nuevo_experimento/final/` |

## Referencias

- Gebru, T. et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12), 86–92.
- Ulianova, S. (2019). *Cardiovascular Disease Dataset*. Kaggle. `https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset` (referencia original del dataset; licencia no especificada / no verificada documentalmente).
- Padmanabhan, M., Yuan, P., Chada, G., & Nguyen, H. V. (2019). Physician-Friendly Machine Learning: A Case Study with Cardiovascular Disease Risk Prediction. *Journal of Clinical Medicine*, 8(7), 1050. https://doi.org/10.3390/jcm8071050
- OpenML, dataset 45547 (*Cardiovascular-Disease-dataset*): `https://www.openml.org/d/45547` (referencia alternativa de acceso).
