# Model card: 1D-CNN para clasificación cardiovascular

Formato inspirado en *Model Cards for Model Reporting* (Mitchell et al., 2019).

## 1. Propósito

Evaluar experimentalmente si una 1D-CNN de complejidad paramétrica reducida mantiene capacidad
discriminativa comparable a baselines clásicos para clasificar `cardio` (presencia/ausencia de
enfermedad cardiovascular) a partir de 11 variables tabulares. Es un **modelo de investigación/docencia**.

## 2. Arquitectura (sin cambios entre experimentos)

```python
Sequential([
    Input(shape=(11, 1)),
    Conv1D(32, kernel_size=3, padding="same", activation="relu"),
    Conv1D(96, kernel_size=3, padding="same", activation="relu"),
    GlobalAveragePooling1D(),
    Dense(256, activation="relu"),
    Dropout(0.30),
    Dense(1, activation="sigmoid"),
])
```

| Capa | Parámetros |
|---|---:|
| Conv1D(32) | 128 |
| Conv1D(96) | 9 312 |
| GlobalAveragePooling1D | 0 |
| Dense(256) | 24 832 |
| Dropout | 0 |
| Dense(1) | 257 |
| **Total** | **34 529** (dentro del rango 30 000–50 000) |

## 3. Entradas y salida

- **Entrada:** tensor `(n, 11, 1)`: las 11 variables escaladas con `MinMaxScaler`, en el orden fijo
  `age, gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active` (la edad en años).
  El orden es una decisión de modelado; las variables **no** forman una serie temporal. `id` no es entrada.
- **Salida:** probabilidad de `cardio = 1`; clase predicha con umbral 0,5.

## 4. Datos

Muestra estratificada de 15 000 registros del dataset limpio (68 615 de 70 000), particiones 70/15/15
(10 500 / 2 250 / 2 250). Ver `docs/datasheet_cardio_dataset.md`.

## 5. Preprocesamiento y entrenamiento (experimento final)

`MinMaxScaler` ajustado **solo con train**. Adam (lr 0,001), `binary_crossentropy`, batch 32, máximo 100
épocas, `EarlyStopping(val_loss, patience=10, restore_best_weights=True)` con la partición Validation
explícita. Semillas `[42, 123, 2026, 7, 99]`. Test congelado, evaluado una vez por ejecución.

## 6. Resultados finales (test congelado, 2 250 casos, umbral 0,5)

Media ± desviación estándar entre 5 semillas [IC 95 % t, n−1 g. l.]. Fuente:
`resultados/nuevo_experimento/final/resumen_test.csv`.

| Modelo | n | ROC-AUC (primaria) | Accuracy | Precision | Recall | F1 |
|---|---:|---|---|---|---|---|
| 1D-CNN | 5 | 0,7769 ± 0,0047 [0,7711; 0,7827] | 0,7069 ± 0,0062 | 0,7110 ± 0,0114 | 0,6877 ± 0,0271 | 0,6988 ± 0,0107 |
| Random Forest | 5 | 0,7682 ± 0,0015 [0,7663; 0,7702] | 0,7101 ± 0,0040 | 0,7136 ± 0,0045 | 0,6916 ± 0,0046 | 0,7024 ± 0,0041 |
| Regresión logística | 1 | 0,7730 (determinista) | 0,7067 | 0,7258 | 0,6541 | 0,6881 |

**Lectura:** bajo el criterio de comparación fijado antes de ejecutar, no hay evidencia suficiente de
diferencia entre la CNN y los baselines (`final/comparacion_pareada.csv`). El IC refleja variabilidad
entre semillas, no el muestreo del test (IC bootstrap de la ROC-AUC de cada modelo ≈ ±0,02) ni la
variación entre particiones (hay una sola).

## 7. Resultados históricos (preliminares; otro protocolo; **no comparables** con la tabla anterior)

| Experimento | Scaler | Protocolo | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|
| A | StandardScaler | 70/15/15, 44 épocas | 0,712444 | 0,716141 | 0,693621 | 0,704701 | 0,775738 |
| B | MinMaxScaler | scaler ajustado sobre pool de 12 750 antes de `validation_split=0,20`; 66 épocas | 0,731111 | 0,732601 | 0,718778 | 0,725624 | 0,788458 |

Matriz de confusión de B (test de 2 250): real 0 → 845 / 292; real 1 → 313 / 800. Una sola ejecución cada
uno; cambiaron simultáneamente scaler, esquema de validación, tamaños, épocas y EarlyStopping, por lo que
**no se atribuye la diferencia al escalador**. En B, la validación influyó indirectamente en el scaler
(el test no). No se reescriben ni se presentan como resultado final.

## 8. Limitaciones

Partición única; sin validación externa; etiqueta sin verificación independiente; criterios de limpieza
operacionales; exclusión desbalanceada por clase; arquitectura fijada tras experimentos históricos que
observaron tests de la misma muestra (posible sesgo optimista residual); mayor variabilidad entre semillas
que el Random Forest; sin calibración ni análisis por subgrupos.

## 9. Uso previsto y no previsto

- **Previsto:** investigación reproducible y docencia sobre evaluación de modelos tabulares.
- **No previsto / desaconsejado:** apoyo a diagnóstico, triaje o decisión clínica; uso en poblaciones distintas
  a las del dataset sin validación; interpretación causal; interpretación de la importancia del árbol (cuaderno 10)
  como importancia de la CNN.

## 10. Reproducibilidad

Entorno: Python 3.11.9, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, CPU
Intel Core i5-4590 (sin GPU). Modelos: `resultados/nuevo_experimento/final/modelos/modelo_cnn_final_seed{S}.keras`
(SHA-256 en el cuaderno 11). El reentrenamiento de la semilla 42 reprodujo las mismas 20 épocas, la misma
ROC-AUC y probabilidades de test con diferencia máxima 3·10⁻⁸ (`final/verificacion_reproducibilidad_seed42.json`).
Instrucciones en `docs/reproducibilidad.md`.

## Referencias

- Mitchell, M. et al. (2019). Model cards for model reporting. *Proceedings of FAT\* '19*, 220–229.
