# Cardio: clasificación de enfermedad cardiovascular con una 1D-CNN

Proyecto de **IS-481 Metodología de la Investigación Científica**. La secuencia principal está en
`notebooks/nuevo_experimento/` (01–12) y usa `data/nuevo_dataset/cardio_train.csv`: 70 000 registros,
13 columnas, 11 predictoras y objetivo `cardio`. El dataset anterior de 1 025 registros es histórico y no
forma parte del experimento principal.

**Pregunta:** ¿mantiene una 1D-CNN de 34 529 parámetros una capacidad discriminativa comparable a la de
baselines (regresión logística, Random Forest) bajo un protocolo reproducible y una comparación justa?
(`docs/eje_logico.md`).

## Estado del proyecto (2026-11-28)

| Semana | Evidencia |
|---|---|
| 09 Datos y reproducibilidad | `docs/datasheet_cardio_dataset.md`, particiones con IDs (`resultados/nuevo_experimento/particiones/`), cuadernos 01–04, `docs/reproducibilidad.md` |
| 10 Technical Validation | cuaderno 02 (chi-cuadrado, V de Cramér, exclusiones, balance, límites de las etiquetas) |
| 11 Evaluación experimental | `docs/protocolo_experimental.md` (fijado antes de ejecutar), cuadernos 05–09, `resultados/nuevo_experimento/final/` |
| 12–13 Artículo | `docs/eje_logico.md`, `docs/model_card_cnn.md`, `docs/checklist_neurips.md`, esqueleto en `articulo/articulo_propio/` (texto final **pendiente**) |

## Resultado del experimento final (test congelado, 2 250 casos)

ROC-AUC (métrica primaria), media ± DE entre semillas `[42, 123, 2026, 7, 99]`:
CNN 0,7769 ± 0,0047 (n = 5) · Random Forest 0,7682 ± 0,0015 (n = 5) · regresión logística 0,7730 (n = 1).
Con el criterio de comparación fijado de antemano, **no hay evidencia suficiente de diferencia** entre la CNN
y los baselines. Fuente: `resultados/nuevo_experimento/final/resumen_test.csv`; detalles y limitaciones en el
cuaderno 12.

## Secuencia

| Notebook | Responsabilidad |
|---|---|
| 01_exploracion_dataset | Estructura, clasificación de variables, estadísticos robustos (mediana, Q1, Q3, RIC), gráficos |
| 02_auditoria_calidad | Technical Validation: nulos, duplicados, extremos, exclusiones, asociación con `cardio` |
| 03_limpieza_preprocesamiento | 70 000 → 68 615 (1 385; 1,98 %), tabla de incumplimientos |
| 04_preparacion_datos | **Protocolo oficial**: muestra 15 000, particiones 70/15/15, IDs, scaler solo con train |
| 05_diseno_entrenamiento_cnn | Arquitectura explícita en TensorFlow/Keras, compilación y configuración (no entrena) |
| 06_evaluacion_inicial | Resultados **históricos/preliminares** A y B |
| 07_auditoria_experimental | Diferencias de protocolo A/B, fuga parcial, recomendaciones |
| 08_nueva_arquitectura_cnn | Arquitectura oficial, cálculo de parámetros, antecedente (Honi y Szathmary, 2024) |
| 09_evaluacion_comparacion | **Experimento final** multisemilla con baselines (entrenamiento solo si `EJECUTAR_ENTRENAMIENTO = True`) |
| 10_importancia_variables | Análisis complementario mediante árbol de decisión (no es importancia de la CNN) |
| 11_verificacion_arquitectura | Versiones, hardware, semillas, hashes, verificación de modelos |
| 12_analisis_final | Resultados, discusión, antecedentes, limitaciones, amenazas, conclusiones, trabajo futuro |

## Modelo

Input `(11,1)` → Conv1D(32, 3, same, ReLU) → Conv1D(96, 3, same, ReLU) → GlobalAveragePooling1D →
Dense(256, ReLU) → Dropout(0,30) → Dense(1, sigmoide). **34 529 parámetros** (rango exigido 30 000–50 000).

## Resultados históricos (preservados, preliminares)

Experimentos A (StandardScaler, 44 épocas; accuracy 0,7124, ROC-AUC 0,7757) y B (MinMaxScaler, 66 épocas;
accuracy 0,7311, ROC-AUC 0,7885) son ejecuciones únicas con protocolos distintos entre sí. En B el scaler se
ajustó antes de separar la validación interna (el test no se contaminó). **No se atribuye la diferencia al
escalador** y no son comparables con el experimento final (`notebooks/.../07_auditoria_experimental.ipynb`).

## Reproducir

Ver `docs/reproducibilidad.md`. Resumen (PowerShell, desde la raíz del proyecto):

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/verificar_proyecto.py                                   # comprobaciones sin entrenar
python scripts/entrenar_experimento_final.py --confirmar-entrenamiento # ≈15 min en CPU; no reemplaza resultados
```

Use el Python del entorno virtual (3.11.9): el Python global puede no tener TensorFlow.

## Preservación

- `notebooks/historico_dataset_1025/`: seis cuadernos históricos y sus copias originales.
- `notebooks/respaldo_nuevo_experimento_original/`: cuadernos nuevos originales con sus salidas.
- `docs/respaldo_reorganizacion.json`: hashes de los artefactos originales.
- Todos los datos, tablas, figuras, modelos y predicciones históricos se conservan; el experimento final
  escribe únicamente en rutas nuevas (`particiones/`, `final/`).
- Los generadores `crear_notebook_*.py` de la raíz y `scripts/reorganizar_experimento.py` pertenecen a la
  numeración anterior: **no ejecutarlos** (pueden sobrescribir los cuadernos actuales).

## Pendientes conocidos

Licencia, URL y cita del dataset (pendiente de verificación documental); varias particiones y validación
externa; texto final del artículo. Véase `docs/checklist_neurips.md`.
