# Checklist de reproducibilidad y reporte (estilo NeurIPS)

Estado al 2026-11-28. `[x]` = existe evidencia verificable en el repositorio; `[ ]` = pendiente o no
aplicable todavía. Cada marca apunta a su evidencia. No se marca lo que no está realmente completo.

## Datos

- [x] Dataset descrito (variables, tipos, tamaño, balance) — `docs/datasheet_cardio_dataset.md`, notebooks 01–02
- [x] Criterios de limpieza y exclusiones cuantificados (1 385; 1,98 %) — notebooks 02–03
- [x] Particiones documentadas y reproducibles (IDs exactos, 70/15/15) — `resultados/nuevo_experimento/particiones/`, notebook 04
- [x] Prevención de fuga: scaler solo con train, intersección de IDs = 0, patrones compartidos informados — notebook 04
- [x] Test congelado y evaluado una vez por ejecución — `docs/protocolo_experimental.md`, notebook 09
- [x] Technical Validation (faltantes, duplicados, extremos, balance, asociación con chi² y V de Cramér) — notebook 02
- [ ] **Fuente original citada con autoría, URL y fecha de acceso** — Pendiente de verificación documental
- [ ] **Licencia del dataset confirmada** — Pendiente de verificación documental
- [ ] Consentimiento / anonimización documentados por la fuente — no verificable con el repositorio
- [x] Limitación declarada: no hay anotaciones individuales; no se calcula Kappa — notebook 02, datasheet

## Modelo y código

- [x] Arquitectura completa y parámetros (34 529) — `docs/model_card_cnn.md`, notebooks 05, 08, 11
- [x] Código disponible — `src/`, `scripts/`, `notebooks/nuevo_experimento/`
- [x] Hiperparámetros fijados y declarados antes del experimento — `docs/protocolo_experimental.md`
- [x] Sin búsqueda de hiperparámetros con el test — protocolo; baselines no ajustados
- [x] Semillas documentadas — `[42, 123, 2026, 7, 99]`
- [x] Versiones de software y hardware registradas — notebook 11, `final/config_y_entorno.json`
- [x] Dependencias fijadas — `requirements.txt` (el cuaderno 11 comprueba la coincidencia)
- [x] Instrucciones paso a paso con rutas relativas — `docs/reproducibilidad.md`
- [x] Hashes de datos, particiones y modelos — notebook 11
- [x] Modelos entrenados guardados sin sobrescribir los históricos — `final/modelos/`, `modelo_nueva_cnn.keras` intacto

## Evaluación

- [x] Baselines bajo las mismas particiones (regresión logística, Random Forest) — notebook 09
- [x] Varias ejecuciones independientes de la CNN (n = 5) — `final/metricas_por_ejecucion.csv`
- [x] Media, desviación estándar, n e IC 95 % reportados — notebook 09, `final/resumen_test.csv`
- [x] Criterio de comparación fijado antes de ver resultados — protocolo, sección 10
- [x] Resultado negativo/neutro reportado sin forzar una conclusión positiva — notebook 12
- [x] Métricas recalculadas desde predicciones guardadas — notebook 09
- [x] Comprobación de reproducibilidad por reentrenamiento (semilla 42) — `final/verificacion_reproducibilidad_seed42.json`
- [ ] Varias **particiones** (validación cruzada repetida) — no realizado; partición única (limitación)
- [ ] Hiperparámetros afinados para todos los modelos con train/validation — no realizado
- [ ] Contrastes estadísticos con corrección por comparaciones múltiples — no realizado (criterio descriptivo/bootstrap pre-especificado)
- [ ] Calibración y análisis por subgrupos — no realizado
- [ ] Validación externa — no realizada

## Resultados históricos

- [x] Experimentos A y B conservados sin modificar y etiquetados como preliminares — notebooks 06–07, model card
- [x] Limitaciones de A y B declaradas (cambios simultáneos; fuga parcial por scaler en B) — notebook 07
- [x] No se atribuye la mejora A→B a MinMaxScaler — notebooks 06, 07, 09

## Declaraciones y ética

- [x] Limitaciones declaradas — notebook 12, datasheet, model card
- [x] Amenazas a la validez — notebook 12
- [x] Uso previsto y no previsto — model card, datasheet
- [ ] Revisión ética/institucional del uso de datos de salud — no documentada

## Artículo

- [x] Estructura LaTeX preparada, sin resultados inventados — `articulo/articulo_propio/`
- [ ] Texto final con resultados, discusión y referencias verificadas — pendiente (Semanas 12–13)
- [ ] Bibliografía verificada contra las fuentes originales — pendiente
- [ ] Comparación con antecedentes: solo cualitativa; el artículo semilla usa otro dataset/protocolo
