# Eje lógico de la investigación

Cadena **Pregunta → Objetivo → Método → Resultado → Conclusión**. La conclusión responde únicamente
lo que el experimento mide: no más.

```
Pregunta  →  Objetivo  →  Método  →  Resultado  →  Conclusión
```

## Eje principal

| Eslabón | Contenido |
|---|---|
| **Pregunta** | ¿Mantiene una 1D-CNN de complejidad paramétrica reducida (34 529 parámetros) una capacidad discriminativa comparable a la de modelos baseline para clasificar `cardio` a partir de 11 variables clínicas, bajo un protocolo reproducible y una comparación justa sobre los mismos datos? |
| **Objetivo** | Evaluar experimentalmente la CNN frente a regresión logística y Random Forest, con la misma muestra, las mismas particiones 70/15/15, el mismo test congelado y varias ejecuciones independientes. |
| **Método** | Auditoría y limpieza con criterios operacionales (1 385 excluidos); muestra estratificada de 15 000; particiones con IDs guardados; `MinMaxScaler` ajustado solo con train; CNN con arquitectura sin cambios y EarlyStopping sobre Validation; semillas `[42, 123, 2026, 7, 99]`; ROC-AUC como métrica primaria; media, DE, n e IC 95 %; criterio de comparación fijado antes de ejecutar (`docs/protocolo_experimental.md`). |
| **Resultado** | ROC-AUC en test: CNN 0,7769 ± 0,0047 (n = 5); Random Forest 0,7682 ± 0,0015 (n = 5); regresión logística 0,7730 (n = 1). Según el criterio pre-especificado, no hay evidencia suficiente de diferencia entre la CNN y cada baseline. La CNN es la más variable entre semillas. |
| **Conclusión** | En este dataset, con esta partición y estos hiperparámetros fijos, la CNN mantiene una capacidad discriminativa comparable a la de los baselines evaluados, sin demostrarse superior ni equivalente. **No** se concluye que sea mejor o peor en general, ni utilidad clínica, ni causalidad. |

## Sub-ejes (cada uno con su propio cierre)

| Pregunta | Objetivo | Método | Resultado | Conclusión permitida |
|---|---|---|---|---|
| ¿Son consistentes los datos? | Caracterizar calidad y consistencia | Notebooks 01–03; criterios operacionales | 1 385 excluidos (1,98 %); exclusión de 1,00 % vs 2,96 % por clase | Dataset utilizable tras limpieza, con un posible efecto de selección declarado |
| ¿Qué variables se asocian con `cardio`? | Describir asociación (no causal) | Chi² y V de Cramér; comparación por clase (notebook 02) | V más alta: `cholesterol` (≈ 0,22); mayores diferencias estandarizadas en `ap_hi` y `ap_lo` | Asociaciones estadísticas débiles a moderadas; sin causalidad |
| ¿Se puede evaluar sin fuga? | Fijar un protocolo sin contaminación del test | Notebook 04; IDs, scaler solo con train | 0 intersecciones de ID; 0 patrones compartidos con test | Protocolo sin fuga detectable de id/scaler; patrones repetidos informados |
| ¿Qué dicen los experimentos históricos? | Auditar A y B | Notebook 07 | Cambiaron varios factores a la vez; fuga parcial por scaler en B | No puede atribuirse la mejora A→B a MinMaxScaler; son preliminares |
| ¿Qué variables usa un árbol? | Análisis complementario | Notebook 10 | `ap_hi` y `age` dominan en el árbol | Descripción del árbol; **no** importancia de la CNN |

## Qué NO responde este eje

- Si la CNN supera al modelo de Honi y Szathmary (2024): otro dataset y protocolo; no comparable.
- Si MinMaxScaler es mejor que StandardScaler: no se probó bajo un protocolo controlado.
- Utilidad clínica, calibración, equidad por subgrupos y validación externa.
