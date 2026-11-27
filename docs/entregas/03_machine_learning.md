# Entrega 03 — Machine Learning
## SCANIA Component X · Sistema de mantenimiento predictivo

> **Versión de la Entrega 03.** Los resultados corresponden a la ejecución real de `02_machine_learning_scania_v2.ipynb`, que conserva el Gold y las particiones del primer experimento (v1), corrige el aviso de convergencia de la regresión logística y unifica la precisión temporal del análisis de errores. No se ha consultado el test oficial del dataset.

## 1. Qué problema resuelve el modelo

El producto pretende ayudar al responsable de mantenimiento de una flota de vehículos industriales a priorizar inspecciones del componente X. Se plantea una clasificación binaria por vehículo e instante, cuyo objetivo es anticipar una **reparación observada dentro de las próximas 48 unidades temporales del dataset**. Las unidades temporales están anonimizadas y no se equiparan a horas o días. Una reparación observada no permite identificar de forma independiente el instante físico de una avería.

El modelo proporcionará una puntuación de riesgo y una alerta que apoyarán la revisión de vehículos. No pretende diagnosticar una avería concreta ni ordenar automáticamente una intervención.

## 2. Datos de entrada y salida

Se utiliza el Gold de la Entrega 02, revisado tras las observaciones docentes. Se seleccionaron aleatoriamente 5.000 vehículos del conjunto original de entrenamiento, con semilla 42, conservando su historial disponible. El Gold contiene 238.034 observaciones y 119 columnas. Se verificaron los cruces many-to-one, la unicidad vehículo-instante y los tiempos válidos. La muestra representa una primera aproximación; no garantiza generalización a otras flotas.

Los predictores son 105 lecturas operativas anonimizadas, `time_step` y ocho especificaciones categóricas (`Spec_0` a `Spec_7`). Son datos disponibles en el instante de predicción. Se excluyen `vehicle_id` (identificador empleado para las particiones), `in_study_repair`, `length_of_study_time_step`, `time_to_event_from_row`, `is_censored` y la propia etiqueta del conjunto de predictores. La información del evento futuro se usa exclusivamente para etiquetar retrospectivamente y evaluar.

La variable objetivo `repair_within_horizon` se construye a partir del tiempo restante entre la observación y el final del seguimiento, redondeado a diez decimales:

- Clase 1: reparación observada con tiempo restante mayor que cero y menor o igual que 48.
- Clase 0: reparación posterior al horizonte o seguimiento sin reparación de al menos 48 unidades.
- Desconocido: seguimiento sin reparación inferior a 48 unidades o información insuficiente.
- Excluido: observación en el instante de reparación.

| Etiqueta | Observaciones |
|---|---:|
| Positivas | 6.058 |
| Negativas | 189.297 |
| Seguimiento insuficiente | 42.679 |
| Otros desconocidos / instante de reparación | 0 |
| Total | 238.034 |

Se utilizan 195.355 observaciones etiquetadas, de las cuales el 3,10 % son positivas. No se confunde la ausencia de reparación observada con la certeza de no reparación futura. La exclusión de observaciones censuradas sin seguimiento suficiente puede introducir sesgo de selección; las lecturas anonimizadas también limitan su interpretación mecánica.

## 3. Baseline y selección de modelos

Se comparan tres enfoques:

- **DummyClassifier (`prior`):** referencia sin aprendizaje de predictores; asigna la prevalencia de entrenamiento como puntuación constante. Umbral 0,5.
- **Regresión logística:** referencia de aprendizaje relativamente sencilla e interpretable. Imputación numérica por mediana, escalado estándar y codificación one-hot de las especificaciones, previa imputación categórica por moda. Se utiliza `class_weight="balanced"` para dar peso a la clase minoritaria.
- **Random Forest:** modelo no lineal con 100 árboles, profundidad máxima 14, mínimo de 10 observaciones por hoja, ponderación balanceada y dos trabajos en paralelo. Se utiliza el mismo preprocesamiento salvo el escalado numérico. No se realiza una búsqueda masiva de hiperparámetros.

La regresión logística de v1 alcanzó el límite de 500 iteraciones con aviso de convergencia. La v2 eleva el límite a 2.000: la regresión logística terminó en 778 iteraciones, sin aviso de convergencia. En el equipo utilizado, los entrenamientos de regresión logística y Random Forest duraron 38,8 y 56,2 segundos, respectivamente. Son tiempos orientativos dependientes del hardware. El candidato se selecciona por Average Precision (AP) en validación. Los umbrales de los modelos de ML se seleccionan maximizando F2 en validación; ante empates se prioriza mayor precisión y después mayor umbral. Esta estrategia da más peso a detectar reparaciones, pero no equivale a una función de costes industriales validada.

## 4. Validación y evaluación

Se realiza una partición 70/15/15 por vehículo, estratificada según la existencia de alguna ventana positiva etiquetada. Ningún vehículo aparece en dos particiones. La imputación, codificación, escalado y entrenamiento se ajustan solo con train. La selección de modelo y umbral se realiza en validación antes de consultar el test interno de v1.

| Partición | Vehículos | Observaciones | Positivas | Vehículos con ventanas positivas |
|---|---:|---:|---:|---:|
| Train | 3.500 | 137.504 | 4.125 | 359 |
| Validación | 750 | 29.521 | 957 | 77 |
| Test | 750 | 28.330 | 976 | 77 |

Se prioriza AP porque la clase positiva es rara. ROC-AUC complementa la evaluación de discriminación; precision, recall, F1 y F2 evalúan el comportamiento al umbral fijado. Accuracy se presenta como referencia, no como criterio principal.

**Resultados de validación v2 (umbrales fijados en validación)**

| Modelo | Umbral | AP | ROC-AUC | Precision | Recall | F2 |
|---|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0,5000 | 0,0324 | 0,5000 | 0,0000 | 0,0000 | 0,0000 |
| Regresión logística | 0,5809 | 0,1271 | 0,7732 | 0,1068 | 0,5737 | 0,3061 |
| Random Forest | 0,2696 | 0,1341 | 0,8298 | 0,1122 | 0,6332 | 0,3284 |

**Resultados de test interno v2**

| Modelo | AP | ROC-AUC | Precision | Recall | F1 | F2 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0,0345 | 0,5000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,9655 |
| Regresión logística | 0,0910 | 0,6952 | 0,0759 | 0,3863 | 0,1269 | 0,2125 | 0,8168 |
| Random Forest | 0,1356 | 0,7726 | 0,1029 | 0,5359 | 0,1727 | 0,2910 | 0,8231 |

Random Forest vuelve a ser el candidato seleccionado por AP en validación (0,1341 frente a 0,1271 de la regresión logística). Su umbral se mantiene en 0,2696 (valor mostrado redondeado); los resultados de Random Forest no cambian respecto a v1. Su AP en test es aproximadamente 3,93 veces la del baseline. El baseline acierta el 96,55 % de las observaciones, pero no detecta ninguna positiva. Random Forest detecta una parte importante de las ventanas positivas, aunque con una precisión limitada: solo el 10,29 % de las observaciones que generan alerta corresponde a una reparación dentro del horizonte. La tasa de alertas por observación es del 17,94 %.

| Matriz de confusión de Random Forest v2 | Sin alerta | Con alerta |
|---|---:|---:|
| Negativo real | 22.795 | 4.559 |
| Positivo real | 453 | 523 |

Las alertas no son vehículos distintos: cada vehículo tiene múltiples observaciones. En test, 48 de 77 vehículos con ventanas positivas (62,34 %) se detectaron al menos una vez dentro de una ventana positiva. Entre los 673 vehículos con únicamente etiquetas negativas conocidas, 247 recibieron alguna falsa alerta (36,70 %). Estos indicadores son retrospectivos; no representan una política completa de alertas en tiempo real. No se evalúan las ventanas desconocidas.

El análisis de recall por proximidad de reparación de v1 dejó una observación positiva fuera de los intervalos debido a una posible discrepancia de precisión temporal. La v2 emplea el mismo cálculo redondeado que el target y verifica que se contabilicen todos los positivos y verdaderos positivos. La comprobación de v2 contabiliza las 976 observaciones positivas y las 523 detecciones correctas, sin dejar casos fuera de los intervalos.

| Tiempo restante hasta la reparación (unidades del dataset) | Positivos | Detectados | Recall |
|---|---:|---:|---:|
| (0, 8] | 204 | 119 | 58,33 % |
| (8, 16] | 148 | 93 | 62,84 % |
| (16, 32] | 317 | 180 | 56,78 % |
| (32, 48] | 307 | 131 | 42,67 % |
| Total | 976 | 523 | 53,59 % |

La detección es menor en la ventana más alejada de la reparación. El análisis sugiere que las señales pueden resultar más informativas cerca del evento, pero no muestra una progresión estrictamente monótona. No se trata de la antelación de la primera alerta de cada vehículo.

Las curvas y la matriz de confusión se generan en `results/machine_learning_v2/02_curvas_test.png` y `results/machine_learning_v2/03_matriz_confusion_test.png`, respectivamente.

Limitaciones: fuerte desbalance, volumen reducido respecto al conjunto original, falsos positivos numerosos, falsos negativos, falta de calibración de puntuaciones y ausencia de evaluación cronológica de despliegue. El test interno de v1 ya fue consultado; reutilizarlo para verificar v2 no constituye una nueva prueba independiente. Para mejoras posteriores se reservará una evaluación independiente y se estudiarán los conjuntos oficiales.

## 5. Decisión y uso en el producto

Con los resultados de v2, se elige Random Forest como candidato para un MVP experimental y supervisado de priorización de inspecciones, no como modelo industrial definitivo. Los resultados son suficientes para demostrar la viabilidad predictiva inicial y continuar con el diseño del frontal; no son suficientes para aprobar su uso operativo autónomo. El artefacto conserva `mvp_approved: false` hasta una validación adicional. La mejora frente al baseline justifica continuar, pero la tasa de falsas alertas y las reparaciones no detectadas impiden presentar el resultado como diagnóstico o automatizar decisiones de mantenimiento.

El frontal consumirá una puntuación de riesgo entre 0 y 1 y una alerta binaria basada en el umbral fijado en validación. No se interpretará la puntuación como probabilidad calibrada ni se establecerán categorías adicionales de riesgo sin justificación. La interfaz permitirá identificar y ordenar vehículos para su revisión, mostrando el horizonte y las limitaciones. Se mantendrá la decisión final bajo supervisión del responsable de mantenimiento.

El pipeline completo se exporta localmente en `models/scania_risk_candidate_v2.joblib` junto con las variables requeridas, el umbral y los metadatos de reproducibilidad (semilla, versiones de librerías, huella SHA-256 del Gold). El notebook comprueba que las puntuaciones de cinco observaciones coinciden tras volver a cargar el artefacto. No se requiere despliegue en esta entrega. Las mejoras previstas para el TFM son ampliar el número de vehículos, incorporar variables de evolución calculadas solo con lecturas presentes y pasadas, evaluar otros modelos tabulares y estudiar umbrales y calibración con una evaluación independiente.

### Reproducibilidad y referencias

- Gold: `data/processed/scania_gold.csv`, generado por `notebooks/01_preparacion_datos_scania_revisado.ipynb`.
- Experimento v1: `notebooks/02_machine_learning_scania.ipynb`; resultados en `results/machine_learning/`.
- Revisión v2 (referencia de esta entrega): `notebooks/02_machine_learning_scania_v2.ipynb`; resultados en `results/machine_learning_v2/`.
- Para reproducir: colocar los CSV originales según `data/README.md`, ejecutar el notebook de preparación revisado y después el notebook v2 desde la raíz del proyecto o `notebooks/`. La ejecución documentada utiliza Python 3.12.0, scikit-learn 1.8.0 y semilla 42. Las dependencias incluyen pandas, NumPy, matplotlib, scikit-learn y joblib.
- Evidencias generadas: `distribucion_target.csv`, `particiones.csv`, `estado_entrenamiento.csv`, `validacion_umbral_05.csv`, `validacion_modelos.csv`, `test_modelos.csv`, `resumen_errores.csv`, `recall_por_ventana.csv`, `metricas_vehiculo.csv`, `experimento.json` y las tres figuras PNG. El Gold y el modelo binario pueden mantenerse en local y regenerarse mediante los notebooks.
- Dataset original: https://researchdata.se/en/catalogue/dataset/2024-34/3 (CC BY 4.0).
- Artículo descriptivo: https://doi.org/10.1038/s41597-025-04802-6.
