# Component X — Fleet Maintenance Intelligence

**Memoria técnica del proyecto final**
Máster en Data Science e Inteligencia Artificial · Evolve Academy
**Autor:** Álvaro García Linares
**Versión del producto:** candidata v1.0.1 · revisión del 9 de diciembre de 2026
**Versión de distribución de referencia:** v1.0.0 · 8 de diciembre de 2026
**Entrega prevista:** 10 de diciembre de 2026

## Resumen ejecutivo

Component X es un producto académico de apoyo a la planificación del mantenimiento de vehículos industriales. A partir de lecturas operativas históricas y especificaciones anonimizadas, estima una puntuación de riesgo asociada a una reparación observada del componente X dentro de las siguientes 48 unidades temporales del dataset. El responsable de mantenimiento puede consultar una flota, priorizar alertas, organizar inspecciones según su capacidad y registrar el resultado de las actuaciones. No se pretende diagnosticar una avería concreta ni automatizar decisiones de seguridad.

El proyecto evoluciona desde un experimento inicial con 5.000 vehículos hasta un flujo que procesa las 1.122.452 lecturas de los 23.550 vehículos del conjunto original de entrenamiento de Scania. Se introducen 212 variables temporales adicionales y se comparan cinco candidatos sobre una validación común. El modelo elegido, LightGBM temporal regularizado, obtiene en una evaluación independiente una precision del 16,87 %, recall del 35,90 % y Average Precision de 0,1748. Frente al Random Forest v2, evaluado bajo la misma política de selección de umbral, reduce los falsos positivos por lectura un 50,14 % y mejora la precision relativa un 71,3 %, a cambio de detectar menos lecturas positivas. Estos resultados no demuestran ahorro económico ni eficacia industrial autónoma.

El MVP v3 incorpora seis funcionalidades, persistencia SQLite, registro retrospectivo de experimentos en MLflow, versionado del modelo y distribución mediante Docker Compose. La versión v1.0.0 contiene una demostración histórica de 1.000 vehículos y 18.808 lecturas, con 26 alertas, de las cuales 14 son persistentes. La distribución v1.0.0 se verificó mediante un ZIP de 26,04 MiB, sin los datos completos de entrenamiento ni las bases de datos del desarrollador. La revisión v1.0.1 mejora la interacción y la documentación de las inspecciones sin modificar la evidencia predictiva. Su paquete y su publicación requieren una comprobación específica.

**Palabras clave:** mantenimiento predictivo, clasificación binaria, series temporales, censura, LightGBM, MLOps, Streamlit, reproducibilidad.

## 1. Problema, motivación y propuesta de valor

Una flota industrial dispone de recursos de mantenimiento limitados. Revisar todos los vehículos con la misma prioridad puede resultar poco eficiente; reaccionar únicamente cuando aparece una avería también puede provocar interrupciones. El problema abordado es cómo utilizar información histórica para ayudar a decidir qué vehículos conviene inspeccionar primero, sin sustituir el criterio profesional.

La propuesta inicial contempló tres ideas: detección de consumos anómalos de agua, mantenimiento preventivo de vehículos o maquinaria y análisis inteligente de reseñas de productos. Se eligió mantenimiento por su conexión con el interés del autor por el automóvil, su potencial de aplicación empresarial y la disponibilidad de datos industriales documentados. El caso se concretó en vehículos industriales y un componente anonimizado, evitando prometer un diagnóstico mecánico que los datos no permiten ofrecer.

El usuario principal es el responsable de mantenimiento; el técnico es quien contrasta las alertas y registra las actuaciones. La propuesta convierte una señal predictiva en una lista priorizada y un flujo de trabajo trazable. El beneficio esperado es una mejor organización de la capacidad de inspección, no una reducción de costes ya medida.

### 1.1 Objetivos y alcance

- Construir un flujo reproducible de preparación, entrenamiento y evaluación.
- Evitar la fuga de información futura y la contaminación entre vehículos de entrenamiento y evaluación.
- Mejorar la relación entre detecciones y falsas alertas respecto al candidato inicial.
- Integrar la inferencia en una interfaz operativa con decisiones humanas y registros persistentes.
- Distribuir una demostración ejecutable sin exigir reentrenar ni descargar el dataset completo.
- Documentar resultados, decisiones, riesgos y límites de la evidencia.

No se incluyen telemetría en directo, diagnóstico del componente físico, mantenimiento automático ni gestión integral de un taller.

**Evidencia:** [Entrega 01](entregas/01_ideas_producto.md), [Entrega 04](entregas/04_diseno_frontal_ux.md), [alcance y decisiones](05_alcance_mvp_y_decisiones.md).

## 2. Datos y formulación predictiva

### 2.1 Fuente y unidad de análisis

Se utiliza SCANIA Component X Dataset, versión 3, publicado por Scania CV AB y Stockholm University a través de Researchdata.se. El proyecto emplea los tres ficheros del conjunto original de entrenamiento, no el test oficial separado del proveedor.

| Archivo | Contenido | Uso |
|---|---|---|
| `train_operational_readouts.csv` | 1.122.452 lecturas, 23.550 vehículos; identificador, tiempo y 105 variables operativas | Predictores e historial |
| `train_specifications.csv` | Ocho especificaciones categóricas anonimizadas (`Spec_0` a `Spec_7`) por vehículo | Predictores estáticos |
| `train_tte.csv` | Tiempo de final de estudio e indicador de reparación observada | Etiquetado y evaluación, nunca inferencia |

La clave de una observación es `(vehicle_id, time_step)`. Los identificadores y las variables están anonimizados; no se intenta recuperar su significado mecánico original. Las unidades temporales tampoco se traducen a horas, días o kilómetros.

### 2.2 Variable objetivo y censura

El problema se formula como clasificación binaria por vehículo y lectura. Sea `r = length_of_study_time_step - time_step`, redondeado a diez decimales en la construcción del Gold final. El horizonte es H = 48.

| Situación conocida retrospectivamente | Etiqueta |
|---|---|
| Reparación observada y 0 < r ≤ 48 | 1 |
| Reparación observada y r > 48 | 0 |
| Sin reparación observada y seguimiento restante ≥ 48 | 0 |
| Sin reparación observada y seguimiento restante < 48 | Desconocida |
| Reparación en el instante exacto de lectura o información no válida | Desconocida |

Una etiqueta desconocida no equivale a ausencia de riesgo. Se conserva en el historial pero se excluye del aprendizaje y de las métricas supervisadas. El instante observado de reparación no es necesariamente el instante físico de inicio de una avería. La puntuación producida por el clasificador no es una probabilidad calibrada.

## 3. Preparación y control de calidad

La arquitectura lógica Bronze → Silver → Gold permite separar los archivos originales, las transformaciones y el conjunto analítico. En la primera entrega se utilizó una muestra técnica de 250.000 lecturas correspondientes a 4.125 vehículos. Tras el feedback docente se sustituyó el muestreo inicial por una selección aleatoria de 5.000 vehículos completos (semilla 42), obteniendo 238.034 lecturas. El MVP amplía el procesamiento a todos los vehículos del conjunto original.

- **Bronze:** ficheros CSV originales, conservados sin modificar y excluidos de Git por tamaño.
- **Silver:** normalización de tipos, ordenación temporal, control de duplicados y claves ambiguas, tiempos válidos y uniones `many_to_one` con las especificaciones y el TTE. Se controla que las uniones no multipliquen registros.
- **Gold:** una fila por vehículo e instante, con variables operativas y especificaciones, metadatos de etiquetado y partición. Se almacena en doce grupos Parquet que conservan las trayectorias por vehículo, evitando cargar todo el CSV original simultáneamente.

El notebook 03 procesa por bloques de 50.000 lecturas, comprueba los recuentos y mantiene las 1.122.452 observaciones en la ejecución registrada. Se generan inventarios de particiones, calidad y cobertura. Los datos futuros se mantienen fuera de la lista de predictores.

### 3.1 Particiones independientes

Para que la evaluación final no reutilice vehículos ya examinados en el trabajo inicial, los 5.000 vehículos de la muestra anterior se incluyen en entrenamiento. Validación y test se seleccionan exclusivamente entre los 18.550 vehículos restantes, estratificando por reparación observada a nivel de vehículo y utilizando semilla 42. Las particiones son mutuamente excluyentes.

| Partición | Vehículos | Lecturas | Positivas | Negativas | Desconocidas |
|---|---:|---:|---:|---:|---:|
| Entrenamiento | 16.485 | 786.311 | 18.262 | 626.141 | 141.908 |
| Validación | 3.532 | 168.391 | 3.763 | 134.336 | 30.292 |
| Test independiente | 3.533 | 167.750 | 3.733 | 133.823 | 30.194 |
| Total | 23.550 | 1.122.452 | 25.758 | 894.300 | 202.394 |

Las 920.058 lecturas con resultado conocido representan aproximadamente el 82 % del total. Solo el 2,8 % de esas lecturas son positivas, por lo que accuracy no es un criterio suficiente para seleccionar el modelo. Las 644.403 lecturas etiquetadas de entrenamiento se emplean para ajustar los nuevos candidatos. La validación fija modelos y umbrales; el test se reserva hasta finalizar esa selección.

**Evidencia:** [Entrega 02](entregas/02_datos_y_preparacion_scania.md), [notebook de preparación final](../notebooks/03_preparacion_datos_mvp.ipynb).

## 4. Ingeniería de variables y preprocesamiento

Los 114 predictores de partida son 105 lecturas operativas, ocho especificaciones y `time_step`. La ampliación temporal introduce 212 variables:

| Familia | Cantidad | Definición |
|---|---:|---|
| Tasas de variación | 105 | Diferencia de cada señal respecto de la lectura anterior dividida por el intervalo temporal |
| Medias móviles de tasas | 105 | Media de hasta tres tasas recientes, incluida la actual |
| Contexto de historial | 2 | Número de lecturas anteriores e intervalo desde la última |
| Total de predictores finales | 326 | 114 originales + 212 adicionales |

Se trabaja por vehículo y en orden temporal creciente. Si una tasa es desconocida no se sustituye por cero; la media móvil correspondiente tampoco se informa si falta la tasa actual. Las diferencias se calculan en float64 y las variables numéricas compactas se convierten a float32 con control de desbordamiento. El mismo módulo `feature_engineering.py` se utiliza en entrenamiento e inferencia (`causal_v1`), evitando que dos implementaciones produzcan características distintas.

Los nuevos pipelines aplican transformación numérica y codificación ordinal de especificaciones, con tratamiento explícito de categorías no conocidas y ausentes. LightGBM recibe las posiciones categóricas y maneja valores numéricos ausentes. El preprocesamiento se ajusta únicamente con entrenamiento. No se usan identificadores, etiquetas, particiones ni información de reparación futura como entradas del modelo.

**Evidencia:** [notebook 04](../notebooks/04_variables_temporales_mvp.ipynb), [módulo compartido](../src/feature_engineering.py), [notebook 05](../notebooks/05_entrenamiento_modelos_mvp.ipynb).

## 5. Modelado, experimentación y selección

### 5.1 Evolución desde la Entrega 03

El primer trabajo comparó DummyClassifier, regresión logística y Random Forest. La revisión v2 corrigió el aviso de convergencia de la regresión logística y unificó la precisión temporal del análisis de errores, reutilizando las particiones iniciales; por tanto, no constituye una nueva evaluación independiente. Random Forest se conservó como referencia. Las métricas de aquel test interno no se comparan directamente con las del test final, pues corresponden a poblaciones distintas.

La fase final evalúa LightGBM base y temporal para estudiar el efecto de añadir historial, y dos variantes temporales adicionales, profunda y regularizada. LightGBM ofrece una alternativa tabular compatible con variables numéricas y categóricas, valores ausentes y el volumen de datos disponible. XGBoost se contempló como candidato, pero no se entrenó en esta versión: no existe evidencia experimental para declarar un vencedor frente a ese algoritmo.

### 5.2 Métricas y política de decisión

- Precision = TP / (TP + FP): proporción de alertas correspondientes a positivos conocidos.
- Recall = TP / (TP + FN): proporción de positivos conocidos detectados.
- Average Precision (AP): resumen de la relación precision-recall a través de umbrales; un ranking constante tiene una AP igual a la prevalencia de positivos.
- ROC-AUC: capacidad de ordenación de positivos frente a negativos.
- F2: media armónica ponderada que da más importancia al recall.

La política principal maximiza precision entre umbrales que alcanzan recall ≥ 40 % en validación. También se calcula la política de máximo F2 y se conserva el umbral original del Random Forest como referencia secundaria. La comparación principal utiliza la misma política para los cinco candidatos, no el mismo valor numérico de umbral. La elección del 40 % es un compromiso experimental para reducir la carga de falsas alertas, no un requisito de seguridad industrial validado.

### 5.3 Resultados de validación

138.099 lecturas etiquetadas; prevalencia positiva 2,72 %. Los tiempos se refieren a los ajustes registrados de los candidatos nuevos, no a las importaciones de MLflow.

| Modelo | Precision | Recall | AP | ROC-AUC | FP | Ajuste (s) |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest v2 | 9,95 % | 40,02 % | 0,1108 | 0,8068 | 13.628 | Reutilizado |
| LightGBM base | 16,10 % | 40,15 % | 0,1434 | 0,8405 | 7.873 | 21,84 |
| LightGBM temporal | 17,24 % | 40,10 % | 0,1582 | 0,8443 | 7.245 | 61,65 |
| LightGBM temporal profundo | 17,88 % | 40,21 % | 0,1665 | 0,8449 | 6.948 | 152,54 |
| LightGBM temporal regularizado | **18,29 %** | 40,07 % | 0,1663 | **0,8491** | **6.736** | 117,66 |

La variante profunda (450 árboles y 63 hojas) obtiene una AP ligeramente superior a la regularizada (400 árboles, 31 hojas, mínimo de 160 muestras por hoja, `max_bin=127`, penalización L2 de 5). Se elige esta última por su mejor precision en el punto de funcionamiento definido. En validación pasa de 13.628 a 6.736 FP, manteniendo 1.508 TP frente a los 1.506 de Random Forest. La mejora observada del candidato temporal frente al base apoya la utilidad de las variables de historial en este conjunto, sin demostrar causalidad.

Se congela el artefacto `scania_lightgbm_temporal_regularizado_mvp_v2.joblib` y el umbral `0.09287107878581426`. No se reajusta el umbral tras consultar test. La búsqueda adicional en la misma validación puede favorecer el sobreajuste de selección, por lo que se limita a estas dos variantes y se conserva el test independiente.

**Evidencia:** [Entrega 03](entregas/03_machine_learning.md), [notebook 05](../notebooks/05_entrenamiento_modelos_mvp.ipynb), [notebook 06](../notebooks/06_optimizacion_modelos_mvp.ipynb), [comparación completa de validación](../results/machine_learning_mvp_v2/validation_comparison.csv), [selección congelada](../results/machine_learning_mvp_v2/selection.json).

## 6. Evaluación independiente y análisis de errores

El notebook 07 evalúa el candidato congelado y la referencia sobre las mismas 137.556 lecturas etiquetadas de 3.533 vehículos que no pertenecían a la muestra inicial. Se mantienen los umbrales elegidos en validación. La prevalencia de positivos es 2,71 %.

| Métrica | RF v2, política común | LightGBM regularizado |
|---|---:|---:|
| Precision | 9,85 % | **16,87 %** |
| Recall | **38,76 %** | 35,90 % |
| AP | 0,0984 | **0,1748** |
| ROC-AUC | 0,7975 | **0,8309** |
| F2 | 0,2442 | **0,2929** |
| Verdaderos positivos | 1.447 | 1.340 |
| Falsos positivos | 13.247 | **6.605** |
| Falsos negativos | 2.286 | 2.393 |
| Verdaderos negativos | 120.576 | 127.218 |

![Curvas de precision y recall en test independiente](../results/machine_learning_mvp_test/precision_recall_test.png)

![Matrices de confusión de la comparación independiente](../results/machine_learning_mvp_test/confusion_comparison_test.png)

La precision mejora 7,02 puntos porcentuales (71,3 % en términos relativos). Los FP disminuyen en 6.642 (50,14 %), pero se pierden 107 TP y el recall cae 2,87 puntos porcentuales. El nuevo modelo no alcanza el objetivo de recall del 40 % en test. De cada 100 alertas por lectura con resultado conocido, aproximadamente 17 son positivas; el resto no lo son dentro del horizonte definido. No debe interpretarse una alerta como diagnóstico confirmado ni la ausencia de alerta como garantía de seguridad.

### 6.1 Evaluación por vehículo

| Modelo y política | Vehículos con al menos una lectura positiva detectados | Vehículos con alguna alerta |
|---|---:|---:|
| RF v2, umbral original 0,2696 | 205/331 (61,93 %) | 1.363 |
| RF v2, política común 0,3686 | 157/331 (47,43 %) | 938 |
| LightGBM, política común 0,092871 | 160/331 (48,34 %) | 691 |

La comparación principal muestra tres vehículos positivos detectados adicionales y 247 vehículos alertados menos, aunque el recall por lectura empeora. Esto ilustra por qué la unidad de análisis debe explicitarse: una misma unidad puede acumular múltiples lecturas y alertas. Los recuentos por vehículo se refieren a todo el histórico evaluable, no a inspecciones efectivamente realizadas.

El Random Forest con umbral original ofrece un compromiso distinto (recall por lectura 53,17 %, precision 8,16 %, 22.354 FP). Se documenta para evitar ocultar una política con mayor sensibilidad. No se han calculado intervalos de confianza que tengan en cuenta la dependencia temporal por vehículo ni una validación externa. Se acepta el candidato únicamente para un MVP histórico supervisado.

**Evidencia:** [notebook 07](../notebooks/07_evaluacion_independiente_mvp.ipynb), [métricas](../results/machine_learning_mvp_test/test_metrics.csv), [métricas por vehículo](../results/machine_learning_mvp_test/test_vehicle_metrics.csv), [evaluación y huellas](../results/machine_learning_mvp_test/evaluation.json).

## 7. Producto y experiencia de usuario

### 7.1 Flota de demostración

El notebook 08 selecciona, con semilla 42, 1.000 de los 3.529 vehículos de validación con alguna lectura disponible hasta el corte histórico 100, sin filtrar por puntuación ni etiqueta. Solo se incluyen datos disponibles hasta ese corte para la inferencia. Se compara el cálculo de las puntuaciones desde el historial con las características generadas en entrenamiento mediante comprobaciones numéricas de equivalencia.

| Indicador | Resultado |
|---|---:|
| Vehículos | 1.000 |
| Lecturas | 18.808 |
| Sin alerta | 974 |
| Alertas nuevas | 12 |
| Alertas persistentes | 14 |
| Total con alerta | 26 (2,6 %) |
| Mediana de antigüedad de lectura | 3,4 unidades temporales |
| Órdenes abiertas al iniciar con volumen nuevo | 0 |

La tasa del 2,6 % de alertas corresponde a la foto histórica de demostración, no a la prevalencia de reparación ni a la precision del modelo. El corte 100 tampoco es una fecha común de calendario para todos los vehículos. La antigüedad de la última lectura limita lo que se puede inferir sobre su situación en el corte.

### 7.2 Funcionalidades implementadas

| Área | Sección | Utilidad |
|---|---|---|
| Operativa | Monitor de flota | Indicadores, búsqueda, filtros, ordenación y detalle del vehículo |
| Operativa | Centro de alertas | Diferenciar una alerta nueva de una persistente y crear una inspección manualmente |
| Operativa | Planificación | Proponer actuaciones por prioridad y capacidad, confirmar y exportar CSV |
| Operativa | Órdenes de inspección | Consultar, cambiar estados, registrar resultados y observaciones, mantener trazabilidad |
| Técnica | Calidad de datos | Consultar cobertura, esquema, valores ausentes y problemas de disponibilidad |
| Técnica | Información del sistema | Identificar modelo, horizonte, umbral, métricas y limitaciones |

La aplicación usa una navegación lateral con separación entre operación y técnica. Se priorizan indicadores legibles y una tabla accionable frente a gráficos decorativos. El mockup de la Entrega 04 utilizaba datos ficticios y contemplaba un historial gráfico; el MVP final utiliza resultados históricos calculados y prioriza el flujo de inspección.

### 7.3 Reglas de negocio

Una alerta nueva exige una lectura previa sin alerta; una persistente exige lecturas consecutivas sobre el umbral. Si no existe lectura previa, no se inventa persistencia. La racha cuenta lecturas, no horas. El estado predictivo no se modifica al cerrar una inspección.

Las órdenes se crean con confirmación humana. Se impiden duplicidades de órdenes abiertas por vehículo y componente. El plan incluye órdenes pendientes, excluye las programadas y en curso, y evita volver a proponer automáticamente una lectura ya cerrada. La ordenación se realiza por puntuación descendente, resolviendo empates por identificador. Se permite una nueva actuación manual justificada.

Los estados son Pendiente, Programada, En curso, Realizada y Cancelada. Para completar una inspección debe registrarse un resultado: Sin anomalías detectadas, Requiere seguimiento, Requiere intervención o Resultado no concluyente. En v1.0.1 las observaciones iniciales son opcionales salvo cuando se repite manualmente una lectura cerrada. Para marcar una orden como Realizada son obligatorias las observaciones de la revisión, independientes de las iniciales. No se aceptan conclusiones vacías ni compuestas únicamente por espacios. No se exigen conclusiones en los demás cambios de estado. Se conservan identificador, lectura y puntuación iniciales, modelo, estado y marcas temporales de la aplicación. Estos datos de inspección son propios del MVP y no constituyen etiquetas de reparación reales ni alimentan automáticamente el entrenamiento.

**Evidencia:** [notebook 08](../notebooks/08_preparacion_demo_mvp.ipynb), [aplicación](../app/streamlit_app.py), [inferencia](../src/inference.py), [planificación](../src/planning.py), [persistencia](../src/inspection_store.py).

### 7.4 Evaluación exploratoria de usabilidad y revisión v1.0.1

El 9 de diciembre de 2026, el autor y una segunda persona realizaron una sesión exploratoria de uso de la aplicación local. Se recorrió el flujo de consulta, creación, planificación y cierre de inspecciones con registros simulados. Las observaciones surgieron del uso directo, no de un protocolo formal de evaluación ni de una muestra representativa de técnicos profesionales. No se midieron tiempos, tasas de error ni puntuaciones de satisfacción de forma controlada; las mejoras se justifican cualitativamente.

| Dificultad observada | Cambio incorporado | Justificación |
|---|---|---|
| El resultado de la inspección solo se veía en la orden | Resultado junto al estado de inspección en monitor, alertas y ficha; colores diferenciados | Distinguir actuación y conclusión sin navegar a otra pantalla |
| Alerta roja tras una revisión sin anomalías | Etiqueta Alerta del modelo, ayuda emergente y atenuación gris con «ya inspeccionada» para la misma lectura | Evitar confundir la predicción histórica con una tarea pendiente |
| Búsqueda de identificadores en varias pantallas | Selección individual por fila o selector, inicialización vacía y navegación contextual | Reducir pasos y mantener coherencia de interacción |
| Desplazamiento vertical excesivo | Cabecera compacta, parámetros históricos en lateral, hasta cinco filas visibles y opción Vista ampliada | Acercar las acciones a la información; conservar todas las filas |
| Composición e indicadores poco autoexplicativos | Leyenda con cantidades y porcentajes, categorías estables, ayudas en las cuatro tarjetas de la ficha | Explicitar denominadores y unidades; no confundir alertas con órdenes |
| Identificadores técnicos distraían en la orden | Desplegable de información técnica, sin eliminar lectura, puntuación, modelo ni huella | Mantener trazabilidad sin saturar al usuario |
| El motivo inicial se reutilizaba como conclusión | Campos iniciales y finales separados; conclusiones obligatorias al finalizar; resumen prioritario de la revisión | Evitar cierres sin documentación y conservar el motivo original |

Se conservaron los filtros multiselección y se añadió la ordenación por menor antigüedad. Los iconos, las indicaciones del siguiente paso y el selector de órdenes con número e identificador de vehículo ayudan a recorrer las pantallas. Planificación no permite seleccionar filas individuales: la propuesta se confirma como un lote completo, por lo que añadir esa interacción induciría a error. La vista ampliada utiliza altura automática; el número de filas visibles en pantalla completa depende del navegador y la resolución.

En monitor y alertas, el estado y el resultado se obtienen de la orden abierta si existe; en otro caso, de la última registrada. Una orden abierta muestra Resultado pendiente, una cancelada no tiene resultado y un vehículo sin orden muestra Sin inspección. La alerta solo se atenúa si la orden mostrada corresponde al componente X, a la misma lectura y está realizada con resultado Sin anomalías detectadas. Los casos de seguimiento, intervención y resultado no concluyente no atenúan la alerta. La clasificación interna, la puntuación y los recuentos de alertas permanecen independientes del registro del técnico. En la sesión, 24247 y 23766 ilustraron resultados distintos sobre alertas persistentes; esos resultados fueron simulados y no validan ni refutan el modelo.

La migración SQLite es aditiva: conserva `notes` y añade `initial_notes` y `review_notes`. Las órdenes nuevas guardan el motivo inicial y, al cerrar como Realizada, las conclusiones de revisión. Para órdenes antiguas no se atribuye retrospectivamente una procedencia desconocida: su anotación se muestra como anterior sin separar. El CSV conserva los campos completos; el resumen de tabla limita la visualización a 65 caracteres. Se recomienda copia de seguridad antes de reutilizar un volumen anterior. No se implementa un historial completo de todas las ediciones ni una auditoría multiusuario.

**Evidencia:** código de la [aplicación](../app/streamlit_app.py), [persistencia](../src/inspection_store.py), [pruebas de observaciones](../tests/test_inspection_notes.py) y [manual de usuario](Manual_de_usuario_ComponentX_v1.0.1.pdf). La sesión de uso y la confirmación del autor sustentan la revisión cualitativa; no se atribuyen métricas de usabilidad ni resultados industriales.

## 8. Comparación exploratoria de políticas de planificación

La priorización no se evalúa únicamente mediante la clasificación por lectura. El notebook 09 compara tres estrategias: riesgo descendente, racha de alertas descendente y mixta (persistentes primero, luego riesgo). Se fijan tres cortes (50, 100, 150) y tres capacidades (5, 10, 20), dando 27 combinaciones. Se utiliza exclusivamente validación y las propuestas se construyen antes de consultar los resultados de reparación. El objetivo se ancla al corte, no a la última lectura disponible.

| Capacidad | Riesgo: precision entre conocidos | Racha | Mixta |
|---|---:|---:|---:|
| 5 | 10,00 % (1/10) | 16,67 % (2/12) | 10,00 % (1/10) |
| 10 | 17,65 % (3/17) | 22,73 % (5/22) | 17,65 % (3/17) |
| 20 | 16,67 % (5/30) | 21,62 % (8/37) | 16,13 % (5/31) |

Con capacidad 10 hay 27 propuestas acumuladas por estrategia, dado que el primer corte solo presenta siete alertas. La cobertura de resultados conocidos es 62,96 % para riesgo y mixta y 81,48 % para racha. Si los desconocidos se tratan como todos negativos o todos positivos, los límites descriptivos son 11,11–48,15 % para riesgo y mixta y 18,52–37,04 % para racha. Se solapan y no constituyen intervalos de confianza.

La racha ofrece una señal prometedora, pero los vehículos pueden repetirse, el número de casos es reducido y la cobertura difiere. En los cortes 50, 100 y 150 hay respectivamente 0, 21 y 685 vehículos con seguimiento terminado; no se usa ese dato futuro para excluirlos de las propuestas. Se conserva el riesgo descendente como estrategia predeterminada ya probada. No se selecciona una política utilizando el test independiente ni se modifica el modelo.

**Evidencia:** [notebook 09](../notebooks/09_comparacion_planificacion_mvp.ipynb), [comparación](06_comparacion_planificacion.md), [resultados agregados](../results/planning_mvp/strategy_summary.csv).

## 9. Arquitectura, MLOps y despliegue

```mermaid
flowchart LR
    A[Datos originales] --> B[Bronze / Silver / Gold]
    B --> C[Variables causales]
    C --> D[Entrenamiento y validación]
    D --> E[Test independiente]
    D --> F[Modelo congelado]
    F --> G[Inferencia local]
    H[Flota histórica reducida] --> G
    G --> I[Streamlit]
    I --> J[(SQLite: inspecciones)]
    D --> K[MLflow Tracking retrospectivo]
    F --> L[Model Registry]
    K --> L
```

La aplicación utiliza el artefacto local verificado, no un servicio remoto de predicción. Se separan los módulos de preparación de variables, inferencia, planificación, persistencia y rutas portables. SQLite almacena los registros de inspección en un volumen separado de MLflow.

### 9.1 Registro y trazabilidad

MLflow 3.18.0 registra retrospectivamente cinco ejecuciones con parámetros, métricas y artefactos previamente calculados. Sus duraciones de importación no son tiempos de entrenamiento. El modelo seleccionado se registra como `ComponentX_Risk`, versión 1, con alias `@demo` (`models:/ComponentX_Risk@demo`).

Se separan los entornos de inferencia y MLflow para evitar incompatibilidades entre las versiones de las dependencias. El modelo se empaqueta sin deserializarlo en el entorno incompatible; se descarga el paquete y se verifica su adaptador con el entorno original de inferencia. Se comprobaron 1.000 vehículos, 26 alertas y 18.808 lecturas. Esta prueba no equivale a validar una carga directa mediante `mlflow.pyfunc.load_model` en cualquier entorno ni un servidor de inferencia MLflow en producción.

### 9.2 Distribución

Docker Compose separa la aplicación del servidor MLflow y utiliza volúmenes persistentes para las inspecciones y el registro. Se dispone de un inicializador opcional para reconstruir las cinco ejecuciones y el modelo a partir de los artefactos incluidos, sin entrenar de nuevo. La aplicación funciona aunque MLflow esté detenido. Los puertos se publican en localhost: 8501 para la aplicación y 5001 para MLflow.

La distribución v1.0.0 usa el nombre de proyecto `component-x-delivery`, distinto de `component-x-demo` utilizado durante el desarrollo. El ZIP contiene la aplicación, la muestra, el modelo operativo, la semilla de MLflow (cinco candidatos y evidencias), Dockerfiles, configuración y pruebas. También incluye el inventario `bundle_sha256.json` con 58 archivos verificados en v1.0.0. La cifra de archivos y la huella del nuevo paquete se obtendrán al regenerarlo; no se reutilizan las de la versión anterior. No se distribuyen los CSV originales, el Gold completo, ni las órdenes de prueba. Se incluyen metadatos de particiones para reproducir la trazabilidad.

## 10. Pruebas y evidencias de aceptación

### 10.1 Versión v1.0.0

| Comprobación | Resultado observado |
|---|---|
| Integridad de los cinco modelos | Huellas verificadas antes de registrar |
| Equivalencia de inferencia | Puntuaciones contrastadas con referencia; 1.000 vehículos, 26 alertas y 18.808 lecturas |
| Compatibilidad Windows/Linux | Corregidas rutas de manifiestos con separadores Windows; arranque Docker posterior correcto |
| Flujo operativo | Creación de inspección, propuesta por capacidad, cambio de estados y prevención de duplicados comprobados durante desarrollo |
| Persistencia | Orden pendiente conservada tras `down` y nuevo arranque sin borrar volúmenes |
| MLOps | Cinco ejecuciones y alias `@demo` conservados tras reinicio |
| Instalación desde ZIP | Extracción en carpeta nueva y creación de volúmenes independientes; 1.000 vehículos, 26 alertas, 14 persistentes y cero órdenes abiertas |
| Inicialización MLflow desde ZIP | Cinco ejecuciones nuevas, equivalencia del adaptador, versión 1 y alias `@demo` |
| Publicación GitHub | Etiqueta v1.0.0 vinculada al commit de código; SHA-256 local igual al publicado |

Las pruebas unitarias de planificación, persistencia y rutas portables se ejecutan durante la construcción de la imagen de la aplicación. La prueba integral del ZIP se realizó el 8 de diciembre de 2026 en el mismo ordenador de desarrollo, con volúmenes nuevos y aprovechando caché de Docker. No se ha comprobado una instalación física en otro equipo ni una reconstrucción integral sin caché. Los controles HTTP de salud no sustituyen las pruebas funcionales. No se presenta la exportación CSV como prueba manual independiente si no se conserva su evidencia.

Se registraron advertencias no bloqueantes: ausencia de Git en el contenedor inicializador (no se captura automáticamente rama ni commit), diferencias de dependencias entre entornos y aviso de nombres de variables de LightGBM. Se mantuvo la separación de entornos y se comprobó la equivalencia del adaptador en el entorno adecuado. La referencia de código se conserva explícitamente mediante la etiqueta publicada.

**Evidencia:** [pruebas](../tests/), [generador de entrega](../scripts/preparar_entrega_componentx.py), [documentación Docker](../deploy/README_ENTREGA.md), [Release](https://github.com/alvarogarcialinares/Proyecto-final-Evolve-Academy/releases/tag/v1.0.0). Las comprobaciones manuales proceden de las ejecuciones y capturas del autor del 8 de diciembre; no todas están archivadas en el repositorio.

### 10.2 Revisión v1.0.1

La ejecución local en PowerShell del 9 de diciembre (`python -m unittest discover -s tests -v`) registró 17 pruebas en 0,532 segundos: 16 superadas, cero fallidas y una omitida por restricciones de creación de enlaces simbólicos en Windows. Las seis nuevas comprobaciones de `test_inspection_notes.py` fueron satisfactorias:

- Conservación del motivo inicial en lotes y valor inicial vacío en órdenes nuevas.
- Cancelación sin exigir conclusiones de revisión.
- Rechazo de conclusiones vacías sin modificar el estado.
- Separación de observaciones iniciales y de revisión.
- Migración de bases de datos anteriores sin inventar el origen de las notas.
- Resumen prioritario de las conclusiones y etiquetado de notas antiguas.

El autor realizó pruebas manuales de la revisión en el laboratorio y confirmó su conformidad antes de preparar el commit. No se dispone de una matriz formal con evidencia individual de cada combinación de pantalla y resolución. `git diff --cached --check` no informó problemas de formato; cinco archivos de código y pruebas estaban preparados para el commit. Queda por realizar la construcción, extracción y arranque del nuevo ZIP con un proyecto Docker y volúmenes de prueba independientes, comprobar las órdenes y la inicialización opcional de MLflow, calcular el hash y publicar v1.0.1. No se afirma que estas acciones se hayan completado. La prueba Docker de v1.0.0 no sustituye esta comprobación.

## 11. Reproducción y entrega

### 11.1 Ejecutar el producto

Descargar el ZIP de distribución de la versión elegida en [Releases](https://github.com/alvarogarcialinares/Proyecto-final-Evolve-Academy/releases), extraer y abrir una terminal dentro de la carpeta interior que contiene `compose.yaml`. La [v1.0.0](https://github.com/alvarogarcialinares/Proyecto-final-Evolve-Academy/releases/tag/v1.0.0) es la referencia publicada a la fecha de esta revisión; para utilizar las mejoras descritas se necesita el paquete v1.0.1 cuando esté publicado, no el ZIP automático del código fuente. Se necesita Docker con contenedores Linux, Docker Compose, acceso a Internet durante la primera construcción, espacio libre y los puertos disponibles. No se necesita Python en el anfitrión.

```bash
docker compose up --build -d app
```

Abrir http://localhost:8501. Opcionalmente:

```bash
docker compose --profile mlops up --build -d mlflow
docker compose --profile mlops run --build --rm mlflow-init
```

Abrir http://localhost:5001 para consultar los experimentos. Para detener los servicios conservando los registros:

```bash
docker compose --profile mlops down
```

No añadir `-v` salvo que se quiera borrar explícitamente los volúmenes. Cargar únicamente artefactos joblib de procedencia confiable. El archivo comprimido no contiene las imágenes Docker ya construidas; sus dependencias se descargan durante la construcción.

### 11.2 Reproducir la investigación

El repositorio contiene el código y resultados agregados, no todos los datos ni modelos. Para regenerarlos, descargar los archivos originales según [data/README.md](../data/README.md), preparar un entorno Python 3.12 con Jupyter y las dependencias de investigación y ejecución, y ejecutar en orden los notebooks de referencia 01 revisado y 02 v2, seguidos de los notebooks 03 a 09. Trabajar desde un espacio limpio y conservar conjuntamente los artefactos relacionados y sus huellas. Los notebooks no están diseñados para sobrescribir indistintamente resultados existentes. MLflow utiliza su propio entorno. Las versiones principales de ejecución están fijadas en `requirements-runtime.txt`; las dependencias transitivas y la etiqueta base de Python no están completamente bloqueadas.

### 11.3 Identificación de la distribución de referencia (v1.0.0)

| Elemento | Valor |
|---|---|
| Release | v1.0.0 |
| Commit | `601fa4580aedf35ba173168d0ea0765e5f494ceb` |
| Archivo | `ComponentX_Entrega.zip` |
| Tamaño | 27.306.641 bytes (26,04 MiB) |
| Modelo | LightGBM temporal regularizado |
| Registro | `ComponentX_Risk@demo` |

SHA-256 del ZIP publicado, coincidente con el original local:

```text
c1e7ce27945539f60f5570de21fe22052922d087c76f6b98bfad2147e6758878
```

SHA-256 del artefacto del modelo seleccionado:

```text
d698b89fa53899c800693fe09f1bf987fd4ab9a2e53f5198963c52bf38ef1d25
```

La identificación anterior corresponde exclusivamente a v1.0.0, que se conserva como respaldo. El modelo permanece congelado en v1.0.1.

### 11.4 Identificación de v1.0.1

A la fecha de revisión se dispone del código local y de las pruebas indicadas en la sección 10.2. El commit, la etiqueta, el tamaño y el SHA-256 del nuevo ZIP se identifican en la Release correspondiente cuando se publique. No se incluyen valores provisionales ni se reutiliza el hash del paquete anterior. La identificación del propio paquete se conserva externamente en la Release para evitar una referencia circular a su huella dentro del ZIP.

## 12. Decisiones de alcance y trabajo futuro

| Propuesta contemplada | Decisión y justificación |
|---|---|
| Historial gráfico individual del riesgo | Se pospone la visualización; el historial sí se utiliza para las variables causales y la persistencia |
| SHAP como sección independiente | Se pospone por la interpretación mecánica limitada de las señales anonimizadas |
| Simulador temporal animado | Se prioriza la decisión operativa frente a la animación |
| Asistente conversacional | Se evita complejidad, latencia y respuestas no fiables para una tarea con interfaz directa |
| Simulador económico | No se dispone de costes observados ni evidencia causal sobre reparaciones evitadas |
| Grupos de vehículos vulnerables | Requiere estudios adicionales de exposición, censura y patrones |
| XGBoost | Candidato contemplado, sin entrenamiento en esta versión; no se atribuyen resultados inexistentes |
| Monitorización continua de drift | No existe flujo operativo en directo; se implementan controles de calidad y cobertura |
| Taller completo y asignación de mecánicos | Excede el objetivo de priorizar inspecciones del componente X |
| Autenticación y permisos | Fuera del alcance de la demostración local monousuario |
| Reentrenamiento automático, nube y Kubernetes | No necesarios para el MVP; añadirían complejidad no justificada |
| GitHub Actions | Previsto de forma condicional; no se acredita un pipeline CI ejecutado en esta versión |
| Carga de flotas externas | Requiere contratos de datos, validación de entradas y evaluación de generalización |

Como siguientes pasos, se propone calibrar las puntuaciones sobre datos independientes, validar prospectivamente y en flotas externas, estudiar la política de inspección con más escenarios, medir disponibilidad y antigüedad de los datos, analizar incertidumbre por vehículo y recoger información de costes y resultados reales. La integración con un taller real requeriría además controles de seguridad, permisos, supervisión y un procedimiento de gestión de incidencias.

## 13. Conclusiones

Component X conecta un problema de negocio con preparación de datos, ingeniería de características, experimentación, evaluación independiente y un producto demostrable. La mejora más clara es la reducción de falsas alertas por lectura respecto al Random Forest bajo una política común. La incorporación de variables temporales aporta evidencia favorable en validación, y el modelo regularizado consigue la mayor precision entre los candidatos comparados en el punto de operación definido.

La revisión v1.0.1 añade una iteración cualitativa de usabilidad y mejora el registro de las actuaciones sin alterar la evaluación del modelo. El valor del MVP consiste en transformar las puntuaciones en un flujo de decisión comprensible: localizar señales, proponer inspecciones según capacidad y registrar actuaciones. La persistencia, el versionado de artefactos y la distribución reproducible permiten demostrar ese flujo sin volver a entrenar. El recall y la precision siguen siendo insuficientes para delegar decisiones críticas en el algoritmo; la evaluación tampoco demuestra ahorro, causalidad ni generalización. La conclusión es que existe un prototipo académico funcional y una base técnica para continuar la investigación, no un sistema industrial validado.

## Referencias y recursos

1. Lindgren, T., Steinert, O., Andersson Reyna, O., Kharazian, Z. y Magnússon, S. SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance (versión 3). Scania CV AB y Stockholm University. [Dataset](https://researchdata.se/en/catalogue/dataset/2024-34/3) · [DOI](https://doi.org/10.5878/bnh5-ka77).
2. Kharazian, Z., Lindgren, T., Magnússon, S., Steinert, O. y Andersson Reyna, O. (2025). SCANIA Component X dataset: a real-world multivariate time series dataset for predictive maintenance. *Scientific Data*, 12, 493. [DOI](https://doi.org/10.1038/s41597-025-04802-6).
3. Licencia de los datos originales: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). [Atribución y modificaciones del proyecto](../deploy/DATA_LICENSE.md).
4. [Repositorio de Component X](https://github.com/alvarogarcialinares/Proyecto-final-Evolve-Academy) y [Release v1.0.0](https://github.com/alvarogarcialinares/Proyecto-final-Evolve-Academy/releases/tag/v1.0.0).

Los datos derivados incluyen selección de vehículos, controles de calidad, uniones, recorte temporal, conversión a Parquet y generación de características y puntuaciones. Proyecto académico independiente, no afiliado ni avalado por Scania.
