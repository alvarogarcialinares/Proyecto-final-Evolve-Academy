# SCANIA Component X — Alcance del MVP y decisiones de diseño

**Proyecto final — Máster en Data Science e Inteligencia Artificial**
**Fecha de definición:** 7 de diciembre de 2026
**Estado:** alcance acordado; implementación y evaluación final pendientes.

## 1. Objetivo y límites del producto

Desarrollar una aplicación de apoyo a la gestión del mantenimiento de una flota de vehículos industriales, que permita priorizar inspecciones del componente X mediante datos operativos históricos reales y anonimizados de Scania.

El modelo de referencia aborda una clasificación binaria por vehículo e instante para anticipar una reparación observada dentro de las siguientes 48 unidades temporales del dataset. Estas unidades no equivalen a horas, días ni kilómetros. La identidad del componente, el significado físico de las variables anonimizadas y los costes de intervención no se conocen. La puntuación de riesgo no se presentará como probabilidad calibrada mientras no exista una calibración validada. Una alerta no confirma una avería y su ausencia no garantiza que el componente esté en buen estado.

La aplicación trabaja con datos históricos en un escenario demostrativo, no con sensores conectados ni una flota real monitorizada en directo. Las órdenes y resultados de inspección introducidos en la aplicación son registros propios del MVP, separados de los eventos originales del dataset.

## 2. Usuarios

- **Responsable o técnico de mantenimiento:** consulta la flota, prioriza alertas, organiza la capacidad de inspección y registra actuaciones. Conserva la decisión final.
- **Equipo de datos:** comprueba la calidad de las entradas, consulta las métricas y versiones del modelo y revisa la trazabilidad técnica.

La separación se realiza mediante áreas de navegación, sin autenticación ni control de permisos en el MVP.

## 3. Funcionalidades acordadas

| Idea | Sección | Alcance mínimo |
|---|---|---|
| 1 | Monitor de flota | Indicadores calculados, buscador, filtros, ordenación por puntuación, ficha individual con identificador, última lectura válida, estado predictivo y estado de inspección. Acceso a la gestión de alertas. |
| 12 | Centro de alertas | Alertas ordenadas por riesgo. Distinción entre alertas nuevas, persistentes y de persistencia desconocida. Creación de órdenes bajo supervisión humana; no se generan órdenes automáticamente. |
| 3 | Planificador | Capacidad de inspección configurable, propuesta priorizada, confirmación manual, exclusión de órdenes abiertas y exportación CSV. |
| 9 | Órdenes de inspección | Identificador, vehículo, instante de lectura, puntuación y tipo de alerta iniciales, versión del modelo, fechas de la aplicación, estado, resultado y observaciones. Persistencia SQLite y exportación CSV. |
| 7 | Calidad de datos | Validaciones de esquema, tipos, ausencias, duplicados, coherencia temporal, historial cuando sea necesario y resultados de inferencia. Indicadores de cobertura e incidencias reales. |
| 5 | Información del sistema | Modelo activo, versión, umbral, horizonte, métricas, limitaciones, comparación de experimentos y documentación técnica. Metadatos derivados del entrenamiento, no cifras fijas. |

### Reglas operativas

- El umbral se determina en validación, no mediante cambios arbitrarios desde el área operativa.
- Un vehículo sin datos evaluables no recibe una puntuación cero ni se clasifica como sin alerta.
- La alerta nueva requiere una lectura previa evaluable sin alerta; la persistente requiere lecturas consecutivas con alerta. Si no hay evidencia suficiente, su persistencia es desconocida. Las lecturas no equivalen a intervalos físicos de duración constante.
- La prioridad inicial es la puntuación actual de riesgo. Si hay tiempo, se compararán estrategias de riesgo, persistencia y combinación mediante Precision@K, recall y antelación, con una observación por vehículo por escenario y resultados conocidos. La selección se hará en validación; la evaluación final será independiente.
- La creación de órdenes exige confirmación humana. No se permiten órdenes abiertas duplicadas por vehículo y componente. El estado de inspección se mantiene separado del estado predictivo. Una inspección realizada no elimina automáticamente una alerta ni confirma una reparación.
- Estados previstos: pendiente, programada, en curso, realizada y cancelada. Para marcar una inspección realizada se registra un resultado: sin anomalías detectadas, requiere seguimiento, requiere intervención o resultado no concluyente. Las observaciones son opcionales.
- Los registros de inspección no se usan automáticamente como etiquetas de entrenamiento ni para calcular la precisión del modelo.

## 4. Datos y evaluación predictiva

- Conservar los notebooks de las entregas como referencia y desarrollar las mejoras en archivos nuevos.
- Ampliar progresivamente la muestra inicial de 5.000 vehículos, dentro de los recursos disponibles. El conjunto de entrenamiento original contiene 23.550 vehículos.
- Reservar vehículos independientes antes de ajustar o seleccionar los nuevos modelos. Las mejoras no se decidirán utilizando sus resultados de test. Conservar trayectorias por vehículo, excluir información futura de los predictores y distinguir etiquetas desconocidas de negativas.
- Incorporar variables temporales causales y comparar modelos tabulares, incluido XGBoost si resulta viable. Priorizar la mejora de precision, vigilando recall, Average Precision, falsas alertas y utilidad operativa. No fijar una mejora cuantitativa no demostrada.
- Flota demostrativa inicial: hasta 1.000 vehículos reales anonimizados de un conjunto reservado, seleccionados de forma reproducible y sin filtrar por aciertos del modelo. Ampliable si los recursos y la disponibilidad de vehículos lo permiten. No sustituye a la evaluación completa.
- Las predicciones de demostración deberán generarse con datos disponibles en el instante de predicción, antes de la reparación observada. Los metadatos de seguimiento futuro se reservan para construir etiquetas y evaluar, no para realizar inferencia.

## 5. Arquitectura y reproducibilidad previstas

Python, pandas, NumPy, Parquet, scikit-learn y XGBoost (candidato), Streamlit, SQLite, MLflow, pytest y Docker Compose. GitHub Actions si el plazo permite incorporarlo.

El MVP deberá disponer de un modo demostración con artefactos del modelo, metadatos y datos reducidos, sin exigir el dataset original completo ni volver a entrenar. Se documentará la distribución de estos recursos, la atribución CC BY 4.0, las versiones de dependencias y el arranque mediante Docker y, como alternativa, Python. La aplicación no dependerá de que MLflow esté activo para realizar inferencia. Las órdenes deben persistir entre reinicios.

MLflow registrará parámetros, métricas y artefactos de los experimentos; el registro/versionado del candidato y las pruebas se implementarán según el alcance viable. La reproducibilidad deberá verificarse y no se dará por demostrada únicamente por disponer de un Dockerfile.

## 6. Ideas no incluidas y ampliaciones futuras

| Idea o ampliación | Motivo de exclusión del MVP |
|---|---|
| 2. Historial gráfico individual del riesgo | Se prioriza la consulta del riesgo actual y las actuaciones. Las lecturas anteriores sí se aprovecharán internamente para variables temporales y persistencia. |
| 4. Explicabilidad SHAP como sección independiente | Las variables anonimizadas limitan su interpretación mecánica; se priorizan rendimiento y utilidad operativa. |
| 6. Simulador temporal animado | No aporta una decisión operativa adicional suficiente para justificar su desarrollo. |
| 8. Asistente conversacional | Los usuarios profesionales pueden acceder directamente a las funciones; introduce dependencias, latencia y riesgo de respuestas incorrectas. |
| 10. Simulador económico | No existen costes observados ni evidencia causal sobre averías evitadas; exigiría supuestos adicionales. |
| 11. Grupos de vehículos vulnerables | Requiere análisis adicional de exposición, censura y patrones; no es necesario para el objetivo inmediato. |
| Data Drift y monitorización continua | No existe un flujo de datos operativo continuo en este MVP; se priorizan validaciones y cobertura de inferencia. |
| Taller completo (repuestos, facturación, costes, asignación de mecánicos y horarios) | Excede el objetivo de priorizar y gestionar inspecciones del componente X. |
| Autenticación y permisos | No son imprescindibles para una demostración local de un único usuario. |
| Reentrenamiento automático, Kubernetes, nube e infraestructura distribuida | Añaden complejidad operativa sin ser necesarios para el MVP reproducible. |
| Carga de flotas externas | Requiere contratos de datos y validación de entradas adicionales; la arquitectura no debe imponer un límite fijo de vehículos. |

## 7. Criterios de aceptación

- Las seis secciones funcionan con datos y resultados calculados, sin indicadores operativos ficticios presentados como reales.
- El técnico puede localizar una alerta, crear o planificar una orden, cambiar su estado, registrar el resultado y recuperar la información tras reiniciar.
- Se impiden duplicidades de órdenes abiertas y se distinguen los vehículos no evaluables.
- Las métricas mostradas corresponden al modelo activo y especifican su conjunto de evaluación.
- El profesor puede reproducir la demostración siguiendo las instrucciones sin depender del ordenador del autor ni reentrenar.
- Se documentan resultados, limitaciones y funcionalidades que finalmente no se hayan implementado.

## 8. Presentación y plazo

Entrega: jueves 10 de diciembre de 2026 a las 18:00. Presentación de aproximadamente cinco minutos centrada en el flujo del técnico: consultar la flota, detectar alertas, organizar la capacidad y gestionar una inspección. El repositorio conserva el código, metodología y evidencias técnicas para su consulta posterior.

## Referencias

- Dataset: https://researchdata.se/en/catalogue/dataset/2024-34/3
- Publicación: https://doi.org/10.1038/s41597-025-04802-6
- Referencia del proyecto: notebooks de las entregas 02 y 03 revisadas y diseño de la entrega 04.
