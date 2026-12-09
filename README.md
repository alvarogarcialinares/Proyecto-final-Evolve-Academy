# Component X — Fleet Maintenance Intelligence

**Mantenimiento predictivo de vehículos industriales · MVP académico**

Proyecto final del Máster en Data Science e Inteligencia Artificial de Evolve Academy. Component X integra un modelo de Machine Learning con una aplicación de apoyo a la planificación de inspecciones y una infraestructura reproducible de MLOps.

El sistema anticipa una **reparación observada del componente X dentro de las próximas 48 unidades temporales del dataset** a partir de las lecturas operativas y especificaciones disponibles. Estas unidades no equivalen a horas, días ni kilómetros. La puntuación del modelo no es una probabilidad calibrada de avería. El técnico conserva la decisión de inspeccionar; la aplicación no diagnostica averías ni ordena intervenciones automáticamente.

## Versiones y documentación

- **v1.0.0 (8 de diciembre de 2026):** primera distribución publicada y probada mediante Docker. [Release de referencia](https://github.com/alvarogarcialinares/Proyecto-final-Evolve-Academy/releases/tag/v1.0.0).
- **v1.0.1 (revisión del 9 de diciembre de 2026):** candidata con mejoras de usabilidad y registro de inspecciones. No cambia el modelo, su umbral, la flota ni la política de planificación. La publicación y la validación del nuevo ZIP se realizan después de preparar el código y la documentación; consultar las Releases para identificar el paquete efectivamente disponible.

[Memoria técnica](docs/07_memoria_final_componentx.md) · [Manual de usuario v1.0.1 (PDF)](docs/Manual_de_usuario_ComponentX_v1.0.1.pdf)

## Resultados principales

| Indicador | Resultado |
|---|---:|
| Vehículos del conjunto de entrenamiento original del dataset utilizados en el flujo de preparación | 23.550 |
| Lecturas procesadas | 1.122.452 |
| Predictores originales / temporales | 114 / 326 |
| Lecturas etiquetadas para entrenar LightGBM | 644.403 |
| Vehículos reservados para test independiente | 3.533 |
| Flota histórica de demostración | 1.000 vehículos |
| Lecturas en la demostración | 18.808 |
| Alertas en la demostración | 26 (12 nuevas y 14 persistentes) |

### Evaluación independiente

Comparación sobre 137.556 lecturas etiquetadas del mismo conjunto de test, con umbrales fijados previamente en validación siguiendo el criterio de máxima precisión con recall mínimo del 40 %.

| Métrica | Random Forest v2 | LightGBM temporal regularizado |
|---|---:|---:|
| Precision | 9,85 % | **16,87 %** |
| Recall | **38,76 %** | 35,90 % |
| Average Precision (AP) | 0,0984 | **0,1748** |
| ROC-AUC | 0,7975 | **0,8309** |
| F2 | 0,2442 | **0,2929** |
| Verdaderos positivos | 1.447 | 1.340 |
| Falsos positivos | 13.247 | **6.605** |
| Vehículos detectados dentro del horizonte | 157/331 | **160/331** |
| Vehículos alertados | 938 | **691** |

El candidato definitivo mejora la precisión relativa un **71,3 %** (+7,02 puntos porcentuales) y reduce un **50,14 %** los falsos positivos por lectura. A cambio, pierde 107 verdaderos positivos por lectura y su recall en test no alcanza el objetivo de validación del 40 %. La reducción de falsas alertas no equivale a un ahorro económico o una reducción demostrada de reparaciones reales.

![Comparación de las curvas de precisión y recall en test independiente](results/machine_learning_mvp_test/precision_recall_test.png)

[Tabla de métricas](results/machine_learning_mvp_test/test_metrics.csv) · [Métricas por vehículo](results/machine_learning_mvp_test/test_vehicle_metrics.csv) · [Metadatos de evaluación](results/machine_learning_mvp_test/evaluation.json)

## Demostración del producto

El MVP v3 utiliza Streamlit y una flota histórica anonimizada, seleccionada reproduciblemente de validación con corte temporal 100. Calcula las puntuaciones con el modelo entrenado y verifica su equivalencia con la referencia. No está conectado a una flota real ni representa telemetría en directo.

| Área | Funcionalidad |
|---|---|
| Operativa | **Monitor de flota:** indicadores, búsqueda, filtros, ordenación, selección por fila y detalle individual con resultado de inspección. |
| Operativa | **Centro de alertas:** tipos y recuentos de alertas, selección de vehículo, resultado de inspección y creación manual de órdenes. |
| Operativa | **Planificación:** propuesta por riesgo descendente, capacidad configurable, confirmación y exportación CSV. |
| Operativa | **Órdenes de inspección:** selección por fila, estados, resultados, observaciones iniciales y de revisión separadas, prevención de duplicados y persistencia SQLite. |
| Técnica | **Calidad de datos:** esquema, integridad, valores ausentes, cobertura y antigüedad de las lecturas. |
| Técnica | **Información del sistema:** identificación del modelo, umbral, métricas y trazabilidad. |

El estado predictivo y el estado de inspección son independientes. Una inspección cerrada no modifica la puntuación; se excluye de nuevas propuestas automáticas sobre la misma lectura. Los resultados de inspección registrados en la aplicación son datos de la demostración, no reparaciones observadas del dataset.

### Revisión de usabilidad v1.0.1

La sesión exploratoria de uso del 9 de diciembre permitió identificar dificultades de interpretación y navegación, sin constituir una validación con profesionales del mantenimiento. Las modificaciones incorporadas son:

- Interfaz compacta, iconos en la navegación lateral y contexto histórico en un desplegable. Las tablas de monitor, alertas y órdenes muestran hasta cinco filas inicialmente sin truncar los datos; `Vista ampliada` y el control de pantalla completa permiten explorar más filas según la resolución.
- Selección individual sincronizada entre tabla y desplegable, sin selección inicial en una entrada normal; navegación guiada entre las pantallas. Planificación conserva la confirmación de todo el lote.
- Columna `Alerta del modelo` independiente de `Inspección` y `Resultado de inspección`. Una alerta se atenúa en gris con «ya inspeccionada» únicamente si la orden mostrada está realizada sin anomalías y corresponde a esa misma lectura. Si hay una orden abierta, se muestra esta. No se elimina la alerta ni se altera su puntuación; seguimiento e intervención conservan el color predictivo original.
- Leyenda de composición con recuentos y porcentajes sobre el total de alertas, categoría `Sin lectura previa` siempre disponible en el Centro de alertas y ayudas emergentes en la ficha del vehículo. La información técnica de una orden se conserva en un desplegable.
- Observaciones iniciales opcionales (motivo obligatorio si se repite una lectura cerrada) y conclusiones de revisión obligatorias al finalizar. Las conclusiones aparecen en la tabla y en la ficha de la orden realizada. Se mantienen los antecedentes, y la exportación CSV conserva los campos completos. SQLite incorpora `initial_notes` y `review_notes` mediante una migración aditiva; las notas de órdenes antiguas se identifican como anteriores, sin inferir su origen.

## Arranque rápido con Docker

El artefacto de distribución es `ComponentX_Entrega.zip` o el ZIP identificado en la Release correspondiente, separado del código fuente. Consultar [Releases del repositorio](https://github.com/alvarogarcialinares/Proyecto-final-Evolve-Academy/releases) para obtener la versión publicada y su información de integridad; el paquete v1.0.0 ocupa aproximadamente 26 MiB. No utilizar los ZIP automáticos de código fuente. El repositorio por sí solo no contiene los modelos ni la flota de demostración.

Requisitos: Docker Desktop o Docker Engine con contenedores Linux, Docker Compose, acceso a Internet durante la primera construcción, espacio libre y puertos 8501 y 5001 disponibles. No se necesita instalar Python en el anfitrión ni descargar el dataset completo para utilizar el ZIP.

1. Extraer el ZIP y abrir una terminal dentro de la carpeta interior del paquete, donde se encuentra `compose.yaml`.
2. Construir y arrancar la aplicación:

   ```bash
   docker compose up --build -d app
   ```

3. Abrir [http://localhost:8501](http://localhost:8501). Con un volumen nuevo deben aparecer 1.000 vehículos, 26 alertas, 14 persistentes y cero órdenes abiertas.

### MLOps opcional

Desde la misma carpeta extraída:

```bash
docker compose --profile mlops up --build -d mlflow
docker compose --profile mlops run --build --rm mlflow-init
```

Abrir [http://localhost:5001](http://localhost:5001). El inicializador reconstruye retrospectivamente las cinco ejecuciones experimentales a partir de métricas y artefactos, sin reentrenar. Registra el modelo `ComponentX_Risk` con alias `@demo` (versión 1 en un registro nuevo), comprueba el paquete descargado mediante el entorno de inferencia y mantiene aisladas las dependencias de MLflow.

```bash
docker compose --profile mlops ps
docker compose --profile mlops down
```

Los volúmenes mantienen las órdenes de inspección y el registro de MLflow entre recreaciones de contenedores. No utilizar `down -v` salvo que se quiera borrar explícitamente esos datos. Los servicios se publican en localhost. La aplicación no depende de que MLflow esté activo y utiliza el artefacto local verificado, no un modelo servido por MLflow en tiempo real.

Más información: [instrucciones de distribución](deploy/README_ENTREGA.md) y [Docker de desarrollo](deploy/README_DOCKER.md). El ZIP incluye un inventario SHA-256, modelos, datos reducidos y dependencias; no incluye datos completos de entrenamiento ni bases de datos del desarrollador. Cargar únicamente modelos joblib de origen confiable.

## Metodología de datos y Machine Learning

El trabajo amplía la muestra inicial de 5.000 vehículos a los 23.550 disponibles en el conjunto de entrenamiento original de Scania. El flujo Bronze → Silver → Gold conserva las lecturas mediante procesamiento por bloques, validación de claves, uniones controladas y almacenamiento Parquet. Se generan 212 predictores temporales adicionales utilizando únicamente información disponible hasta cada lectura.

La división por vehículo evita compartir historiales entre particiones. Los 3.533 vehículos reservados para test no pertenecen a la muestra inicial de 5.000. El test oficial separado del dataset no se utiliza.

| Partición | Vehículos | Lecturas | Etiquetas conocidas |
|---|---:|---:|---:|
| Entrenamiento | 16.485 | 786.311 | 644.403 |
| Validación | 3.532 | 168.391 | 138.099 |
| Test independiente | 3.533 | 167.750 | 137.556 |

Las etiquetas se construyen utilizando el tiempo hasta la reparación observada y el seguimiento disponible. Se excluyen del aprendizaje y de las métricas supervisadas las lecturas con resultado desconocido. Los metadatos de reparación futura no forman parte de los predictores.

### Selección del modelo

| Candidato | Precision en validación | Recall en validación | AP |
|---|---:|---:|---:|
| Random Forest v2 (referencia) | 9,95 % | 40,02 % | 0,1108 |
| LightGBM base | 16,10 % | 40,15 % | 0,1434 |
| LightGBM temporal | 17,24 % | 40,10 % | 0,1582 |
| LightGBM temporal profundo | 17,88 % | 40,21 % | 0,1665 |
| LightGBM temporal regularizado | **18,29 %** | 40,07 % | 0,1663 |

El candidato regularizado se elige por su precisión en el punto de funcionamiento definido, no exclusivamente por AP. El umbral congelado es aproximadamente `0.092871`. El test independiente se consulta después de la selección y no se emplea para reajustar el umbral.

La comparación exploratoria de estrategias de planificación utiliza tres cortes históricos (50, 100, 150) y capacidades de 5, 10 y 20 inspecciones sobre validación. La persistencia obtiene mejores resultados observados entre casos conocidos, pero la muestra es pequeña, hay vehículos repetidos y seguimiento insuficiente. Se conserva la estrategia por riesgo descendente como política predeterminada del MVP. Ver [comparación de planificación](docs/06_comparacion_planificacion.md).

## Estructura del repositorio

```text
.
├── app/                 # Interfaz Streamlit
├── src/                 # Variables, inferencia, planificación y persistencia
├── notebooks/           # Preparación, entrenamiento, evaluación y demo
├── results/             # Métricas agregadas y gráficos
├── docs/                # Entregas, decisiones y documentación
├── scripts/             # Registro MLflow y generación de paquetes
├── deploy/              # Dockerfiles, Compose y scripts de inicialización
├── tests/               # Pruebas automatizadas
├── .streamlit/          # Configuración visual
├── data/                # Instrucciones y datos locales excluidos de Git
├── models/              # Artefactos locales excluidos de Git
├── requirements.txt     # Dependencias de investigación inicial
├── requirements-runtime.txt
└── requirements-mlflow.txt
```

### Itinerario de investigación

Se conservan los notebooks iniciales para documentar la evolución del proyecto. Para reproducir la fase final con los datos originales:

| Orden | Notebook |
|---|---|
| 1 | [01_preparacion_datos_scania_revisado](notebooks/01_preparacion_datos_scania_revisado.ipynb) |
| 2 | [02_machine_learning_scania_v2](notebooks/02_machine_learning_scania_v2.ipynb) |
| 3 | [03_preparacion_datos_mvp](notebooks/03_preparacion_datos_mvp.ipynb) |
| 4 | [04_variables_temporales_mvp](notebooks/04_variables_temporales_mvp.ipynb) |
| 5 | [05_entrenamiento_modelos_mvp](notebooks/05_entrenamiento_modelos_mvp.ipynb) |
| 6 | [06_optimizacion_modelos_mvp](notebooks/06_optimizacion_modelos_mvp.ipynb) |
| 7 | [07_evaluacion_independiente_mvp](notebooks/07_evaluacion_independiente_mvp.ipynb) |
| 8 | [08_preparacion_demo_mvp](notebooks/08_preparacion_demo_mvp.ipynb) |
| 9 | [09_comparacion_planificacion_mvp](notebooks/09_comparacion_planificacion_mvp.ipynb) |

Utilizar Python 3.12 y las versiones de [requirements-runtime.txt](requirements-runtime.txt), junto con las dependencias de investigación de [requirements.txt](requirements.txt) y un kernel Jupyter del mismo entorno. Descargar los tres CSV originales siguiendo [data/README.md](data/README.md). Ejecutar los notebooks en orden desde un espacio de trabajo limpio; los artefactos existentes y sus hashes pueden requerir conservarse o regenerarse conjuntamente. La regeneración requiere más recursos que el arranque de la demo. Los tiempos de entrenamiento pueden variar según el equipo.

MLflow 3.18.0 utiliza un entorno separado con [requirements-mlflow.txt](requirements-mlflow.txt). Los scripts `registrar_experimentos_mlflow.py` y `registrar_modelo_mvp.py` importan resultados previos, verifican artefactos y registran el modelo. El script `preparar_entrega_componentx.py` genera el ZIP a partir de los artefactos locales ya disponibles. La distribución y la reproducción de la investigación son dos procedimientos distintos.

## Arquitectura y comprobaciones

```mermaid
flowchart LR
    A[Datos Scania] --> B[Bronze / Silver / Gold]
    B --> C[Variables temporales]
    C --> D[Entrenamiento y validación]
    D --> E[Test independiente]
    D --> F[Modelo congelado]
    F --> G[Inferencia local]
    G --> H[Aplicación Streamlit]
    H --> I[(SQLite: inspecciones)]
    D --> J[MLflow Tracking]
    F --> K[Model Registry]
    J --> K
```

Docker Compose aísla la aplicación de MLflow y mantiene sus datos en volúmenes independientes. Las pruebas unitarias se ejecutan durante la construcción de la imagen de la aplicación. En v1.0.0 se comprobaron el arranque Windows/Linux, la equivalencia predictiva, el flujo de inspecciones, la persistencia tras recrear contenedores y la inicialización de MLflow desde una extracción del ZIP con volúmenes nuevos. La prueba integral se realizó en el mismo ordenador y aprovechó caché de Docker; no equivale a una instalación verificada en otro equipo. Para v1.0.1, la ejecución local de `python -m unittest discover -s tests -v` del 9 de diciembre registró 17 pruebas: 16 superadas, ninguna fallida y una omitida por no poder crear enlaces simbólicos en Windows. Las seis pruebas nuevas de observaciones superaron la ejecución. La nueva distribución Docker debe construirse y comprobarse antes de publicar la Release.

## Evolución, alcance y limitaciones

- [Entrega 01 — Ideas de producto](docs/entregas/01_ideas_producto.md).
- [Entrega 02 — Datos y preparación](docs/entregas/02_datos_y_preparacion_scania.md).
- [Entrega 03 — Machine Learning](docs/entregas/03_machine_learning.md).
- [Entrega 04 — Diseño del frontal y UX](docs/entregas/04_diseno_frontal_ux.md). Su mockup original contiene datos ficticios; el MVP final utiliza una muestra real histórica.
- [Alcance del MVP y decisiones de diseño](docs/05_alcance_mvp_y_decisiones.md).
- [Comparación de estrategias de planificación](docs/06_comparacion_planificacion.md).
- [Memoria técnica final](docs/07_memoria_final_componentx.md), incluida la revisión de usabilidad.

El modelo es experimental: precisión y recall todavía modestos, etiquetas parcialmente censuradas, variables anonimizadas y puntuaciones no calibradas. No se ha demostrado utilidad industrial autónoma, causalidad, ahorro económico ni generalización a flotas externas. La antigüedad de las lecturas limita la interpretación de alertas históricas. Las dependencias principales están fijadas, pero las transitivas y la etiqueta base de Python no están completamente bloqueadas. MLflow importa retrospectivamente los resultados y el contenedor inicializador no registra automáticamente el commit Git de origen.

Posibles ampliaciones: calibración, validación externa y prospectiva, comparación más extensa de políticas de planificación, historiales visuales, integración de nuevas fuentes de datos y seguimiento de cambios de distribución. Las decisiones y exclusiones iniciales se conservan en el documento de alcance.

## Datos y atribución

**SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance**, versión 3. Tony Lindgren, Olof Steinert, Oskar Andersson Reyna, Zahra Kharazian y Sindri Magnússon; Scania CV AB y Stockholm University.

- [Dataset oficial](https://researchdata.se/en/catalogue/dataset/2024-34/3) · [DOI del dataset](https://doi.org/10.5878/bnh5-ka77).
- [Publicación asociada en Scientific Data](https://doi.org/10.1038/s41597-025-04802-6).
- Licencia de los datos originales: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Consultar [atribución y modificaciones](deploy/DATA_LICENSE.md).

Proyecto académico independiente, no afiliado ni avalado por Scania.

## Tecnologías y autor

Python · Jupyter · pandas · NumPy · PyArrow · scikit-learn · LightGBM · Matplotlib · Joblib · Streamlit · SQLite · MLflow · Docker Compose · Git/GitHub.

**Álvaro García Linares** — Máster en Data Science e Inteligencia Artificial, Evolve Academy.
