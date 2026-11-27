# Proyecto Final — Data Science e IA

## SCANIA Component X — Mantenimiento predictivo de vehículos industriales

Proyecto desarrollado para el Máster en Data Science e Inteligencia Artificial de Evolve Academy.

## Objetivo del proyecto

Desarrollar una solución de apoyo a la decisión que permita al responsable de mantenimiento de una flota priorizar inspecciones del componente X mediante datos operativos reales.

La primera versión aborda una clasificación binaria por vehículo e instante: anticipar una reparación observada dentro de las próximas **48 unidades temporales del dataset**. Estas unidades no equivalen a horas ni días. El modelo produce una puntuación de riesgo no calibrada y una alerta; no diagnostica averías ni ordena intervenciones automáticamente.

## Estado actual

- **Entrega 01 — Ideas de producto:** definición del problema y selección de mantenimiento predictivo.
- **Entrega 02 — Datos y preparación:** flujo Bronze → Silver → Gold y revisión del muestreo y los controles de calidad a partir del feedback docente.
- **Entrega 03 — Machine Learning:** entrenamiento, validación y evaluación de un baseline, regresión logística y Random Forest. La revisión v2 corrige la convergencia de la regresión logística y el análisis de intervalos temporales.
- **Entrega 04 — Diseño del frontal y UX:** diseño y justificación del monitor de flota, con mockup estático en PNG y HTML. Implementación funcional pendiente.
- **TFM definitivo:** ampliación de datos, mejoras predictivas, integración del MVP y MLOps, pendientes.

## Estructura del repositorio

Estructura prevista para cerrar la Entrega 04 (las carpetas de datos y modelos son locales; se muestran únicamente los archivos relevantes).

```text
.
├── README.md
├── .gitignore
├── requirements.txt
├── docs/
│   ├── entregas/
│   │   ├── 01_ideas_producto.md
│   │   ├── 02_datos_y_preparacion_scania.md
│   │   ├── 03_machine_learning.md
│   │   └── 04_diseno_frontal_ux.md
│   └── assets/
│       ├── mockup_dashboard.png
│       └── mockup_dashboard.html
├── notebooks/
│   ├── 01_preparacion_datos_scania.ipynb
│   ├── 01_preparacion_datos_scania_revisado.ipynb
│   ├── 02_machine_learning_scania.ipynb
│   └── 02_machine_learning_scania_v2.ipynb
├── data/
│   ├── README.md
│   ├── raw/scania/                  # local
│   └── processed/                   # local
├── results/
│   ├── machine_learning/            # experimento inicial
│   └── machine_learning_v2/         # revisión de referencia
└── models/                         # local
```

## Entrega 02 — Datos y preparación

La preparación contempla la fuente, viabilidad, condiciones de utilización, privacidad, transformación y riesgos de los datos. El notebook revisado selecciona aleatoriamente 5.000 vehículos del conjunto original de entrenamiento (semilla 42) y conserva su historial disponible, mediante lectura por bloques y controles de cardinalidad y calidad.

El Gold resultante contiene 238.034 observaciones de 5.000 vehículos y 119 columnas. Se generan el Gold de trabajo y una muestra reducida de 200 vehículos para inspección.

- [Documento de la Entrega 02](docs/entregas/02_datos_y_preparacion_scania.md)
- [Notebook de preparación revisado](notebooks/01_preparacion_datos_scania_revisado.ipynb)

## Entrega 03 — Machine Learning

El experimento utiliza 195.355 observaciones con etiqueta conocida (6.058 positivas, 3,10 %). Se excluyen del aprendizaje las observaciones cuyo seguimiento no permite determinar el resultado dentro del horizonte. Los predictores se limitan a información disponible en el instante de predicción; los metadatos de reparación futura se usan únicamente para etiquetar y evaluar.

La partición 70/15/15 se realiza por vehículo para evitar compartir trayectorias entre entrenamiento, validación y test. El preprocesamiento se ajusta con entrenamiento; la selección de modelo y umbral se realiza en validación. Se prioriza Average Precision (AP) debido al desbalance de clases.

### Resultados de test interno — v2

| Modelo | AP | ROC-AUC | Precision | Recall | F2 |
|---|---:|---:|---:|---:|---:|
| DummyClassifier | 0,0345 | 0,5000 | 0,00 % | 0,00 % | 0,0000 |
| Regresión logística | 0,0910 | 0,6952 | 7,59 % | 38,63 % | 0,2125 |
| Random Forest | 0,1356 | 0,7726 | 10,29 % | 53,59 % | 0,2910 |

Random Forest se selecciona como **candidato experimental** por su AP en validación. Con el umbral fijado en validación (aproximadamente 0,2696), detecta al menos una vez a 48 de 77 vehículos con ventanas positivas conocidas en test (62,34 %). No obstante, la baja precisión y las falsas alertas impiden considerar el modelo validado para uso industrial autónomo.

La v2 reutiliza las particiones de v1 para verificar las correcciones; no constituye una nueva evaluación independiente. El test oficial del dataset no se ha utilizado. Para las mejoras posteriores se reservará una evaluación independiente.

- [Documento de la Entrega 03](docs/entregas/03_machine_learning.md)
- [Notebook inicial](notebooks/02_machine_learning_scania.ipynb)
- [Notebook v2 de referencia](notebooks/02_machine_learning_scania_v2.ipynb)
- Evidencias: tablas, gráficos y metadatos en `results/machine_learning_v2/`.
- Modelo reproducible local: `models/scania_risk_candidate_v2.joblib`.

## Entrega 04 — Diseño del frontal y experiencia de usuario

El diseño **Component X — Monitor de flota** plantea una interfaz de apoyo al responsable de mantenimiento. Incluye indicadores por vehículo, un listado ordenable con búsqueda y filtros, y un panel de detalle con puntuación, alerta e historial de puntuaciones. El objetivo es facilitar la priorización de inspecciones, manteniendo la decisión final bajo supervisión humana.

![Mockup del monitor de flota: indicadores, listado y detalle individual](docs/assets/mockup_dashboard.png)

Los identificadores, lecturas, recuentos y puntuaciones del mockup son ficticios. El horizonte de 48 unidades temporales y el umbral aproximado de 0,2696 corresponden al modelo candidato de la Entrega 03. La puntuación no es una probabilidad calibrada de avería. Los estados «Con alerta», «Sin alerta» y «No evaluable» distinguen las alertas del modelo de los problemas de disponibilidad de datos; la ausencia de alerta no garantiza ausencia de riesgo.

- [Documento de la Entrega 04](docs/entregas/04_diseno_frontal_ux.md)
- [Mockup en PNG](docs/assets/mockup_dashboard.png)
- [Diseño HTML estático](docs/assets/mockup_dashboard.html) (descargar y abrir en un navegador; los controles aún no son funcionales).

El MVP final se plantea en Streamlit, con inferencia local a partir del Gold y del pipeline entrenado, lectura del umbral y horizonte desde los metadatos, y tratamiento explícito de errores e incertidumbre. Streamlit es una tecnología prevista, no una dependencia utilizada en las entregas actuales.

## Datos

**SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance**

- [Fuente oficial](https://researchdata.se/en/catalogue/dataset/2024-34/3)
- [Publicación asociada](https://doi.org/10.1038/s41597-025-04802-6)
- Licencia del dataset: CC BY 4.0.

El dataset original y los CSV procesados no se incluyen en GitHub debido a su tamaño. Consulta [las instrucciones de datos](data/README.md) para descargar y organizar los archivos y regenerar el Gold.

## Reproducibilidad

La ejecución de referencia utiliza Python 3.12.0, scikit-learn 1.8.0 y semilla 42.

1. Desde la raíz del proyecto, crear y activar un entorno Python 3.12 (si no se dispone ya de uno). Instalar las dependencias:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Descargar y colocar los tres CSV originales siguiendo [data/README.md](data/README.md).
3. Seleccionar el kernel del entorno y ejecutar de arriba abajo `notebooks/01_preparacion_datos_scania_revisado.ipynb`.
4. Ejecutar de arriba abajo `notebooks/02_machine_learning_scania_v2.ipynb`.
5. Consultar las métricas y figuras en `results/machine_learning_v2/`. El modelo se exporta localmente y el notebook verifica su carga.

Los notebooks de referencia admiten ejecución desde la raíz o desde `notebooks/`. No es necesario ejecutar las versiones anteriores. El archivo `experimento.json` registra versiones de librerías, semilla, huella SHA-256 del Gold, variables y umbral del modelo.

## Tecnologías utilizadas

- Python y Jupyter Notebook
- pandas y NumPy
- matplotlib
- scikit-learn
- joblib
- Git y GitHub

## Próximos pasos

Con el diseño del frontal definido, la siguiente fase se centrará en ampliar progresivamente la muestra de vehículos, incorporar variables de evolución temporal sin fuga de información, evaluar alternativas como XGBoost y estudiar la calibración y los umbrales. Se reservará una evaluación independiente para las mejoras predictivas. En paralelo, se integrará el monitor de flota funcional con el pipeline seleccionado y se aplicarán las prácticas de MLOps que aporten valor a la reproducibilidad, las pruebas y la operación del MVP.

## Autor

**Álvaro García Linares**  
Máster en Data Science e Inteligencia Artificial — Evolve Academy
