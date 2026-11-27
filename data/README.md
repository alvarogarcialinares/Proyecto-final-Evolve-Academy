# Datos

Los datasets originales y las tablas procesadas de este proyecto **no se incluyen en el repositorio** debido a su tamaño. Los notebooks permiten regenerarlos localmente.

## Fuente

**SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance**

- Fuente oficial: https://researchdata.se/en/catalogue/dataset/2024-34/3
- Publicación asociada: https://doi.org/10.1038/s41597-025-04802-6

## Archivos necesarios

Para reproducir las entregas 02 y 03 se utilizan estos tres CSV del conjunto original de entrenamiento:

| Archivo | Contenido |
|---|---|
| `train_operational_readouts.csv` | Lecturas operativas anonimizadas por vehículo e instante. |
| `train_tte.csv` | Duración del seguimiento e indicador de reparación observada. |
| `train_specifications.csv` | Especificaciones categóricas de los vehículos. |

El conjunto original de entrenamiento contiene 23.550 vehículos y 1.122.452 lecturas operativas. La validación y el test oficiales no se utilizan en esta primera fase.

## Estructura esperada

Descarga los archivos originales, descomprímelos si procede y colócalos de esta forma:

```text
data/
├── README.md
├── raw/
│   └── scania/
│       ├── train_operational_readouts.csv
│       ├── train_tte.csv
│       └── train_specifications.csv
└── processed/
    ├── scania_gold.csv
    └── scania_gold_sample.csv
```

Los dos últimos archivos se generan al ejecutar el notebook de preparación revisado; no son archivos que deban descargarse. Si las carpetas locales no existen tras clonar el repositorio, crea `data/raw/scania/` para colocar los CSV originales.

## Datos procesados — Entrega 02 revisada

Ejecutar `notebooks/01_preparacion_datos_scania_revisado.ipynb` desde la raíz del proyecto o la carpeta `notebooks/`. El flujo Bronze → Silver → Gold lee las lecturas por bloques, selecciona 5.000 vehículos aleatoriamente (semilla 42) y conserva sus historiales completos disponibles. Controla duplicados, conflictos de claves vehículo-instante, tiempos inválidos y cardinalidad de cruces.

| Archivo generado | Observaciones de referencia | Vehículos | Uso |
|---|---:|---:|---|
| `data/processed/scania_gold.csv` | 238.034 | 5.000 | Gold de trabajo para Machine Learning. |
| `data/processed/scania_gold_sample.csv` | 9.818 | 200 | Submuestra por vehículo para inspección. |

El Gold incluye las lecturas, especificaciones y metadatos del seguimiento y del evento. Estos últimos se utilizan para construir etiquetas y evaluar, no como predictores de una reparación futura.

## Machine Learning — Entrega 03

El notebook `notebooks/02_machine_learning_scania_v2.ipynb` lee `data/processed/scania_gold.csv`, **no** el CSV reducido. Construye el objetivo `repair_within_horizon` para las próximas 48 unidades temporales del dataset:

- Positivo: reparación observada dentro del horizonte y posterior a la lectura.
- Negativo: reparación posterior al horizonte o seguimiento sin reparación suficiente para conocer el resultado.
- Desconocido: seguimiento insuficiente u otra información que no permita determinar la etiqueta. No se usa para entrenamiento ni evaluación supervisada.

En el experimento de referencia se obtienen 6.058 positivos, 189.297 negativos y 42.679 observaciones con seguimiento insuficiente. Se separan entrenamiento, validación y test interno por vehículo, sin compartir historiales entre particiones.

Las métricas agregadas, figuras y metadatos se guardan en `results/machine_learning_v2/`. El modelo candidato se genera en `models/scania_risk_candidate_v2.joblib`. Los resultados agregados pueden versionarse; los datos originales, procesados y modelos binarios permanecen en local.

Para reproducir el experimento documentado, mantener la semilla y el tamaño de muestra de referencia y ejecutar primero la preparación revisada y después Machine Learning v2. El fichero `experimento.json` registra la huella SHA-256 del Gold.

## Nota sobre licencia y privacidad

La fuente oficial indica que el dataset se distribuye bajo licencia **CC BY 4.0** y no contiene datos personales. Debe mantenerse la atribución correspondiente a la fuente original. Las variables operativas y las unidades temporales están anonimizadas, lo que limita su interpretación mecánica.

La muestra actual es una primera aproximación; se prevé ampliar los vehículos y utilizar una evaluación independiente en el TFM definitivo.
