# Entrega 04 — Diseño del frontal y experiencia de usuario

**Proyecto:** SCANIA Component X — Mantenimiento predictivo de vehículos industriales  
**Alcance:** diseño del frontal del MVP experimental; no se implementa todavía la aplicación.

## 1. Utilidad y valor del producto

El usuario principal es el responsable de mantenimiento de una flota de vehículos industriales. Su problema es decidir qué vehículos conviene inspeccionar primero cuando dispone de un número limitado de recursos y debe equilibrar el riesgo de una reparación imprevista con el coste de las inspecciones innecesarias.

La solución propuesta transforma las lecturas operativas y las especificaciones disponibles en una lista de vehículos priorizada por la puntuación del modelo. El objetivo no es diagnosticar una avería ni sustituir al técnico, sino aportar una señal complementaria para organizar revisiones preventivas. El evento que se intenta anticipar es una **reparación observada del componente X dentro de las próximas 48 unidades temporales del dataset**. Las unidades están anonimizadas y no deben interpretarse como horas, días o kilómetros.

Las funcionalidades esenciales del MVP serán:

- Mostrar una visión de conjunto con el número de vehículos de la vista, con alerta, sin alerta y no evaluables.
- Ordenar los vehículos por puntuación de riesgo, buscar por identificador y filtrar por estado.
- Consultar el detalle del vehículo seleccionado, su última lectura disponible, su puntuación y el umbral de alerta.
- Consultar la evolución de las puntuaciones de ese vehículo en lecturas anteriores cuando exista historial suficiente.
- Mostrar una recomendación de revisión proporcionada al resultado y explicar las limitaciones del modelo.

Gracias a estas funciones, el responsable podrá decidir qué vehículos examinar primero, contrastar las señales con otras fuentes de mantenimiento y mantener un seguimiento habitual de los demás. La decisión final será humana; no se generarán órdenes automáticas de reparación ni se estimarán costes o averías concretas sin datos que lo permitan.

## 2. Flujo de usuario

El recorrido se plantea para un usuario de mantenimiento que no necesita conocer Machine Learning. En la primera versión, la información procederá de una carga local de datos de demostración, sin conexión a una flota en tiempo real.

1. **Acceso.** El usuario abre el monitor de flota y encuentra el horizonte del modelo, el contexto experimental y los indicadores de resumen.
2. **Priorización.** Consulta la tabla con una única lectura de referencia por vehículo (la última disponible en el escenario de demostración), ordenada de mayor a menor puntuación. Los vehículos no evaluables aparecen separados o al final, nunca con una puntuación cero inventada.
3. **Selección.** Utiliza el buscador por identificador, el filtro de estado o la ordenación para localizar vehículos. No necesita introducir manualmente los indicadores operativos anonimizados.
4. **Consulta del detalle.** Selecciona un vehículo y comprueba su puntuación, la alerta, el instante de la lectura, el umbral aplicado y la evolución histórica cuando está disponible.
5. **Decisión.** Si hay alerta, valora priorizar una inspección; si no la hay, continúa con el seguimiento habitual sin interpretar la ausencia de alerta como garantía de seguridad. Si no puede evaluarse, revisa la disponibilidad y calidad de los datos antes de obtener una predicción.
6. **Continuación.** Regresa al listado o consulta otro vehículo. En el MVP, la planificación de la inspección se realiza fuera de la aplicación; no se requiere un sistema de gestión de órdenes de trabajo.

```mermaid
flowchart TD
    A[Acceder al monitor de flota] --> B[Consultar resumen y listado]
    B --> C[Buscar, filtrar u ordenar]
    C --> D[Seleccionar vehículo]
    D --> E{¿Datos evaluables?}
    E -->|No| F[Revisar disponibilidad de datos]
    E -->|Sí| G[Consultar puntuación, alerta e historial]
    G --> H{¿Con alerta?}
    H -->|Sí| I[Valorar inspección prioritaria]
    H -->|No| J[Mantener seguimiento habitual]
    F --> B
    I --> B
    J --> B
```

## 3. Diseño del frontal

Se propone una pantalla de escritorio con una navegación lateral compacta y una zona de trabajo que combina la visión global de la flota con el detalle del vehículo. El nombre **Component X — Monitor de flota** es provisional y permite identificar el producto sin atribuirle carácter de herramienta oficial del fabricante.

![Mockup del monitor de flota: visión general, tabla de vehículos y detalle de la puntuación histórica](../assets/mockup_dashboard.png)

[Versión HTML estática del mockup](../assets/mockup_dashboard.html) (abrir el archivo en un navegador; los controles son representaciones visuales, no funciones implementadas).

**Los ocho vehículos, identificadores, puntuaciones, lecturas e indicadores del mockup son datos ficticios.** No representan una flota real, predicciones obtenidas en test ni una tasa de alerta estimada. El horizonte y el umbral aproximado sí corresponden al modelo candidato de la Entrega 03. El umbral real se leerá de los metadatos del artefacto con su precisión completa.

| Zona | Elementos y propósito |
|---|---|
| Navegación lateral | Acceso al monitor y a información sobre el modelo; identificación de la versión y del carácter experimental. |
| Cabecera | Contexto de mantenimiento, identificación de la demostración, horizonte y advertencia de uso. |
| Indicadores | Número de vehículos en la vista y desglose de estados mutuamente excluyentes; recuentos por vehículo, no por lectura. |
| Listado | Identificador, último `time_step` disponible, puntuación, estado, búsqueda, filtro y ordenación. |
| Detalle | Puntuación entre 0 y 1, umbral, evolución de la puntuación, estado y recomendación de revisión. |
| Información del modelo | Limitaciones visibles y acceso a la evaluación técnica, sin saturar el recorrido principal. |

## 4. Experiencia de usuario

### Claridad, jerarquía y controles

Los indicadores superiores permiten conocer la carga de revisión de un vistazo. La tabla ofrece una comparación directa y accionable entre vehículos; se prioriza frente a gráficos decorativos. La puntuación y el estado aparecen juntos, de forma que el usuario puede ordenar por intensidad de la señal sin confundir el valor numérico con una probabilidad real.

El detalle aparece al lado del listado para mantener el contexto de la flota y reducir cambios de pantalla. El gráfico de líneas representa las puntuaciones calculadas para las lecturas anteriores del vehículo, ordenadas por su `time_step`, y la línea discontinua representa el umbral. El eje temporal no se comparte como un calendario real entre distintos vehículos. La curva no representa por sí misma la degradación mecánica ni una estimación del tiempo restante hasta una reparación. Si solo existe una lectura, se mostrará ese punto o un mensaje de historial insuficiente, sin inventar una tendencia.

La paleta de fondo claro y navegación azul oscuro busca una estética profesional con contraste. El ámbar identifica una alerta de revisión; el azul verdoso representa ausencia de alerta, y el gris, ausencia de evaluación. Todos los estados se expresan también mediante texto, por lo que su interpretación no depende únicamente del color. La búsqueda y los filtros reducen la carga cognitiva en flotas numerosas. El umbral no se ofrecerá como un control libre en el MVP, pues fue fijado mediante validación y modificarlo cambiaría el comportamiento del modelo.

### Incertidumbre, errores y confianza

| Situación | Respuesta de la interfaz |
|---|---|
| Puntuación igual o superior al umbral | «Con alerta» y sugerencia de valorar una inspección prioritaria. |
| Puntuación inferior al umbral | «Sin alerta» y seguimiento habitual; no equivale a ausencia de riesgo. |
| Datos de entrada no evaluables | «No evaluable», puntuación sin valor y explicación del problema; no se emite una alerta negativa por defecto. Los nulos admitidos por el pipeline se tratan mediante su preprocesamiento. |
| Historial insuficiente | Mostrar la puntuación disponible, sin una curva artificial. |
| Búsqueda sin coincidencias | Mensaje informativo y opción de restablecer filtros. |
| Error de lectura, esquema incompatible o modelo no disponible | Mensaje comprensible, sin presentar predicciones anteriores como actuales. Informar de cómo comprobar los archivos y reintentar la carga. |

La puntuación de Random Forest no está calibrada y el umbral (aproximadamente 0,2696) procede de la validación. No se mostrarán porcentajes de probabilidad de avería, categorías adicionales de riesgo ni fechas estimadas de fallo. Una alerta tampoco significa que se haya detectado una avería concreta. La ausencia de una etiqueta histórica conocida por censura no convierte por sí sola una lectura en no evaluable para inferencia: la etiqueta requiere seguimiento futuro, mientras que la predicción usa únicamente entradas disponibles.

La información técnica de referencia, separada de los indicadores operativos de la vista, recogerá las métricas reales de la Entrega 03: AP 0,1356, ROC-AUC 0,7726, precision 10,29 % y recall 53,59 % en test interno por observación. En ese mismo test se detectó al menos una vez a 48 de 77 vehículos con ventanas positivas (62,34 %). Estos resultados evidencian falsas alertas y reparaciones no detectadas; el modelo permanece en fase experimental y requiere validación adicional. No se extrapolarán estas cifras como rendimiento garantizado de una flota nueva.

## 5. Continuidad hacia el MVP final

### Integración con datos y modelo

La interfaz se conectará a los resultados de las entregas anteriores sin duplicar la lógica de entrenamiento. El Gold proporciona las lecturas y especificaciones. El artefacto local `models/scania_risk_candidate_v2.joblib` conserva el pipeline entrenado y sus metadatos; en el TFM final podrá sustituirse por otro artefacto validado que respete el contrato de salida.

```mermaid
flowchart LR
    A[Gold o datos de demostración] --> B[Validar esquema y seleccionar lecturas]
    B --> C[Pipeline de inferencia]
    D[Modelo y metadatos] --> C
    C --> E[Puntuación y alerta]
    E --> F[Resumen, listado y detalle]
    F --> G[Decisión humana]
```

El proceso de inferencia utilizará las columnas definidas por `metadata.feature_columns`, respetará el preprocesamiento ya ajustado y obtendrá la puntuación de la clase positiva. La alerta se calculará comparando la puntuación con `metadata.threshold` sin redondear. El horizonte y la versión se leerán igualmente de los metadatos; el estado `mvp_approved: false` se respetará como aviso de uso experimental. `vehicle_id` y `time_step` identificarán la lectura en la interfaz; no se introducirán como predictores campos de seguimiento futuro, censura ni etiquetas. La elección exacta de predictores seguirá el artefacto entrenado.

Para el listado se escogerá una lectura por vehículo a partir del escenario de demostración y se calcularán los estados de todos los vehículos incluidos en la vista. Para el gráfico se puntuarán únicamente las lecturas hasta el instante seleccionado, utilizando el mismo pipeline, sin anticipar datos posteriores. Se verificará la correspondencia entre puntuaciones, estados y recuentos. La interfaz no dará acceso a etiquetas futuras ni al tiempo real hasta una reparación como información disponible para decidir. La demostración sobre datos históricos no se presentará como validación independiente ni como monitorización industrial real.

| Funcionalidad | Alcance previsto |
|---|---|
| Resumen de flota, ranking, filtros y búsqueda | MVP final |
| Consulta individual, última lectura, puntuación y alerta | MVP final |
| Historial de puntuaciones si hay lecturas previas suficientes | MVP final |
| Mensajes de error, incertidumbre e información del modelo | MVP final |
| Inferencia local con pipeline y metadatos versionados | MVP final |
| Integración de telemetría en tiempo real, alertas por correo y planificación de órdenes de trabajo | Mejora futura |
| Autenticación, roles, múltiples flotas y base de datos de inspecciones | Mejora futura |
| Explicaciones locales del modelo, calibración y niveles adicionales de riesgo | Mejora futura, sujetos a validación |

Se propone **Streamlit** como tecnología del frontal final por su integración con Python, tablas, filtros y visualizaciones, sin necesidad de desplegar una arquitectura compleja para la demostración. Es una decisión de diseño, no una dependencia utilizada todavía. La ampliación del dataset, la incorporación de variables temporales y la evaluación independiente se abordarán en la siguiente fase; si se selecciona un nuevo modelo, deberán actualizarse el contrato, el umbral y la información del frontal cuando corresponda.

Antes de la presentación final se comprobará que la selección del vehículo actualiza el detalle, que los recuentos concuerdan con los estados del listado, que las alertas reproducen el umbral del artefacto, que el historial no incluye lecturas posteriores al instante mostrado y que los fallos de entrada no se traducen en una falsa ausencia de alerta. Estas comprobaciones son criterios previstos, no pruebas de una aplicación ya implementada.

### Referencias internas

- [Entrega 02 — Datos y preparación](02_datos_y_preparacion_scania.md).
- [Entrega 03 — Machine Learning](03_machine_learning.md).
- [Notebook de preparación revisado](../../notebooks/01_preparacion_datos_scania_revisado.ipynb).
- [Notebook de Machine Learning v2](../../notebooks/02_machine_learning_scania_v2.ipynb).
- [Evidencias de evaluación v2](../../results/machine_learning_v2/).

El resultado de esta entrega es el diseño y la justificación de la experiencia. La implementación funcional e integrada corresponde al proyecto final.
