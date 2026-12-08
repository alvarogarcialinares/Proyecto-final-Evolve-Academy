# Comparación exploratoria de estrategias de planificación

Notebook 09, exclusivamente validación. Cortes predefinidos 50, 100, 150; capacidades 5, 10 y 20. Prioridad por puntuación, racha consecutiva o persistencia primero y puntuación después. Se construyen propuestas antes de consultar resultados de reparación. El objetivo se ancla al corte, no al instante de la última lectura, por lo que la antigüedad puede afectar al resultado. No se usa el test ni se retoca el modelo.

| Capacidad | Riesgo: TP/conocidos | Racha: TP/conocidos | Mixta: TP/conocidos |
|---|---:|---:|---:|
| 5 | 1/10 | 2/12 | 1/10 |
| 10 | 3/17 | 5/22 | 3/17 |
| 20 | 5/30 | 8/37 | 5/31 |

Con capacidad 10 hay 27 propuestas acumuladas por estrategia (solo 7 alertas en el corte 50). Cobertura de resultados conocidos: riesgo y mixta 62,96%, racha 81,48%. Precisión condicionada a resultados conocidos: 17,65%, 22,73%, 17,65%, respectivamente. Los límites descriptivos tratando los desconocidos como todos negativos o todos positivos son 11,11–48,15% para riesgo/mixta y 18,52–37,04% para racha. Se solapan; no demuestran superioridad estadística.

En los cortes 50, 100 y 150 hay 0, 21 y 685 vehículos con seguimiento terminado, respectivamente. Sin una señal operativa de baja, no se excluyen a partir de información futura. Las propuestas repetidas entre cortes no representan vehículos únicos, las muestras son pequeñas y la cobertura difiere entre estrategias. No representan inspecciones ni ahorros reales. Los resultados detallados están en results/planning_mvp/.

Decisión: conservar la prioridad por riesgo descendente ya probada en el MVP. La racha es una alternativa prometedora para evaluar prospectivamente con disponibilidad real de flota, criterios de antigüedad, más cortes y capacidad de taller. No seleccionar un criterio a partir del test independiente.
