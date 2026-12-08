# Component X — Fleet Maintenance Intelligence

MVP académico de mantenimiento predictivo con una flota histórica anonimizada. No conectado a vehículos reales. Las puntuaciones no son probabilidades calibradas; las 48 unidades temporales corresponden al dataset, no a horas ni días. El técnico conserva la decisión de inspeccionar.

## Arranque rápido

Requisitos: Docker Desktop con contenedores Linux, Docker Compose, conexión a Internet para construir imágenes y espacio libre. No se requiere Python, MLflow ni Streamlit instalados en el ordenador anfitrión. Abrir una terminal en la carpeta extraída. Los puertos 8501 y 5001 deben estar libres.

```powershell
docker compose up --build -d app
```

Abrir http://localhost:8501. La demo debe presentar 1.000 vehículos, 26 alertas, 14 persistentes y una base de inspecciones vacía si el volumen es nuevo. La aplicación comprueba las huellas y compara las puntuaciones con la referencia. El healthcheck HTTP no sustituye la comprobación funcional.

## Área técnica opcional: MLflow

```powershell
docker compose --profile mlops up --build -d mlflow
docker compose --profile mlops run --build --rm mlflow-init
```

Abrir http://localhost:5001. El inicializador registra retrospectivamente cinco ejecuciones a partir de sus métricas y artefactos, empaqueta el modelo seleccionado, verifica las predicciones del paquete descargado con las versiones originales de las librerías y asigna `ComponentX_Risk@demo`. No reentrena modelos. En un volumen nuevo debe obtenerse la versión 1. Las ejecuciones completas y versiones equivalentes se reutilizan si se repite el inicializador. Los tiempos de registro no son tiempos de entrenamiento. La app funciona aunque MLflow esté detenido. Los dos intérpretes de Python del inicializador aíslan las dependencias de MLflow de las de inferencia.

## Comprobar y detener

```powershell
docker compose --profile mlops ps
docker compose logs --tail 80 app mlflow
docker compose --profile mlops down
```

Los volúmenes conservan las inspecciones y el registro MLflow. No utilizar `down -v` salvo que se quiera borrar explícitamente ambos volúmenes. El proyecto Compose de entrega utiliza un nombre distinto al de desarrollo. Los servicios se publican únicamente en localhost.

## Contenido y reproducibilidad

La carpeta raíz contiene el código y los archivos mínimos de ejecución. `mlflow_seed/` contiene los cinco candidatos y la evidencia experimental necesaria para reconstruir el registro; no se copia al contenedor de la app. No incluye los CSV originales, los Gold completos, las bases de datos del desarrollador ni sus órdenes de prueba. `bundle_sha256.json` inventaría las huellas de los archivos entregados. No cargar modelos joblib de origen no confiable. Las versiones principales se fijan en los requirements; la imagen Python usa una etiqueta 3.12-slim y las dependencias transitivas no están completamente bloqueadas. La construcción de la app y su inferencia Windows/Linux se comprobaron en desarrollo; el paquete integral requiere la prueba limpia de aceptación.

## Licencia y fuente

Consultar `DATA_LICENSE.md`. Proyecto académico independiente, no afiliado ni avalado por Scania.
