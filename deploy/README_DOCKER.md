# Component X — arranque reproducible (candidato)

Demo histórica supervisada de mantenimiento predictivo. No es un diagnóstico ni una conexión a una flota real. Las 48 unidades temporales son unidades del dataset, no horas ni días. Puntuaciones no calibradas.

## Requisitos
Docker Desktop (contenedores Linux), Docker Compose, conexión a Internet para construir las imágenes y espacio libre. Probado el código original en Windows; la construcción Linux queda por verificar. La imagen usa Python 3.12-slim (parche de seguridad disponible) y fija las versiones principales del entorno de entrenamiento; no es aún un bloqueo completo de dependencias transitivas ni de la imagen base.

Desde esta carpeta:

```powershell
docker compose config
docker compose up --build -d app
docker compose ps
docker compose logs --tail 80 app
```

Abrir http://localhost:8501. Si está ocupado, detener el Streamlit local primero. La primera visita debe verificar las huellas y reproducir las puntuaciones de referencia: 1.000 vehículos, 26 alertas, 14 persistentes. Se crea una base SQLite limpia en un volumen independiente. No se copian órdenes de pruebas del ordenador de desarrollo. Comprobar persistencia creando una orden de prueba y reiniciando el servicio (`docker compose restart app`). El healthcheck comprueba el servidor HTTP, no sustituye la comprobación de inferencia en el navegador.

MLflow es opcional: `docker compose --profile mlops up --build -d mlflow` y abrir http://localhost:5001. Es un servidor separado, inicialmente vacío. No copia automáticamente el registro local de desarrollo; su importación es un paso posterior. La app no depende de este servicio.

Detener: `docker compose --profile mlops down`. No usar `down -v` salvo que se pretenda eliminar las bases de datos del entorno Docker. Los servicios publicados se limitan a localhost.

## Datos y trazabilidad
El historial reducido deriva del conjunto público Scania Component X, DOI 10.1038/s41597-025-04802-6 (https://researchdata.se/en/catalogue/dataset/2024-34/3). Se incluyen solo los datos históricos de demo, sin etiquetas de reparación, modelo seleccionado y resultados de evaluación. `bundle_sha256.json` inventaría las huellas de los archivos copiados. Antes de distribuir, verificar las condiciones de licencia y atribución del dataset original. No se incluyen los CSV originales, Gold completo ni los modelos descartados.
