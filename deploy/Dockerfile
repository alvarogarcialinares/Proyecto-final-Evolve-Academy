FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /opt/componentx
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-runtime.txt ./
RUN python -m pip install --no-cache-dir -r requirements-runtime.txt && python -m pip check
COPY app/ app/
COPY src/ src/
COPY .streamlit/ .streamlit/
COPY models/ models/
COPY data/ data/
COPY results/ results/
COPY tests/ tests/
RUN mkdir -p /var/lib/componentx && python -m unittest discover -s tests -v
ENV COMPONENT_X_DB=/var/lib/componentx/inspections.sqlite3
EXPOSE 8501
CMD ["python","-m","streamlit","run","app/streamlit_app.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true","--browser.gatherUsageStats=false"]
