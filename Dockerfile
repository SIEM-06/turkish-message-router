# Self-contained demo image: installs the package, trains the model from the committed
# synthetic dataset at build time, then serves the API and web UI.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MESSAGE_ROUTER_MODEL=/app/models/router.joblib

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

COPY data/train.csv data/test.csv data/out_of_scope.csv ./data/
COPY reports/ablation.json ./reports/ablation.json
RUN message-router train --from-ablation reports/ablation.json --no-report

RUN useradd --create-home router && chown -R router /app
USER router

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["message-router", "serve", "--host", "0.0.0.0", "--port", "8000"]
