FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements_runtime.txt ./
RUN pip install --no-cache-dir -r requirements_runtime.txt && pip check \
    && useradd --create-home --uid 10001 demo
COPY --chown=demo:demo alpha ./alpha
COPY --chown=demo:demo research ./research
COPY --chown=demo:demo models/business ./models/business
COPY --chown=demo:demo cloud_demo.py ./
RUN mkdir runtime && chown demo:demo runtime
USER demo
CMD ["sh", "-c", "exec python -m uvicorn cloud_demo:build_app --factory --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --no-proxy-headers --no-access-log --limit-concurrency 20 --timeout-keep-alive 5"]
