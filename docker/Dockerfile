# ── ML-сервис прогнозирования дефолта ───────────────────────────────
# Базовый образ: лёгкий, без лишних системных пакетов.
FROM python:3.12-slim

# Не пишем .pyc, не буферизуем stdout (важно для корректных JSON-логов).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODELS_DIR=/app/models \
    PORT=5000

WORKDIR /app

# Сначала зависимости — слой кэшируется, пока не менялся requirements.txt.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Затем код, обученные модели и схему.
COPY app/ ./app/
COPY models/ ./models/

# Непривилегированный пользователь — не запускаем контейнер от root.
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 5000

# Healthcheck: Docker сам помечает контейнер unhealthy, если /health не отвечает.
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        sys.exit(0) if urllib.request.urlopen('http://localhost:5000/health').status==200 else sys.exit(1)"

# В production WSGI-приложение запускаем через gunicorn (несколько воркеров),
# а не через встроенный сервер Flask. app.api:app — модуль:объект Flask.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", \
     "--timeout", "60", "--access-logfile", "-", "app.api:app"]
