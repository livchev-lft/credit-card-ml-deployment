"""Flask-сервис прогнозирования дефолта по кредитным картам.

Эндпоинты:
    POST /predict  — прогноз дефолта по признакам клиента.
    GET  /health   — проверка работоспособности сервиса.
    GET  /info     — метаданные загруженных моделей (метрики, версии).

A/B-тест:
    Если в запросе НЕ указана версия модели, сервис сам разводит трафик
    50/50 между v1 и v2 (случайно). Это и есть практическая демонстрация
    A/B из Части 4. Версию можно зафиксировать явно: ?version=v2 или
    поле "model_version" в теле запроса.

Все запросы и ответы пишутся в лог в формате JSON (см. logging_config).
"""

import os
import random
import sys
import time
import uuid

# Позволяет запускать как `python app/api.py`, так и `python -m app.api`:
# добавляем корень проекта в путь импорта, если его там ещё нет.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from flask import Flask, jsonify, request

from app import __version__
from app.logging_config import configure_logging
from app.model_handler import (
    available_versions,
    get_metadata,
    load_model,
    predict,
)

app = Flask(__name__)
log = configure_logging(os.environ.get("LOG_LEVEL", "INFO"))

# Доля трафика на тестовую модель (v2) при автоматическом A/B-разведении.
AB_TEST_SPLIT = float(os.environ.get("AB_TEST_SPLIT", "0.5"))
DEFAULT_VERSION = os.environ.get("DEFAULT_VERSION", "v1")


def _resolve_version() -> str:
    """Определяет версию модели для текущего запроса.

    Приоритет:
      1) явный ?version=... в query;
      2) явный "model_version" в теле JSON;
      3) автоматическое A/B-разведение трафика.
    """
    body = request.get_json(silent=True) or {}
    explicit = request.args.get("version") or body.get("model_version")
    if explicit:
        return explicit

    versions = available_versions()
    if "v1" in versions and "v2" in versions:
        return "v2" if random.random() < AB_TEST_SPLIT else "v1"
    return DEFAULT_VERSION


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    """Принимает JSON с признаками клиента, возвращает прогноз и вероятность."""
    request_id = str(uuid.uuid4())
    started = time.perf_counter()

    data = request.get_json(silent=True)
    if data is None:
        log.warning(
            "bad_request",
            extra={"extra_fields": {"request_id": request_id,
                                    "reason": "empty_or_invalid_json"}},
        )
        return jsonify({"error": "Тело запроса должно быть валидным JSON"}), 400

    # features можно прислать вложенным объектом или прямо в корне.
    features = data.get("features", data)
    version = _resolve_version()

    try:
        result = predict(features, version=version)
    except ValueError as exc:  # ошибка валидации входа
        log.warning(
            "validation_error",
            extra={"extra_fields": {"request_id": request_id,
                                    "error": str(exc)}},
        )
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:  # нет нужной модели
        log.error(
            "model_not_found",
            extra={"extra_fields": {"request_id": request_id,
                                    "error": str(exc)}},
        )
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:  # неожиданная ошибка
        log.exception(
            "internal_error",
            extra={"extra_fields": {"request_id": request_id}},
        )
        return jsonify({"error": f"Внутренняя ошибка: {exc}"}), 500

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    result["request_id"] = request_id
    result["latency_ms"] = latency_ms

    # Логируем и запрос (без сырых сумм), и ответ — для аналитики A/B.
    log.info(
        "prediction",
        extra={"extra_fields": {
            "request_id": request_id,
            "model_version": result["model_version"],
            "prediction": result["prediction"],
            "probability": result["probability"],
            "latency_ms": latency_ms,
        }},
    )
    return jsonify(result), 200


@app.route("/health", methods=["GET"])
def health_endpoint():
    """Проверка здоровья сервиса: процесс жив и базовая модель грузится."""
    try:
        load_model(DEFAULT_VERSION)
        models_ok = True
    except Exception:
        models_ok = False

    status = "healthy" if models_ok else "degraded"
    code = 200 if models_ok else 503
    return jsonify({
        "status": status,
        "service_version": __version__,
        "models_available": available_versions(),
    }), code


@app.route("/info", methods=["GET"])
def info_endpoint():
    """Метаданные всех загруженных моделей (метрики, дата обучения)."""
    info = {}
    for version in available_versions():
        try:
            info[version] = get_metadata(version)
        except Exception as exc:
            info[version] = {"error": str(exc)}
    return jsonify({
        "service_version": __version__,
        "ab_test_split_to_v2": AB_TEST_SPLIT,
        "models": info,
    }), 200


if __name__ == "__main__":
    # debug=False — в production отладочный режим Flask недопустим.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
