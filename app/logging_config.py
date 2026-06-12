"""Структурированное логирование в JSON.

Каждая строка лога — валидный JSON-объект (формат, удобный для сбора
ELK / Loki / CloudWatch). В production такие логи забираются агентом
(Filebeat/Fluent Bit) и индексируются для мониторинга и алертинга.
"""

import json
import logging
import sys
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    """Форматтер: превращает LogRecord в одну JSON-строку."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Любые дополнительные поля, переданные через extra={"extra_fields": {...}}
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Настраивает корневой логгер сервиса на JSON-вывод в stdout."""
    logger = logging.getLogger("credit_service")
    logger.setLevel(level)
    logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger
