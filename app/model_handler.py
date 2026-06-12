"""Загрузка моделей и инференс.

Реализует ленивую загрузку: пайплайны читаются с диска один раз и
кэшируются в памяти. Поддерживает несколько версий (v1/v2) — это нужно
для A/B-теста, где трафик разводится между моделями.
"""

import json
import os
from typing import Dict, List

import joblib
import pandas as pd

from app.schema import FEATURE_ORDER, validate_features

MODELS_DIR = os.environ.get("MODELS_DIR", "models")

# Кэш загруженных пайплайнов: {"v1": pipeline, ...}
_MODEL_CACHE: Dict[str, object] = {}
_META_CACHE: Dict[str, dict] = {}


def _model_path(version: str) -> str:
    return os.path.join(MODELS_DIR, f"model_{version}.pkl")


def _meta_path(version: str) -> str:
    return os.path.join(MODELS_DIR, f"model_{version}.meta.json")


def load_model(version: str = "v1"):
    """Загружает пайплайн нужной версии (с кэшированием).

    Бросает FileNotFoundError, если файла модели нет.
    """
    if version not in _MODEL_CACHE:
        path = _model_path(version)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Модель не найдена: {path}")
        _MODEL_CACHE[version] = joblib.load(path)

        meta = _meta_path(version)
        if os.path.exists(meta):
            with open(meta, encoding="utf-8") as f:
                _META_CACHE[version] = json.load(f)
    return _MODEL_CACHE[version]


def get_metadata(version: str = "v1") -> dict:
    """Возвращает метаданные модели (метрики, дата обучения и т.п.)."""
    if version not in _META_CACHE:
        load_model(version)
    return _META_CACHE.get(version, {})


def available_versions() -> List[str]:
    """Список версий, для которых на диске есть .pkl."""
    if not os.path.isdir(MODELS_DIR):
        return []
    versions = []
    for name in os.listdir(MODELS_DIR):
        if name.startswith("model_") and name.endswith(".pkl"):
            versions.append(name[len("model_"):-len(".pkl")])
    return sorted(versions)


def predict(data: Dict, version: str = "v1") -> Dict:
    """Прогноз дефолта для одного клиента.

    Возвращает dict с prediction (0/1), probability и model_version.
    Пайплайн сам выполняет масштабирование, поэтому здесь только
    валидация и сборка вектора признаков.
    """
    vector = validate_features(data)  # ValueError при некорректном входе
    model = load_model(version)

    # Передаём DataFrame с именами колонок — так пайплайн получает признаки
    # в том же виде, в каком обучался (без warning про feature names).
    features = pd.DataFrame([vector], columns=FEATURE_ORDER)
    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0][1])

    return {
        "prediction": prediction,
        "probability": round(probability, 6),
        "model_version": version,
        "feature_count": len(FEATURE_ORDER),
    }
