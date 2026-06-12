"""Обучение моделей прогнозирования дефолта.

Обучает ДВЕ версии модели — это нужно для практической демонстрации
A/B-теста (Часть 4 задания):
    v1 — LogisticRegression (контрольная модель, baseline);
    v2 — GradientBoostingClassifier (тестовая модель).

Каждая модель оборачивается в sklearn Pipeline (масштабирование + классификатор),
поэтому на инференсе никакой ручной препроцессинг не нужен — пайплайн
сам всё делает. Сохраняем через joblib вместе с метаданными (метрики,
порядок признаков, дата обучения).

Запуск:
    python models/train_model.py
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Делаем импорт app.schema устойчивым к запуску из любой директории.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.schema import FEATURE_ORDER, ID_COLUMN, TARGET_COLUMN  # noqa: E402

RANDOM_STATE = 42
DATA_PATH = os.path.join("data", "UCI_Credit_Card.csv")
MODELS_DIR = "models"


def load_data(path: str):
    """Читает CSV и возвращает X (в порядке FEATURE_ORDER) и y."""
    df = pd.read_csv(path)
    # Убираем ID, если есть; таргет выносим отдельно.
    if ID_COLUMN in df.columns:
        df = df.drop(columns=[ID_COLUMN])
    X = df[FEATURE_ORDER].astype(float)
    y = df[TARGET_COLUMN].astype(int)
    return X, y


def evaluate(model, X_test, y_test) -> dict:
    """Считает технические метрики по классу дефолта (positive=1)."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
    }


def build_models():
    """Возвращает словарь {version: pipeline}."""
    return {
        "v1": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "v2": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=200,
                        max_depth=3,
                        learning_rate=0.05,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def save_model(pipeline, version: str, metrics: dict) -> None:
    """Сохраняет пайплайн (.pkl) и метаданные (.json)."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, f"model_{version}.pkl")
    meta_path = os.path.join(MODELS_DIR, f"model_{version}.meta.json")

    joblib.dump(pipeline, model_path)

    metadata = {
        "model_version": version,
        "algorithm": pipeline.named_steps["clf"].__class__.__name__,
        "feature_order": FEATURE_ORDER,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "random_state": RANDOM_STATE,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"[OK] {version}: сохранено -> {model_path}")
    print(f"     метрики: {metrics}")


def main():
    parser = argparse.ArgumentParser(description="Обучение моделей дефолта")
    parser.add_argument("--data", default=DATA_PATH, help="путь к CSV")
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="доля теста"
    )
    args = parser.parse_args()

    if not os.path.exists(args.data):
        sys.exit(f"Не найден датасет: {args.data}")

    print(f"Загрузка данных из {args.data} ...")
    X, y = load_data(args.data)
    print(f"Объектов: {len(X)}, признаков: {X.shape[1]}, "
          f"доля дефолтов: {y.mean():.3f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=RANDOM_STATE
    )

    summary = {}
    for version, pipeline in build_models().items():
        print(f"\nОбучение {version} ({pipeline.named_steps['clf'].__class__.__name__}) ...")
        pipeline.fit(X_train, y_train)
        metrics = evaluate(pipeline, X_test, y_test)
        save_model(pipeline, version, metrics)
        summary[version] = metrics

    print("\n=== Сводка ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
