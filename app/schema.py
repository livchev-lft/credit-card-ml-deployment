"""Единый источник правды о признаках модели.

И обучающий скрипт (`models/train_model.py`), и сервис (`app/api.py`)
импортируют FEATURE_ORDER отсюда. Это исключает рассинхрон между тем,
на чём модель обучалась, и тем, что приходит в API.
"""

from typing import Dict, List

# Порядок признаков ровно тот, что в UCI-датасете (без ID и таргета).
FEATURE_ORDER: List[str] = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

TARGET_COLUMN = "default.payment.next.month"
ID_COLUMN = "ID"

# Человекочитаемые подсказки по диапазонам — используются только в документации/валидации.
FEATURE_DOC: Dict[str, str] = {
    "LIMIT_BAL": "Кредитный лимит (NT$).",
    "SEX": "Пол: 1=муж., 2=жен.",
    "EDUCATION": "Образование: 1=аспирантура, 2=университет, 3=школа, 4=прочее.",
    "MARRIAGE": "Сем. положение: 1=в браке, 2=холост, 3=прочее.",
    "AGE": "Возраст (лет).",
    "PAY_0": "Статус платежа в сентябре (-1=оплачено вовремя, 1..9=просрочка в мес.).",
    "PAY_2": "Статус платежа в августе.",
    "PAY_3": "Статус платежа в июле.",
    "PAY_4": "Статус платежа в июне.",
    "PAY_5": "Статус платежа в мае.",
    "PAY_6": "Статус платежа в апреле.",
    "BILL_AMT1": "Сумма выписки за сентябрь (NT$).",
    "BILL_AMT2": "Сумма выписки за август.",
    "BILL_AMT3": "Сумма выписки за июль.",
    "BILL_AMT4": "Сумма выписки за июнь.",
    "BILL_AMT5": "Сумма выписки за май.",
    "BILL_AMT6": "Сумма выписки за апрель.",
    "PAY_AMT1": "Сумма предыдущего платежа за сентябрь (NT$).",
    "PAY_AMT2": "Сумма платежа за август.",
    "PAY_AMT3": "Сумма платежа за июль.",
    "PAY_AMT4": "Сумма платежа за июнь.",
    "PAY_AMT5": "Сумма платежа за май.",
    "PAY_AMT6": "Сумма платежа за апрель.",
}


def validate_features(data: Dict) -> List[float]:
    """Проверяет входной словарь и возвращает вектор признаков в нужном порядке.

    Бросает ValueError с понятным сообщением, если чего-то не хватает
    или значение не приводится к числу.
    """
    missing = [f for f in FEATURE_ORDER if f not in data]
    if missing:
        raise ValueError(f"Отсутствуют признаки: {missing}")

    vector: List[float] = []
    for feature in FEATURE_ORDER:
        value = data[feature]
        try:
            vector.append(float(value))
        except (TypeError, ValueError):
            raise ValueError(
                f"Признак '{feature}' должен быть числом, получено: {value!r}"
            )
    return vector
