#!/usr/bin/env python3
"""Демонстрация A/B-разведения трафика.

Шлёт N запросов БЕЗ указания версии и показывает, как сервис сам
распределил их между v1 и v2 (примерно 50/50). Это иллюстрирует
практическую часть A/B-теста.

Запуск (сервис должен быть поднят на :5000):
    python scripts/ab_demo.py --n 200 --url http://localhost:5000
"""

import argparse
import json
import urllib.request
from collections import Counter

SAMPLE = {
    "LIMIT_BAL": 20000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 24,
    "PAY_0": 2, "PAY_2": 2, "PAY_3": -1, "PAY_4": -1, "PAY_5": -2, "PAY_6": -2,
    "BILL_AMT1": 3913, "BILL_AMT2": 3102, "BILL_AMT3": 689, "BILL_AMT4": 0,
    "BILL_AMT5": 0, "BILL_AMT6": 0, "PAY_AMT1": 0, "PAY_AMT2": 689,
    "PAY_AMT3": 0, "PAY_AMT4": 0, "PAY_AMT5": 0, "PAY_AMT6": 0,
}


def call(url: str) -> str:
    body = json.dumps(SAMPLE).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/predict", data=body,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())["model_version"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--url", default="http://localhost:5000")
    args = parser.parse_args()

    counts = Counter(call(args.url) for _ in range(args.n))
    print(f"Отправлено запросов: {args.n}")
    for version, cnt in sorted(counts.items()):
        print(f"  {version}: {cnt} ({cnt / args.n:.1%})")


if __name__ == "__main__":
    main()
