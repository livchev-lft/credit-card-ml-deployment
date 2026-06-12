# Credit Card Default — ML Deployment Service

Сервис машинного обучения для прогнозирования дефолта по кредитным картам
(датасет [Default of Credit Card Clients, UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)).
Проект демонстрирует полный production-like цикл: обучение модели → сохранение →
REST-сервис на Flask → контейнеризация в Docker → оркестрация → A/B-тестирование.

> Домен: финансы / кредитный скоринг.
> Таргет: `default.payment.next.month` (1 — клиент уйдёт в дефолт в следующем месяце).

---

## Содержание
- [Возможности](#возможности)
- [Структура репозитория](#структура-репозитория)
- [Быстрый старт (локально)](#быстрый-старт-локально)
- [Запуск в Docker](#запуск-в-docker)
- [Docker Compose (бонус)](#docker-compose-бонус)
- [API](#api)
- [Модели и метрики](#модели-и-метрики)
- [A/B-тестирование](#ab-тестирование)
- [Логирование и мониторинг](#логирование-и-мониторинг)
- [Production-заметки (ONNX, uWSGI+NGINX)](#production-заметки)
- [Docker Hub](#docker-hub)

---

## Возможности
- Две обученные модели (`v1` — LogisticRegression, `v2` — GradientBoosting) для **реального A/B-теста**.
- REST API на Flask: `POST /predict`, `GET /health`, `GET /info`.
- Автоматическое разведение трафика 50/50 между версиями (настраивается).
- Структурированные **JSON-логи** запросов/ответов (готовы к сбору в ELK/Loki).
- Воспроизводимое окружение (`requirements.txt` с фиксированными версиями).
- Docker-образ + `docker-compose.yml` с NGINX-прокси.
- Тесты на `pytest`.

## Структура репозитория
```
credit-card-ml-deployment/
├── app/
│   ├── __init__.py
│   ├── api.py              # Flask-приложение (эндпоинты + A/B-роутинг)
│   ├── model_handler.py    # загрузка моделей и инференс
│   ├── schema.py           # единая схема признаков (источник правды)
│   └── logging_config.py   # JSON-логирование
├── models/
│   ├── train_model.py      # обучение моделей v1 и v2
│   ├── model_v1.pkl        # сохранённая модель v1 (joblib)
│   ├── model_v2.pkl        # сохранённая модель v2 (joblib)
│   └── model_*.meta.json   # метаданные (метрики, дата обучения)
├── tests/
│   └── test_api.py         # тесты API
├── scripts/
│   ├── sample_request.json # пример входных данных
│   └── ab_demo.py          # демо A/B-разведения трафика
├── docker/
│   ├── Dockerfile          # образ сервиса (gunicorn)
│   └── nginx.conf          # конфиг обратного прокси
├── data/                   # сырой датасет (в git не коммитится)
├── requirements.txt        # зависимости (зафиксированы)
├── docker-compose.yml      # оркестрация: ml-service + nginx
├── Makefile                # удобные команды
├── ARCHITECTURE.md         # архитектура + концепты MLOps
├── ab_test_plan.md         # план A/B-теста
└── README.md
```

## Быстрый старт (локально)

```bash
# 1. Виртуальное окружение
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Зависимости
pip install -r requirements.txt

# 3. Обучить модели (создаст models/model_v1.pkl и model_v2.pkl)
python models/train_model.py

# 4. Запустить сервис
python -m app.api                # поднимется на http://localhost:5000

# 5. Тесты
pytest -q
```

## Запуск в Docker

```bash
# Сборка образа
docker build -f docker/Dockerfile -t credit-card-ml-deployment:latest .

# Запуск контейнера
docker run --rm -p 5000:5000 credit-card-ml-deployment:latest

# Проверка
curl http://localhost:5000/health
```
Модели упакованы внутрь образа, дополнительных монтирований не требуется.

## Docker Compose (бонус)
Поднимает ML-сервис за обратным прокси NGINX (схема, близкая к production):
```bash
docker compose up --build
curl http://localhost:8080/health      # запросы идут через nginx (порт 8080)
```

## API

### `GET /health`
Проверка работоспособности.
```bash
curl http://localhost:5000/health
```
```json
{ "status": "healthy", "service_version": "1.0.0", "models_available": ["v1", "v2"] }
```

### `POST /predict`
Принимает JSON с 23 признаками клиента, возвращает прогноз и вероятность дефолта.

Признаки можно прислать в корне объекта **или** во вложенном поле `features`.
Версию модели можно зафиксировать: `?version=v2` или поле `"model_version"`.
Если версия не указана — сервис сам разводит трафик (A/B).

```bash
# из файла-примера
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d @scripts/sample_request.json

# с явной версией v2
curl -X POST "http://localhost:5000/predict?version=v2" \
  -H "Content-Type: application/json" \
  -d @scripts/sample_request.json
```

**Формат запроса** (все 23 поля обязательны, значения числовые):
```json
{
  "LIMIT_BAL": 20000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 24,
  "PAY_0": 2, "PAY_2": 2, "PAY_3": -1, "PAY_4": -1, "PAY_5": -2, "PAY_6": -2,
  "BILL_AMT1": 3913, "BILL_AMT2": 3102, "BILL_AMT3": 689, "BILL_AMT4": 0,
  "BILL_AMT5": 0, "BILL_AMT6": 0,
  "PAY_AMT1": 0, "PAY_AMT2": 689, "PAY_AMT3": 0, "PAY_AMT4": 0,
  "PAY_AMT5": 0, "PAY_AMT6": 0
}
```

**Формат ответа** (`200 OK`):
```json
{
  "prediction": 1,
  "probability": 0.775479,
  "model_version": "v1",
  "feature_count": 23,
  "request_id": "fea7e8b5-9c48-4205-a02a-293f82d7aeb0",
  "latency_ms": 3.93
}
```
| Поле | Описание |
|------|----------|
| `prediction` | 0 — дефолта не будет, 1 — будет |
| `probability` | вероятность класса «дефолт» (0..1) |
| `model_version` | версия модели, обработавшей запрос (для A/B-аналитики) |
| `request_id` | UUID запроса (связка с логами) |
| `latency_ms` | время инференса, мс |

**Ошибки**: `400` — некорректный/неполный вход; `503` — модель недоступна; `500` — внутренняя ошибка. Тело: `{"error": "<описание>"}`.

### `GET /info`
Метаданные моделей (алгоритм, метрики, дата обучения, доля A/B-трафика).
```bash
curl http://localhost:5000/info
```

## Модели и метрики
Метрики на отложенной выборке (20%, стратификация по таргету, `random_state=42`):

| Версия | Алгоритм | F1 (дефолт) | Precision | Recall | ROC-AUC |
|--------|----------|-------------|-----------|--------|---------|
| **v1** | LogisticRegression (`class_weight=balanced`) | 0.461 | 0.367 | **0.620** | 0.708 |
| **v2** | GradientBoosting (`n_estimators=200`) | **0.471** | **0.669** | 0.364 | **0.780** |

Профили разные: **v1** ловит больше дефолтеров (высокий recall), **v2** реже
ошибочно отказывает (высокий precision). Именно поэтому их интересно
сравнивать в A/B — выбор зависит от бизнес-цели (см. `ab_test_plan.md`).

## A/B-тестирование
Практическая демонстрация — две версии модели доступны через один API:
```bash
# Сервис сам разведёт ~50/50; проверим распределение на 200 запросах
python scripts/ab_demo.py --n 200 --url http://localhost:5000
```
Полная методология (разделение трафика, метрики, статистический критерий,
доверительные интервалы, длительность) — в **[ab_test_plan.md](ab_test_plan.md)**.

## Логирование и мониторинг
Каждый запрос/ответ пишется в `stdout` одной JSON-строкой:
```json
{"timestamp": "2026-06-11T16:36:27Z", "level": "INFO", "message": "prediction",
 "request_id": "2af6e79d...", "model_version": "v2", "prediction": 0,
 "probability": 0.116668, "latency_ms": 73.71}
```
В production такие логи забирает агент (Filebeat/Fluent Bit) и отправляет в
**ELK** (Elasticsearch + Logstash + Kibana) или Loki+Grafana для дашбордов,
алертинга и сравнения метрик A/B по полю `model_version`. Подробнее —
в [ARCHITECTURE.md](ARCHITECTURE.md).

## Production-заметки

**ONNX-ML (оптимизация инференса).** Sklearn-пайплайн можно сконвертировать в
ONNX через `skl2onnx` и исполнять рантаймом `onnxruntime`. Это ускоряет инференс,
снимает зависимость от Python-стека на проде и даёт переносимость между языками:
```python
from skl2onnx import to_onnx
onx = to_onnx(pipeline, X_train[:1].astype("float32"))
with open("model_v2.onnx", "wb") as f:
    f.write(onx.SerializeToString())
```

**uWSGI + NGINX.** Встроенный сервер Flask не предназначен для прод-нагрузки.
В production приложение запускают через WSGI-сервер (**uWSGI** или **gunicorn** —
в этом проекте gunicorn, см. `Dockerfile`), который держит пул воркеров и
обрабатывает параллельные запросы. Перед ним ставят **NGINX** как обратный прокси:
он терминирует TLS, отдаёт статику, балансирует нагрузку и защищает воркеры от
медленных клиентов. Связка `NGINX → gunicorn/uWSGI → Flask` показана в
`docker-compose.yml`.

## Docker Hub
Публичный образ:
```bash
docker pull <ваш-логин>/credit-card-ml-deployment:latest
```
> Замените `<ваш-логин>` на свой Docker Hub аккаунт. Публикация:
> ```bash
> docker tag credit-card-ml-deployment:latest <ваш-логин>/credit-card-ml-deployment:latest
> docker push <ваш-логин>/credit-card-ml-deployment:latest
> ```

---
**Лицензия данных:** датасет UCI используется в учебных целях.
