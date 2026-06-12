# Удобные команды. Используйте: make <target>

IMAGE := credit-card-ml-deployment:latest
PORT  := 5000

.PHONY: help install train test run docker-build docker-run compose-up clean

help:
	@echo "install       - установить зависимости"
	@echo "train         - обучить модели v1 и v2"
	@echo "test          - прогнать тесты"
	@echo "run           - запустить сервис локально (порт $(PORT))"
	@echo "docker-build  - собрать Docker-образ"
	@echo "docker-run    - запустить контейнер"
	@echo "compose-up    - поднять сервис + nginx через docker compose"
	@echo "clean         - удалить кэш и артефакты"

install:
	pip install -r requirements.txt

train:
	python models/train_model.py

test:
	pytest -q

run:
	python -m app.api

docker-build:
	docker build -f docker/Dockerfile -t $(IMAGE) .

docker-run:
	docker run --rm -p $(PORT):5000 $(IMAGE)

compose-up:
	docker compose up --build

clean:
	rm -rf __pycache__ */__pycache__ .pytest_cache
