.PHONY: help install test train train-movielens evaluate serve docker-up docker-down clean download-data

help:
	@echo "Real-Time Two-Tower Recommendation System"
	@echo ""
	@echo "Setup:"
	@echo "  install          Install dependencies"
	@echo "  download-data    Download MovieLens-1M dataset"
	@echo ""
	@echo "Training:"
	@echo "  train            Train on synthetic data"
	@echo "  train-movielens  Train on MovieLens-1M"
	@echo "  evaluate         Evaluate trained model"
	@echo ""
	@echo "Serving:"
	@echo "  serve            Start API server (dev)"
	@echo "  serve-prod       Start API server (production)"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build     Build Docker image"
	@echo "  docker-up        Start all services"
	@echo "  docker-down      Stop all services"
	@echo ""
	@echo "Other:"
	@echo "  test             Run tests"
	@echo "  clean            Remove caches"

install:
	pip install -r requirements.txt

download-data:
	@if [ ! -d "ml-1m" ]; then \
		echo "Downloading MovieLens-1M..."; \
		curl -sLO https://files.grouplens.org/datasets/movielens/ml-1m.zip && \
		unzip -q ml-1m.zip && \
		rm ml-1m.zip; \
		echo "Done."; \
	else \
		echo "ml-1m/ already exists."; \
	fi

test:
	pytest tests/ -v

train:
	python scripts/train.py

train-movielens: download-data
	python scripts/train_movielens.py --data-path ml-1m --epochs 20 --batch-size 1024

evaluate:
	python scripts/evaluate.py --checkpoint models/checkpoints/two_tower_best.pth

serve:
	uvicorn src.api:create_app --factory --host 0.0.0.0 --port 8000 --reload

serve-prod:
	uvicorn src.api:create_app --factory --host 0.0.0.0 --port 8000 --workers 4

docker-build:
	docker build -t recsys:latest .

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .coverage htmlcov/ 2>/dev/null || true
