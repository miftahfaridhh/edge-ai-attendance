.PHONY: help install install-dev train export convert dev docker-build docker-run test lint format clean

# Default target
help:
	@echo "Edge AI Attendance System - Available Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install          Install production dependencies"
	@echo "  make install-dev      Install development dependencies"
	@echo "  make install-training Install training dependencies"
	@echo ""
	@echo "Training:"
	@echo "  make download-models  Download pretrained face models"
	@echo "  make train-detector   Train face detection model"
	@echo "  make train-recognizer Train face recognition model"
	@echo "  make export           Export models to ONNX"
	@echo "  make convert          Convert ONNX to TensorRT"
	@echo ""
	@echo "Database:"
	@echo "  make db-init          Initialize database"
	@echo "  make db-migrate       Run database migrations"
	@echo "  make db-reset         Reset database"
	@echo ""
	@echo "Development:"
	@echo "  make dev              Run development server"
	@echo "  make frontend         Run frontend dev server"
	@echo "  make test             Run tests"
	@echo "  make lint             Run linter"
	@echo "  make format           Format code"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build     Build Docker images"
	@echo "  make docker-run       Run with Docker Compose"
	@echo "  make docker-jetson    Build Jetson image"
	@echo ""
	@echo "Deployment:"
	@echo "  make deploy-jetson    Deploy to Jetson Nano"
	@echo "  make benchmark        Run benchmark"

# Variables
PYTHON ?= python
MODEL_DIR ?= models
DATA_DIR ?= data

# Installation
install:
	pip install -e ".[inference]"

install-dev:
	pip install -e ".[inference,dev]"

install-training:
	pip install -e ".[training]"

# Download pretrained models
download-models:
	@echo "Downloading pretrained face models..."
	@mkdir -p $(MODEL_DIR)
	@$(PYTHON) training/scripts/download_models.py --output $(MODEL_DIR)

# Training
train-detector:
	$(PYTHON) training/scripts/train_detector.py \
		--config training/configs/retinaface.yaml \
		--output $(MODEL_DIR)

train-recognizer:
	$(PYTHON) training/scripts/train_recognizer.py \
		--config training/configs/arcface.yaml \
		--output $(MODEL_DIR)

# Export to ONNX
export:
	@echo "Exporting models to ONNX..."
	$(PYTHON) training/scripts/export_onnx.py \
		--detector $(MODEL_DIR)/retinaface.pth \
		--recognizer $(MODEL_DIR)/arcface.pth \
		--output $(MODEL_DIR)

# Convert to TensorRT
convert:
	@echo "Converting to TensorRT..."
	$(PYTHON) training/scripts/convert_tensorrt.py \
		--detector $(MODEL_DIR)/retinaface.onnx \
		--recognizer $(MODEL_DIR)/arcface.onnx \
		--output $(MODEL_DIR)

# Database
db-init:
	$(PYTHON) -c "from database.base import init_db; import asyncio; asyncio.run(init_db())"

db-migrate:
	alembic upgrade head

db-reset:
	alembic downgrade base
	alembic upgrade head

# Development
dev:
	uvicorn src.api.main:create_app --host 0.0.0.0 --port 8000 --reload --factory

frontend:
	cd frontend && npm run dev

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	ruff check src/ tests/
	mypy src/

format:
	black src/ tests/
	ruff check --fix src/ tests/

# Docker
docker-build:
	docker build -f docker/Dockerfile.training -t attendance-training .
	docker build -f docker/Dockerfile.jetson -t attendance-jetson .

docker-run:
	docker-compose -f docker/docker-compose.yml up

docker-jetson:
	docker build -f docker/Dockerfile.jetson -t attendance-jetson .

# Deployment
deploy-jetson:
	@echo "Deploying to Jetson..."
	rsync -avz --exclude '__pycache__' --exclude '.git' \
		models/*.onnx $(JETSON_HOST):/home/jetson/attendance/models/
	ssh $(JETSON_HOST) "cd /home/jetson/attendance && docker-compose up -d"

benchmark:
	$(PYTHON) -c "from src.inference.face_pipeline import FacePipeline; \
		p = FacePipeline('$(MODEL_DIR)'); p.benchmark()"

# Cleanup
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/
