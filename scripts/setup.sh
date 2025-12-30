#!/bin/bash
# =============================================================================
# Setup Script untuk Edge AI Attendance (Face Recognition)
# =============================================================================
# Deskripsi: Script ini akan menyiapkan environment untuk project
# Penggunaan: ./scripts/setup.sh
# =============================================================================

set -e

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}=== Setting up Edge AI Attendance System ===${NC}"

# -----------------------------------------------------------------------------
# 1. Check Python version
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[1/6] Checking Python version...${NC}"
PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
REQUIRED_VERSION="3.8"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    echo -e "${RED}Error: Python $REQUIRED_VERSION or higher is required${NC}"
    exit 1
fi
echo -e "Python version: $PYTHON_VERSION ${GREEN}OK${NC}"

# -----------------------------------------------------------------------------
# 2. Create virtual environment
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[2/6] Creating virtual environment...${NC}"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "Virtual environment created ${GREEN}OK${NC}"
else
    echo -e "Virtual environment already exists ${GREEN}OK${NC}"
fi

source venv/bin/activate

# -----------------------------------------------------------------------------
# 3. Install dependencies
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[3/6] Installing dependencies...${NC}"
pip install --upgrade pip

# Install project dependencies
pip install -e ".[inference]"

echo -e "Dependencies installed ${GREEN}OK${NC}"

# -----------------------------------------------------------------------------
# 4. Create directories
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[4/6] Creating directories...${NC}"
mkdir -p models/weights/retinaface
mkdir -p models/weights/arcface
mkdir -p models/weights/antispoof
mkdir -p models/onnx
mkdir -p models/tensorrt
mkdir -p data/faces
mkdir -p data/embeddings
mkdir -p data/datasets/antispoof
mkdir -p logs
mkdir -p outputs

echo -e "Directories created ${GREEN}OK${NC}"

# -----------------------------------------------------------------------------
# 5. Initialize database
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[5/6] Initializing database...${NC}"

# Check if PostgreSQL is available, otherwise use SQLite
if command -v psql &> /dev/null; then
    echo -e "PostgreSQL found. Configure DATABASE_URL in .env file."
else
    echo -e "${YELLOW}PostgreSQL not found. Using SQLite for development.${NC}"
fi

# Create .env file if not exists
if [ ! -f ".env" ]; then
    cat > .env << EOF
# Database Configuration
DATABASE_URL=sqlite:///./attendance.db

# Model Paths
RETINAFACE_MODEL=models/tensorrt/retinaface_fp16.engine
ARCFACE_MODEL=models/tensorrt/arcface_fp16.engine
ANTISPOOF_MODEL=models/tensorrt/minifasnet_fp16.engine

# Recognition Settings
FACE_THRESHOLD=0.5
RECOGNITION_THRESHOLD=0.6
ANTISPOOF_THRESHOLD=0.5

# API Settings
API_HOST=0.0.0.0
API_PORT=8000
EOF
    echo -e ".env file created ${GREEN}OK${NC}"
else
    echo -e ".env file already exists ${GREEN}OK${NC}"
fi

# -----------------------------------------------------------------------------
# 6. Verify installation
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[6/6] Verifying installation...${NC}"

python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
"

python3 -c "import cv2; print(f'OpenCV version: {cv2.__version__}')"

echo ""
echo -e "${GREEN}=== Setup Complete! ===${NC}"
echo ""
echo "Next steps:"
echo "  1. Activate environment: source venv/bin/activate"
echo "  2. Download models: ./scripts/download_models.sh"
echo "  3. Run server: python -m src.api.main"
echo ""
