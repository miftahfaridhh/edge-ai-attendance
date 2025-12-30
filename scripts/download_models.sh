#!/bin/bash
# =============================================================================
# Download Pretrained Models untuk Face Recognition
# =============================================================================
# Deskripsi: Download RetinaFace, ArcFace, dan MiniFASNet models
# Penggunaan: ./scripts/download_models.sh [--all|--retinaface|--arcface|--antispoof]
# =============================================================================

set -e

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Directories
WEIGHTS_DIR="models/weights"
mkdir -p "$WEIGHTS_DIR/retinaface"
mkdir -p "$WEIGHTS_DIR/arcface"
mkdir -p "$WEIGHTS_DIR/antispoof"

# -----------------------------------------------------------------------------
# Download functions
# -----------------------------------------------------------------------------
download_file() {
    local url=$1
    local output=$2
    local name=$3

    if [ -f "$output" ]; then
        echo -e "${YELLOW}$name already exists, skipping...${NC}"
        return 0
    fi

    echo -e "${YELLOW}Downloading $name...${NC}"
    wget -q --show-progress -O "$output" "$url"

    if [ $? -eq 0 ]; then
        echo -e "${GREEN}Downloaded $name successfully${NC}"
    else
        echo -e "${RED}Failed to download $name${NC}"
        return 1
    fi
}

download_retinaface() {
    echo -e "${GREEN}=== Downloading RetinaFace ===${NC}"

    # RetinaFace MobileNet (lightweight, good for edge)
    download_file \
        "https://github.com/biubug6/Pytorch_Retinaface/releases/download/v1.0/mobilenet0.25_Final.pth" \
        "$WEIGHTS_DIR/retinaface/mobilenet0.25_Final.pth" \
        "RetinaFace MobileNet"

    # RetinaFace ResNet50 (higher accuracy)
    download_file \
        "https://github.com/biubug6/Pytorch_Retinaface/releases/download/v1.0/Resnet50_Final.pth" \
        "$WEIGHTS_DIR/retinaface/Resnet50_Final.pth" \
        "RetinaFace ResNet50"
}

download_arcface() {
    echo -e "${GREEN}=== Downloading ArcFace ===${NC}"

    # Download InsightFace models (buffalo_l includes ArcFace)
    ARCFACE_URL="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
    ARCFACE_ZIP="$WEIGHTS_DIR/arcface/buffalo_l.zip"

    if [ ! -f "$WEIGHTS_DIR/arcface/w600k_r50.onnx" ]; then
        download_file "$ARCFACE_URL" "$ARCFACE_ZIP" "InsightFace Buffalo"

        echo -e "${YELLOW}Extracting ArcFace models...${NC}"
        cd "$WEIGHTS_DIR/arcface"
        unzip -o buffalo_l.zip
        cd - > /dev/null

        echo -e "${GREEN}ArcFace models extracted${NC}"
    else
        echo -e "${YELLOW}ArcFace models already exist, skipping...${NC}"
    fi

    # Alternative: MobileFaceNet (lebih ringan untuk edge)
    echo ""
    echo -e "${YELLOW}Downloading MobileFaceNet (lightweight alternative)...${NC}"

    # MobileFaceNet ONNX dari ONNX Model Zoo atau custom trained
    # Note: URL ini mungkin perlu disesuaikan dengan source yang tersedia
    if [ ! -f "$WEIGHTS_DIR/arcface/mobilefacenet.onnx" ]; then
        echo -e "${YELLOW}Note: MobileFaceNet will be exported from training${NC}"
        echo -e "${YELLOW}Or download from: https://github.com/onnx/models${NC}"
    fi
}

download_antispoof() {
    echo -e "${GREEN}=== Downloading Anti-Spoofing Model ===${NC}"

    # MiniFASNet dari Silent-Face-Anti-Spoofing
    # Note: Model ini biasanya perlu di-train atau download dari repo asli

    echo -e "${YELLOW}Anti-spoofing model options:${NC}"
    echo "1. Download pretrained from Silent-Face-Anti-Spoofing repo"
    echo "2. Train on CASIA-FASD or NUAA dataset"
    echo ""

    # Check if model exists
    if [ ! -f "$WEIGHTS_DIR/antispoof/minifasnet.pth" ]; then
        echo -e "${YELLOW}Creating placeholder for anti-spoof model...${NC}"
        echo -e "${YELLOW}Run ./scripts/train_antispoof.sh to train the model${NC}"

        # Download dari repo Silent-Face-Anti-Spoofing jika tersedia
        # Atau gunakan script training
        cat > "$WEIGHTS_DIR/antispoof/README.md" << EOF
# Anti-Spoofing Model

## Option 1: Download Pretrained
Download from Silent-Face-Anti-Spoofing repository:
https://github.com/minivision-ai/Silent-Face-Anti-Spoofing

## Option 2: Train Custom Model
Run the training script:
\`\`\`bash
./scripts/train_antispoof.sh --data data/datasets/antispoof
\`\`\`

## Datasets
- CASIA-FASD: http://www.cbsr.ia.ac.cn/english/FASDB_files/FAS.zip
- NUAA: Download from official source
- CelebA-Spoof: https://github.com/Davidzhangyuanhan/CelebA-Spoof
EOF
    fi
}

# -----------------------------------------------------------------------------
# Parse arguments
# -----------------------------------------------------------------------------
MODEL_TYPE=${1:-"--all"}

echo -e "${GREEN}=== Downloading Face Recognition Models ===${NC}"
echo ""

case $MODEL_TYPE in
    --all)
        download_retinaface
        echo ""
        download_arcface
        echo ""
        download_antispoof
        ;;
    --retinaface)
        download_retinaface
        ;;
    --arcface)
        download_arcface
        ;;
    --antispoof)
        download_antispoof
        ;;
    --help|-h)
        echo "Usage: $0 [--all|--retinaface|--arcface|--antispoof]"
        echo ""
        echo "Options:"
        echo "  --all         Download all models (default)"
        echo "  --retinaface  Download RetinaFace (face detection)"
        echo "  --arcface     Download ArcFace (face recognition)"
        echo "  --antispoof   Download MiniFASNet (anti-spoofing)"
        exit 0
        ;;
    *)
        echo -e "${RED}Unknown option: $MODEL_TYPE${NC}"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}=== Download Complete! ===${NC}"
echo ""
echo "Downloaded models:"
find "$WEIGHTS_DIR" -type f \( -name "*.pth" -o -name "*.onnx" \) -exec ls -lh {} \;
echo ""
echo "Next steps:"
echo "  1. Export to ONNX: ./scripts/export_onnx.sh"
echo "  2. Convert to TensorRT: ./scripts/convert_tensorrt.sh"
echo ""
