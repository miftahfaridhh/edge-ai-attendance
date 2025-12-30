#!/bin/bash
# =============================================================================
# Export Face Models ke ONNX Format
# =============================================================================
# Deskripsi: Export RetinaFace, ArcFace, dan MiniFASNet ke ONNX
# Penggunaan: ./scripts/export_onnx.sh --model [all|retinaface|arcface|antispoof]
# =============================================================================

set -e

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Default values
MODEL_TYPE="all"
WEIGHTS_DIR="models/weights"
OUTPUT_DIR="models/onnx"
OPSET=12

# RetinaFace settings
RETINAFACE_WEIGHTS="$WEIGHTS_DIR/retinaface/mobilenet0.25_Final.pth"
RETINAFACE_INPUT_SIZE=640

# ArcFace settings
ARCFACE_WEIGHTS="$WEIGHTS_DIR/arcface/w600k_r50.onnx"
ARCFACE_INPUT_SIZE=112

# AntiSpoof settings
ANTISPOOF_WEIGHTS="runs/antispoof/exp/best.pth"
ANTISPOOF_INPUT_SIZE=80

# -----------------------------------------------------------------------------
# Parse arguments
# -----------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL_TYPE="$2"
            shift 2
            ;;
        --weights)
            WEIGHTS="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --opset)
            OPSET="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --model TYPE    Model to export: all, retinaface, arcface, antispoof"
            echo "  --weights PATH  Custom weights path (for specific model)"
            echo "  --output DIR    Output directory (default: models/onnx)"
            echo "  --opset N       ONNX opset version (default: 12)"
            echo ""
            echo "Examples:"
            echo "  $0 --model all"
            echo "  $0 --model antispoof --weights runs/antispoof/exp/best.pth"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

mkdir -p "$OUTPUT_DIR"

# -----------------------------------------------------------------------------
# Export functions
# -----------------------------------------------------------------------------
export_retinaface() {
    echo -e "${GREEN}=== Exporting RetinaFace ===${NC}"

    local weights="${WEIGHTS:-$RETINAFACE_WEIGHTS}"
    local output="$OUTPUT_DIR/retinaface.onnx"

    if [ ! -f "$weights" ]; then
        echo -e "${RED}Error: Weights not found: $weights${NC}"
        echo "Run ./scripts/download_models.sh --retinaface first"
        return 1
    fi

    python << PYTHON_SCRIPT
import torch
import sys
sys.path.insert(0, 'src')

# Simplified RetinaFace export
# Note: Full implementation requires the complete RetinaFace model definition

print("Exporting RetinaFace to ONNX...")
print("Input: $weights")
print("Output: $output")
print("Input size: ${RETINAFACE_INPUT_SIZE}x${RETINAFACE_INPUT_SIZE}")

# Load checkpoint
checkpoint = torch.load("$weights", map_location='cpu')

# For actual export, you need the model definition
# This is a placeholder - implement based on your model architecture
print("")
print("Note: RetinaFace export requires model definition from:")
print("  - https://github.com/biubug6/Pytorch_Retinaface")
print("")
print("To export, clone the repo and run their export script,")
print("or use the pre-exported ONNX from InsightFace.")

PYTHON_SCRIPT
}

export_arcface() {
    echo -e "${GREEN}=== Checking ArcFace ===${NC}"

    local weights="${WEIGHTS:-$ARCFACE_WEIGHTS}"
    local output="$OUTPUT_DIR/arcface.onnx"

    # ArcFace dari InsightFace sudah dalam format ONNX
    if [ -f "$weights" ]; then
        echo "ArcFace already in ONNX format"
        cp "$weights" "$output"
        echo "Copied to: $output"
    else
        echo -e "${RED}Error: ArcFace ONNX not found: $weights${NC}"
        echo "Run ./scripts/download_models.sh --arcface first"
        return 1
    fi
}

export_antispoof() {
    echo -e "${GREEN}=== Exporting Anti-Spoofing Model ===${NC}"

    local weights="${WEIGHTS:-$ANTISPOOF_WEIGHTS}"
    local output="$OUTPUT_DIR/minifasnet.onnx"

    if [ ! -f "$weights" ]; then
        echo -e "${RED}Error: Weights not found: $weights${NC}"
        echo "Run ./scripts/train_antispoof.sh first"
        return 1
    fi

    python << PYTHON_SCRIPT
import torch
import torch.nn as nn

# MiniFASNet definition (same as training)
class MiniFASNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

print("Exporting MiniFASNet to ONNX...")
print("Input: $weights")
print("Output: $output")

# Load model
model = MiniFASNet(num_classes=2)
checkpoint = torch.load("$weights", map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Export
dummy_input = torch.randn(1, 3, $ANTISPOOF_INPUT_SIZE, $ANTISPOOF_INPUT_SIZE)
torch.onnx.export(
    model,
    dummy_input,
    "$output",
    export_params=True,
    opset_version=$OPSET,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    }
)

print(f"Exported successfully to: $output")

PYTHON_SCRIPT
}

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
echo -e "${GREEN}=== Export Models to ONNX ===${NC}"
echo ""

case $MODEL_TYPE in
    all)
        export_retinaface
        echo ""
        export_arcface
        echo ""
        export_antispoof
        ;;
    retinaface)
        export_retinaface
        ;;
    arcface)
        export_arcface
        ;;
    antispoof)
        export_antispoof
        ;;
    *)
        echo -e "${RED}Unknown model: $MODEL_TYPE${NC}"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}=== Export Complete! ===${NC}"
echo ""
echo "Exported models:"
ls -lh "$OUTPUT_DIR"/*.onnx 2>/dev/null || echo "No ONNX files found"
echo ""
echo "Next step: ./scripts/convert_tensorrt.sh"
