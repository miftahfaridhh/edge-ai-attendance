#!/bin/bash
# =============================================================================
# Convert ONNX ke TensorRT untuk Face Recognition
# =============================================================================
# Deskripsi: Convert semua face models ke TensorRT engine
# Penggunaan: ./scripts/convert_tensorrt.sh --model [all|retinaface|arcface|antispoof]
# PENTING: Jalankan di Jetson Nano!
# =============================================================================

set -e

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Default values
MODEL_TYPE="all"
ONNX_DIR="models/onnx"
OUTPUT_DIR="models/tensorrt"
PRECISION="fp16"
WORKSPACE=1024

# -----------------------------------------------------------------------------
# Parse arguments
# -----------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL_TYPE="$2"
            shift 2
            ;;
        --precision)
            PRECISION="$2"
            shift 2
            ;;
        --workspace)
            WORKSPACE="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --model TYPE       Model: all, retinaface, arcface, antispoof"
            echo "  --precision MODE   Precision: fp32, fp16, int8 (default: fp16)"
            echo "  --workspace N      Workspace size in MB (default: 1024)"
            echo ""
            echo "NOTE: Run this on Jetson Nano!"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

mkdir -p "$OUTPUT_DIR"

# Check if on Jetson
if [ ! -f "/etc/nv_tegra_release" ]; then
    echo -e "${YELLOW}Warning: Not running on Jetson device${NC}"
    echo "TensorRT conversion should be done on target device"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 0
    fi
fi

# -----------------------------------------------------------------------------
# Convert function
# -----------------------------------------------------------------------------
convert_model() {
    local onnx_path=$1
    local output_name=$2
    local batch_size=${3:-1}

    local output_path="${OUTPUT_DIR}/${output_name}_${PRECISION}.engine"

    if [ ! -f "$onnx_path" ]; then
        echo -e "${RED}ONNX not found: $onnx_path${NC}"
        return 1
    fi

    echo -e "${YELLOW}Converting $onnx_path...${NC}"

    python << PYTHON_SCRIPT
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine(onnx_path, engine_path, precision='fp16', workspace_mb=1024):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # Parse ONNX
    print(f"Parsing ONNX: {onnx_path}")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(f"ONNX Parse Error: {parser.get_error(error)}")
            return None

    # Builder config
    config = builder.create_builder_config()
    config.max_workspace_size = workspace_mb * 1024 * 1024

    if precision == 'fp16' and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("Using FP16 precision")
    elif precision == 'int8' and builder.platform_has_fast_int8:
        config.set_flag(trt.BuilderFlag.INT8)
        print("Using INT8 precision")
    else:
        print("Using FP32 precision")

    # Build engine
    print("Building TensorRT engine (this may take several minutes)...")
    engine = builder.build_engine(network, config)

    if engine is None:
        print("Failed to build engine")
        return None

    # Serialize
    print(f"Saving engine to: {engine_path}")
    with open(engine_path, 'wb') as f:
        f.write(engine.serialize())

    return engine_path

result = build_engine("$onnx_path", "$output_path", "$PRECISION", $WORKSPACE)
if result:
    print(f"Successfully converted to: {result}")
else:
    print("Conversion failed!")
    exit(1)

PYTHON_SCRIPT

    echo -e "${GREEN}Converted: $output_path${NC}"
}

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
echo -e "${GREEN}=== Convert to TensorRT ===${NC}"
echo ""
echo "Precision: $PRECISION"
echo "Workspace: ${WORKSPACE}MB"
echo ""

case $MODEL_TYPE in
    all)
        convert_model "$ONNX_DIR/retinaface.onnx" "retinaface"
        echo ""
        convert_model "$ONNX_DIR/arcface.onnx" "arcface"
        echo ""
        convert_model "$ONNX_DIR/minifasnet.onnx" "minifasnet"
        ;;
    retinaface)
        convert_model "$ONNX_DIR/retinaface.onnx" "retinaface"
        ;;
    arcface)
        convert_model "$ONNX_DIR/arcface.onnx" "arcface"
        ;;
    antispoof)
        convert_model "$ONNX_DIR/minifasnet.onnx" "minifasnet"
        ;;
    *)
        echo -e "${RED}Unknown model: $MODEL_TYPE${NC}"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}=== Conversion Complete! ===${NC}"
echo ""
echo "TensorRT engines:"
ls -lh "$OUTPUT_DIR"/*.engine 2>/dev/null || echo "No engine files found"
echo ""
echo "Next step: ./scripts/run_inference.sh"
