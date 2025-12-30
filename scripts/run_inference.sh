#!/bin/bash
# =============================================================================
# Run Face Recognition Inference
# =============================================================================
# Deskripsi: Menjalankan face detection, recognition, dan anti-spoofing
# Penggunaan: ./scripts/run_inference.sh --source 0
# =============================================================================

set -e

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Default values
SOURCE="0"
MODE="recognition"    # detection, recognition, enrollment
SHOW=true
SAVE=false
OUTPUT_DIR="outputs"

# Model paths
RETINAFACE_MODEL="models/tensorrt/retinaface_fp16.engine"
ARCFACE_MODEL="models/tensorrt/arcface_fp16.engine"
ANTISPOOF_MODEL="models/tensorrt/minifasnet_fp16.engine"

# Thresholds
FACE_THRESHOLD=0.5
RECOGNITION_THRESHOLD=0.6
ANTISPOOF_THRESHOLD=0.5

# -----------------------------------------------------------------------------
# Parse arguments
# -----------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --source|-s)
            SOURCE="$2"
            shift 2
            ;;
        --mode|-m)
            MODE="$2"
            shift 2
            ;;
        --no-show)
            SHOW=false
            shift
            ;;
        --save)
            SAVE=true
            shift
            ;;
        --output|-o)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --face-threshold)
            FACE_THRESHOLD="$2"
            shift 2
            ;;
        --rec-threshold)
            RECOGNITION_THRESHOLD="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --source, -s PATH     Input: 0 (webcam), video, image"
            echo "  --mode, -m MODE       Mode: detection, recognition, enrollment"
            echo "  --no-show             Don't display results"
            echo "  --save                Save results"
            echo "  --output, -o DIR      Output directory"
            echo "  --face-threshold F    Face detection threshold (default: 0.5)"
            echo "  --rec-threshold F     Recognition threshold (default: 0.6)"
            echo ""
            echo "Modes:"
            echo "  detection     - Face detection only"
            echo "  recognition   - Face detection + recognition"
            echo "  enrollment    - Enroll new faces"
            echo ""
            echo "Examples:"
            echo "  $0 --source 0 --mode recognition"
            echo "  $0 --source image.jpg --mode detection --save"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# -----------------------------------------------------------------------------
# Check models
# -----------------------------------------------------------------------------
echo -e "${GREEN}=== Face Recognition Inference ===${NC}"
echo ""

# Check if models exist (fallback to ONNX or PyTorch if TensorRT not available)
if [ ! -f "$RETINAFACE_MODEL" ]; then
    if [ -f "models/onnx/retinaface.onnx" ]; then
        RETINAFACE_MODEL="models/onnx/retinaface.onnx"
    elif [ -f "models/weights/retinaface/mobilenet0.25_Final.pth" ]; then
        RETINAFACE_MODEL="models/weights/retinaface/mobilenet0.25_Final.pth"
    else
        echo -e "${YELLOW}Warning: RetinaFace model not found${NC}"
    fi
fi

if [ ! -f "$ARCFACE_MODEL" ]; then
    if [ -f "models/onnx/arcface.onnx" ]; then
        ARCFACE_MODEL="models/onnx/arcface.onnx"
    else
        echo -e "${YELLOW}Warning: ArcFace model not found${NC}"
    fi
fi

echo "Configuration:"
echo "  Source:              $SOURCE"
echo "  Mode:                $MODE"
echo "  RetinaFace Model:    $RETINAFACE_MODEL"
echo "  ArcFace Model:       $ARCFACE_MODEL"
echo "  AntiSpoof Model:     $ANTISPOOF_MODEL"
echo "  Face Threshold:      $FACE_THRESHOLD"
echo "  Recognition Threshold: $RECOGNITION_THRESHOLD"
echo ""

mkdir -p "$OUTPUT_DIR"

# -----------------------------------------------------------------------------
# Run inference
# -----------------------------------------------------------------------------
echo -e "${YELLOW}Starting inference...${NC}"
echo "Press 'q' to quit, 's' to save frame"
echo ""

python << PYTHON_SCRIPT
import cv2
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

def main():
    source = "$SOURCE"
    mode = "$MODE"
    show = $( [ "$SHOW" = true ] && echo "True" || echo "False" )
    save = $( [ "$SAVE" = true ] && echo "True" || echo "False" )
    output_dir = Path("$OUTPUT_DIR")

    # Open video source
    if source == "0":
        cap = cv2.VideoCapture(0)
    elif source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open source {source}")
        return

    print(f"Source opened successfully")
    print(f"Frame size: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    frame_count = 0

    try:
        # Try to import face pipeline
        from inference.face_pipeline import FacePipeline
        pipeline = FacePipeline()
        print("Face pipeline loaded")
    except ImportError as e:
        print(f"Note: Face pipeline not available ({e})")
        print("Running in basic mode (OpenCV face detection)")
        pipeline = None
        # Use OpenCV's built-in face detector as fallback
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    while True:
        ret, frame = cap.read()
        if not ret:
            if source != "0" and not source.isdigit():
                print("End of video")
                break
            continue

        frame_count += 1

        # Process frame
        if pipeline is not None:
            # Use face pipeline
            results = pipeline.process(frame)
            # Draw results
            for face in results.get('faces', []):
                x1, y1, x2, y2 = face['bbox']
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

                if 'name' in face:
                    label = f"{face['name']} ({face.get('confidence', 0):.2f})"
                    cv2.putText(frame, label, (int(x1), int(y1)-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        else:
            # Fallback: OpenCV face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, "Face", (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Add FPS counter
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Show
        if show:
            cv2.imshow('Face Recognition', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                save_path = output_dir / f"frame_{frame_count}.jpg"
                cv2.imwrite(str(save_path), frame)
                print(f"Saved: {save_path}")

        # Save video
        if save and frame_count == 1:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(
                str(output_dir / 'output.mp4'),
                fourcc, 20.0,
                (frame.shape[1], frame.shape[0])
            )

        if save:
            out.write(frame)

    cap.release()
    if save:
        out.release()
    cv2.destroyAllWindows()

    print(f"\\nProcessed {frame_count} frames")

if __name__ == '__main__':
    main()

PYTHON_SCRIPT

echo ""
echo -e "${GREEN}=== Inference Complete! ===${NC}"

if [ "$SAVE" = true ]; then
    echo "Results saved to: $OUTPUT_DIR"
fi
