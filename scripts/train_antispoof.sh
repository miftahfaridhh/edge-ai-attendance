#!/bin/bash
# =============================================================================
# Training Script untuk Anti-Spoofing Model (MiniFASNet)
# =============================================================================
# Deskripsi: Train anti-spoofing model untuk liveness detection
# Penggunaan: ./scripts/train_antispoof.sh --data path/to/dataset
# =============================================================================

set -e

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Default values
DATA_DIR="data/datasets/antispoof"
MODEL="minifasnet"
EPOCHS=100
BATCH_SIZE=64
LEARNING_RATE=0.001
IMG_SIZE=80
DEVICE=""
OUTPUT_DIR="runs/antispoof"
NAME="exp"

# -----------------------------------------------------------------------------
# Parse arguments
# -----------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --data)
            DATA_DIR="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --lr)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --imgsz)
            IMG_SIZE="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --name)
            NAME="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --data DIR        Dataset directory (default: data/datasets/antispoof)"
            echo "  --model NAME      Model: minifasnet, minifasnetv2 (default: minifasnet)"
            echo "  --epochs N        Number of epochs (default: 100)"
            echo "  --batch N         Batch size (default: 64)"
            echo "  --lr FLOAT        Learning rate (default: 0.001)"
            echo "  --imgsz N         Input size (default: 80)"
            echo "  --device DEV      Device: cuda, cpu (default: auto)"
            echo "  --output DIR      Output directory (default: runs/antispoof)"
            echo "  --name NAME       Experiment name (default: exp)"
            echo ""
            echo "Dataset Structure:"
            echo "  data/datasets/antispoof/"
            echo "  ├── train/"
            echo "  │   ├── real/      # Real face images"
            echo "  │   └── fake/      # Spoof images (printed, screen, mask)"
            echo "  └── val/"
            echo "      ├── real/"
            echo "      └── fake/"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# -----------------------------------------------------------------------------
# Validate dataset
# -----------------------------------------------------------------------------
echo -e "${GREEN}=== Anti-Spoofing Model Training ===${NC}"
echo ""

if [ ! -d "$DATA_DIR" ]; then
    echo -e "${RED}Error: Dataset directory not found: $DATA_DIR${NC}"
    echo ""
    echo "Please prepare dataset with structure:"
    echo "  $DATA_DIR/"
    echo "  ├── train/"
    echo "  │   ├── real/     # Real face images"
    echo "  │   └── fake/     # Spoof images"
    echo "  └── val/"
    echo "      ├── real/"
    echo "      └── fake/"
    echo ""
    echo "Dataset sources:"
    echo "  - CASIA-FASD: http://www.cbsr.ia.ac.cn/english/FASDB_files/FAS.zip"
    echo "  - NUAA: Official website"
    echo "  - CelebA-Spoof: https://github.com/Davidzhangyuanhan/CelebA-Spoof"
    exit 1
fi

# Check train/val directories
if [ ! -d "$DATA_DIR/train/real" ] || [ ! -d "$DATA_DIR/train/fake" ]; then
    echo -e "${RED}Error: Missing train/real or train/fake directories${NC}"
    exit 1
fi

# Count images
TRAIN_REAL=$(find "$DATA_DIR/train/real" -type f \( -name "*.jpg" -o -name "*.png" \) | wc -l)
TRAIN_FAKE=$(find "$DATA_DIR/train/fake" -type f \( -name "*.jpg" -o -name "*.png" \) | wc -l)

echo "Dataset Statistics:"
echo "  Train Real: $TRAIN_REAL images"
echo "  Train Fake: $TRAIN_FAKE images"
echo ""

# -----------------------------------------------------------------------------
# Training configuration
# -----------------------------------------------------------------------------
echo "Training Configuration:"
echo "  Model:         $MODEL"
echo "  Epochs:        $EPOCHS"
echo "  Batch Size:    $BATCH_SIZE"
echo "  Learning Rate: $LEARNING_RATE"
echo "  Image Size:    ${IMG_SIZE}x${IMG_SIZE}"
echo "  Output:        $OUTPUT_DIR/$NAME"
echo ""

read -p "Start training? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    exit 0
fi

# -----------------------------------------------------------------------------
# Create training script if not exists
# -----------------------------------------------------------------------------
TRAIN_SCRIPT="training/scripts/train_antispoof.py"

if [ ! -f "$TRAIN_SCRIPT" ]; then
    mkdir -p training/scripts
    cat > "$TRAIN_SCRIPT" << 'PYTHON_SCRIPT'
"""
Anti-Spoofing Model Training Script
====================================
Train MiniFASNet untuk liveness detection
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


class MiniFASNet(nn.Module):
    """Simplified MiniFASNet for anti-spoofing"""

    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 4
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


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })

    return total_loss / len(loader), correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return total_loss / len(loader), correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--imgsz', type=int, default=80)
    parser.add_argument('--output', type=str, default='runs/antispoof')
    parser.add_argument('--name', type=str, default='exp')
    args = parser.parse_args()

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data transforms
    transform_train = transforms.Compose([
        transforms.Resize((args.imgsz, args.imgsz)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    transform_val = transforms.Compose([
        transforms.Resize((args.imgsz, args.imgsz)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Datasets
    train_dataset = datasets.ImageFolder(
        os.path.join(args.data, 'train'),
        transform=transform_train
    )
    val_dataset = datasets.ImageFolder(
        os.path.join(args.data, 'val'),
        transform=transform_val
    )

    print(f"Classes: {train_dataset.classes}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch, shuffle=False, num_workers=4)

    # Model
    model = MiniFASNet(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

    # Output directory
    output_dir = Path(args.output) / args.name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training
    best_acc = 0
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, output_dir / 'best.pth')
            print(f"Saved best model with acc: {val_acc:.4f}")

        # Save last model
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
        }, output_dir / 'last.pth')

    print(f"\nTraining complete! Best accuracy: {best_acc:.4f}")
    print(f"Models saved to: {output_dir}")


if __name__ == '__main__':
    main()
PYTHON_SCRIPT
fi

# -----------------------------------------------------------------------------
# Run training
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}Starting training...${NC}"

mkdir -p "$OUTPUT_DIR"

python "$TRAIN_SCRIPT" \
    --data "$DATA_DIR" \
    --epochs "$EPOCHS" \
    --batch "$BATCH_SIZE" \
    --lr "$LEARNING_RATE" \
    --imgsz "$IMG_SIZE" \
    --output "$OUTPUT_DIR" \
    --name "$NAME"

echo ""
echo -e "${GREEN}=== Training Complete! ===${NC}"
echo ""
echo "Best model: $OUTPUT_DIR/$NAME/best.pth"
echo ""
echo "Next steps:"
echo "  1. Export to ONNX: ./scripts/export_onnx.sh --model antispoof --weights $OUTPUT_DIR/$NAME/best.pth"
echo ""
