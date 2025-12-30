"""Metrics API routes."""

import logging
import platform
import psutil
from typing import Dict, Any

from fastapi import APIRouter, Depends

from src.api.deps import get_face_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/metrics", tags=["metrics"])


def get_gpu_info() -> Dict[str, Any]:
    """Get GPU information using nvidia-smi."""
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )

        if result.returncode == 0:
            gpus = []
            for line in result.stdout.strip().split("\n"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    gpus.append({
                        "name": parts[0],
                        "memory_used_mb": float(parts[1]),
                        "memory_total_mb": float(parts[2]),
                        "memory_used_percent": round(float(parts[1]) / float(parts[2]) * 100, 1),
                        "gpu_utilization": float(parts[3]),
                        "temperature_c": float(parts[4]),
                    })
            return {"available": True, "gpus": gpus}
    except Exception as e:
        logger.debug(f"GPU info not available: {e}")

    return {"available": False, "gpus": []}


@router.get("")
async def get_metrics(pipeline = Depends(get_face_pipeline)):
    """Get current performance metrics."""
    metrics = {
        "fps": 0.0,
        "avg_frame_ms": 0.0,
        "is_running": False,
        "num_employees": 0,
    }

    if pipeline:
        metrics.update({
            "fps": round(pipeline.fps, 1),
            "avg_frame_ms": round(pipeline.avg_frame_time, 2),
            "is_running": True,
            "num_employees": pipeline.num_employees,
            "detector_avg_ms": round(pipeline.detector.avg_inference_time, 2),
            "recognizer_avg_ms": round(pipeline.recognizer.avg_inference_time, 2),
        })

    return metrics


@router.get("/system")
async def get_system_metrics():
    """Get system information."""
    # CPU info
    cpu_percent = psutil.cpu_percent(interval=0.1)
    cpu_count = psutil.cpu_count()

    # Memory info
    memory = psutil.virtual_memory()

    # Disk info
    disk = psutil.disk_usage("/")

    # GPU info
    gpu_info = get_gpu_info()

    return {
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "cpu": {
            "percent": cpu_percent,
            "count": cpu_count,
        },
        "memory": {
            "total_gb": round(memory.total / (1024**3), 2),
            "used_gb": round(memory.used / (1024**3), 2),
            "available_gb": round(memory.available / (1024**3), 2),
            "percent": memory.percent,
        },
        "disk": {
            "total_gb": round(disk.total / (1024**3), 2),
            "used_gb": round(disk.used / (1024**3), 2),
            "free_gb": round(disk.free / (1024**3), 2),
            "percent": round(disk.percent, 1),
        },
        "gpu": gpu_info,
    }


@router.post("/benchmark")
async def run_benchmark(
    iterations: int = 100,
    warmup: int = 10,
    pipeline = Depends(get_face_pipeline),
):
    """Run inference benchmark."""
    if not pipeline:
        return {"error": "Pipeline not initialized"}

    results = pipeline.benchmark(iterations=iterations, warmup=warmup)

    return {
        "success": True,
        "results": results,
    }


@router.get("/health")
async def health_check(pipeline = Depends(get_face_pipeline)):
    """Detailed health check."""
    status = {
        "status": "healthy",
        "components": {
            "api": True,
            "pipeline": pipeline is not None,
            "detector": False,
            "recognizer": False,
        },
    }

    if pipeline:
        status["components"]["detector"] = pipeline.detector is not None
        status["components"]["recognizer"] = pipeline.recognizer is not None

    # Overall status
    if not all(status["components"].values()):
        status["status"] = "degraded"

    return status
