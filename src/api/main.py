"""
Edge AI Attendance System API

FastAPI application for face recognition based attendance.
"""

import argparse
import logging
import os
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse

from src.api.routes import (
    recognition_router,
    enrollment_router,
    employees_router,
    attendance_router,
    metrics_router,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Default paths
DEFAULT_DETECTOR_PATH = "models/retinaface.onnx"
DEFAULT_RECOGNIZER_PATH = "models/arcface.onnx"
DEFAULT_ANTISPOOFING_PATH = "models/minifasnet.onnx"
DEFAULT_EMBEDDINGS_PATH = "models/embeddings.pkl"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    logger.info("Starting Edge AI Attendance System...")

    # Initialize face pipeline
    try:
        from src.inference import FacePipeline, AttendanceTracker

        detector_path = getattr(app.state, "detector_path", DEFAULT_DETECTOR_PATH)
        recognizer_path = getattr(app.state, "recognizer_path", DEFAULT_RECOGNIZER_PATH)
        antispoofing_path = getattr(app.state, "antispoofing_path", DEFAULT_ANTISPOOFING_PATH)
        embeddings_path = getattr(app.state, "embeddings_path", DEFAULT_EMBEDDINGS_PATH)

        # Check if models exist
        if Path(detector_path).exists() and Path(recognizer_path).exists():
            app.state.face_pipeline = FacePipeline(
                detector_path=detector_path,
                recognizer_path=recognizer_path,
                antispoofing_path=antispoofing_path if Path(antispoofing_path).exists() else None,
                embedding_store_path=embeddings_path,
            )
            logger.info("Face pipeline initialized successfully")
        else:
            logger.warning(f"Model files not found. API will start without face pipeline.")
            logger.warning(f"Expected: {detector_path}, {recognizer_path}")
            app.state.face_pipeline = None

        # Initialize attendance tracker
        app.state.attendance_tracker = AttendanceTracker(
            cooldown_seconds=30,
            auto_checkout_hours=8,
        )
        logger.info("Attendance tracker initialized")

    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        app.state.face_pipeline = None
        app.state.attendance_tracker = None

    # Initialize database
    try:
        from database import init_db
        await init_db()
        logger.info("Database initialized")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")

    yield

    # Shutdown
    logger.info("Shutting down...")

    # Save embeddings
    if hasattr(app.state, "face_pipeline") and app.state.face_pipeline:
        try:
            app.state.face_pipeline.save_embeddings()
            logger.info("Embeddings saved")
        except Exception as e:
            logger.error(f"Failed to save embeddings: {e}")


def create_app(
    detector_path: str = DEFAULT_DETECTOR_PATH,
    recognizer_path: str = DEFAULT_RECOGNIZER_PATH,
    antispoofing_path: str = DEFAULT_ANTISPOOFING_PATH,
    embeddings_path: str = DEFAULT_EMBEDDINGS_PATH,
) -> FastAPI:
    """
    Create FastAPI application.

    Args:
        detector_path: Path to face detector model
        recognizer_path: Path to face recognizer model
        antispoofing_path: Path to anti-spoofing model
        embeddings_path: Path to embeddings store

    Returns:
        FastAPI application instance
    """
    app = FastAPI(
        title="Edge AI Attendance System",
        description="Face recognition based attendance system for edge deployment",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Store config in app state
    app.state.detector_path = detector_path
    app.state.recognizer_path = recognizer_path
    app.state.antispoofing_path = antispoofing_path
    app.state.embeddings_path = embeddings_path

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(recognition_router)
    app.include_router(enrollment_router)
    app.include_router(employees_router)
    app.include_router(attendance_router)
    app.include_router(metrics_router)

    # Static files for frontend
    static_dir = Path(__file__).parent.parent.parent / "frontend" / "dist"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Root redirect to docs
    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse(url="/docs")

    # Health check
    @app.get("/health", tags=["health"])
    async def health():
        return {
            "status": "healthy",
            "pipeline_ready": hasattr(app.state, "face_pipeline") and app.state.face_pipeline is not None,
            "tracker_ready": hasattr(app.state, "attendance_tracker") and app.state.attendance_tracker is not None,
        }

    return app


# Default app instance
app = create_app()


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    detector_path: str = DEFAULT_DETECTOR_PATH,
    recognizer_path: str = DEFAULT_RECOGNIZER_PATH,
    reload: bool = False,
):
    """
    Run the API server.

    Args:
        host: Server host
        port: Server port
        detector_path: Path to face detector model
        recognizer_path: Path to face recognizer model
        reload: Enable auto-reload
    """
    import uvicorn

    # Update app config
    app.state.detector_path = detector_path
    app.state.recognizer_path = recognizer_path

    logger.info(f"Starting server on {host}:{port}")
    logger.info(f"Detector: {detector_path}")
    logger.info(f"Recognizer: {recognizer_path}")

    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=reload,
    )


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Edge AI Attendance System API")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--detector", type=str, default=DEFAULT_DETECTOR_PATH, help="Detector model path")
    parser.add_argument("--recognizer", type=str, default=DEFAULT_RECOGNIZER_PATH, help="Recognizer model path")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")

    args = parser.parse_args()

    run_server(
        host=args.host,
        port=args.port,
        detector_path=args.detector,
        recognizer_path=args.recognizer,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
