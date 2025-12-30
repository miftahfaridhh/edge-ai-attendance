"""
ArcFace face recognition model with TensorRT/ONNX backend.

Uses MobileFaceNet backbone for edge deployment.
"""

import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# Standard face alignment reference points (for 112x112 output)
REFERENCE_LANDMARKS = np.array([
    [38.2946, 51.6963],   # Left eye
    [73.5318, 51.5014],   # Right eye
    [56.0252, 71.7366],   # Nose tip
    [41.5493, 92.3655],   # Left mouth corner
    [70.7299, 92.2041],   # Right mouth corner
], dtype=np.float32)


def get_affine_transform(
    src_landmarks: np.ndarray,
    dst_landmarks: np.ndarray = REFERENCE_LANDMARKS,
) -> np.ndarray:
    """
    Calculate affine transformation matrix.

    Args:
        src_landmarks: Source landmarks, shape (5, 2)
        dst_landmarks: Destination landmarks, shape (5, 2)

    Returns:
        Affine transformation matrix, shape (2, 3)
    """
    src = src_landmarks.astype(np.float32)
    dst = dst_landmarks.astype(np.float32)

    # Use OpenCV's estimateAffinePartial2D for robust estimation
    transform, _ = cv2.estimateAffinePartial2D(src, dst)

    if transform is None:
        # Fallback to simple affine transform
        transform = cv2.getAffineTransform(src[:3], dst[:3])

    return transform


def align_face(
    image: np.ndarray,
    landmarks: np.ndarray,
    output_size: Tuple[int, int] = (112, 112),
) -> np.ndarray:
    """
    Align face using facial landmarks.

    Args:
        image: Input image (BGR)
        landmarks: 5-point facial landmarks, shape (5, 2)
        output_size: Output face size (width, height)

    Returns:
        Aligned face image
    """
    # Scale reference landmarks to output size
    scale_x = output_size[0] / 112.0
    scale_y = output_size[1] / 112.0
    dst_landmarks = REFERENCE_LANDMARKS.copy()
    dst_landmarks[:, 0] *= scale_x
    dst_landmarks[:, 1] *= scale_y

    # Get transformation matrix
    transform = get_affine_transform(landmarks, dst_landmarks)

    # Apply transformation
    aligned = cv2.warpAffine(
        image,
        transform,
        output_size,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    return aligned


class ArcFaceRecognizer:
    """
    ArcFace face recognition model.

    Extracts 512-dimensional embeddings from aligned face images.
    Uses MobileFaceNet backbone for efficient inference on edge devices.
    """

    def __init__(
        self,
        model_path: str,
        input_size: Tuple[int, int] = (112, 112),
        embedding_size: int = 512,
        device: str = "cuda",
    ):
        """
        Initialize ArcFace recognizer.

        Args:
            model_path: Path to model file (.engine, .onnx)
            input_size: Model input size (height, width)
            embedding_size: Embedding dimension
            device: Device to use ('cuda' or 'cpu')
        """
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.embedding_size = embedding_size
        self.device = device

        # Initialize backend
        self.backend = None
        self.engine = None
        self.session = None

        # Performance metrics
        self._inference_times: List[float] = []

        self._load_model()

    def _load_model(self):
        """Load model based on file extension."""
        suffix = self.model_path.suffix.lower()

        if suffix in [".engine", ".trt"]:
            self._load_tensorrt()
        elif suffix == ".onnx":
            self._load_onnx()
        else:
            raise ValueError(f"Unsupported model format: {suffix}")

        logger.info(f"Loaded ArcFace model from {self.model_path}")
        logger.info(f"Backend: {self.backend}, Input size: {self.input_size}")

    def _load_tensorrt(self):
        """Load TensorRT engine."""
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit

            self.backend = "tensorrt"

            # Load engine
            trt_logger = trt.Logger(trt.Logger.WARNING)
            with open(self.model_path, "rb") as f:
                engine_data = f.read()

            runtime = trt.Runtime(trt_logger)
            self.engine = runtime.deserialize_cuda_engine(engine_data)
            self.context = self.engine.create_execution_context()

            # Allocate buffers
            self.inputs = []
            self.outputs = []
            self.bindings = []
            self.stream = cuda.Stream()

            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                dtype = trt.nptype(self.engine.get_tensor_dtype(name))
                shape = self.engine.get_tensor_shape(name)

                if -1 in shape:
                    shape = tuple(1 if s == -1 else s for s in shape)

                size = int(np.prod(shape))
                host_mem = cuda.pagelocked_empty(size, dtype)
                device_mem = cuda.mem_alloc(host_mem.nbytes)

                self.bindings.append(int(device_mem))

                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.inputs.append({
                        "name": name,
                        "host": host_mem,
                        "device": device_mem,
                        "shape": shape,
                    })
                else:
                    self.outputs.append({
                        "name": name,
                        "host": host_mem,
                        "device": device_mem,
                        "shape": shape,
                    })

            logger.info("TensorRT engine loaded for ArcFace")

        except ImportError:
            logger.warning("TensorRT not available, falling back to ONNX")
            self._load_onnx()

    def _load_onnx(self):
        """Load ONNX model."""
        import onnxruntime as ort

        self.backend = "onnx"

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if self.device == "cpu":
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=providers,
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        logger.info(f"ONNX model loaded with provider: {self.session.get_providers()[0]}")

    def preprocess(self, face_image: np.ndarray) -> np.ndarray:
        """
        Preprocess aligned face image for inference.

        Args:
            face_image: Aligned face image (BGR, HWC)

        Returns:
            Preprocessed tensor (NCHW)
        """
        # Resize if needed
        h, w = face_image.shape[:2]
        if (h, w) != self.input_size:
            face_image = cv2.resize(face_image, self.input_size[::-1])

        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

        # Normalize to [-1, 1]
        face_normalized = (face_rgb.astype(np.float32) - 127.5) / 127.5

        # HWC to CHW, add batch dimension
        input_tensor = face_normalized.transpose(2, 0, 1)[np.newaxis, ...]

        return input_tensor

    def _infer_tensorrt(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run TensorRT inference."""
        import pycuda.driver as cuda

        # Copy input to device
        np.copyto(self.inputs[0]["host"], input_tensor.ravel())
        cuda.memcpy_htod_async(
            self.inputs[0]["device"],
            self.inputs[0]["host"],
            self.stream,
        )

        # Set tensor addresses
        for inp in self.inputs:
            self.context.set_tensor_address(inp["name"], int(inp["device"]))
        for out in self.outputs:
            self.context.set_tensor_address(out["name"], int(out["device"]))

        # Run inference
        self.context.execute_async_v3(stream_handle=self.stream.handle)

        # Copy output to host
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out["host"], out["device"], self.stream)

        self.stream.synchronize()

        return self.outputs[0]["host"].reshape(1, self.embedding_size)

    def _infer_onnx(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run ONNX inference."""
        result = self.session.run(
            [self.output_name],
            {self.input_name: input_tensor},
        )[0]
        return result

    def get_embedding(
        self,
        face_image: np.ndarray,
        landmarks: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Extract face embedding.

        Args:
            face_image: Face image (BGR). If landmarks provided, will be aligned.
            landmarks: Optional 5-point facial landmarks for alignment

        Returns:
            Normalized embedding vector, shape (512,)
        """
        # Align face if landmarks provided
        if landmarks is not None:
            face_image = align_face(face_image, landmarks, self.input_size)

        # Preprocess
        input_tensor = self.preprocess(face_image)

        # Infer
        start = time.perf_counter()

        if self.backend == "tensorrt":
            embedding = self._infer_tensorrt(input_tensor)
        else:
            embedding = self._infer_onnx(input_tensor)

        inference_time = (time.perf_counter() - start) * 1000
        self._inference_times.append(inference_time)
        if len(self._inference_times) > 100:
            self._inference_times.pop(0)

        # L2 normalize
        embedding = embedding.squeeze()
        embedding = embedding / np.linalg.norm(embedding)

        return embedding

    def get_embeddings_batch(
        self,
        face_images: List[np.ndarray],
        landmarks_list: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Extract embeddings for multiple faces.

        Args:
            face_images: List of face images
            landmarks_list: Optional list of landmarks for each face

        Returns:
            Embeddings array, shape (N, 512)
        """
        if landmarks_list is None:
            landmarks_list = [None] * len(face_images)

        embeddings = []
        for face, landmarks in zip(face_images, landmarks_list):
            emb = self.get_embedding(face, landmarks)
            embeddings.append(emb)

        return np.stack(embeddings)

    @property
    def avg_inference_time(self) -> float:
        """Average inference time in milliseconds."""
        if not self._inference_times:
            return 0.0
        return sum(self._inference_times) / len(self._inference_times)

    def benchmark(
        self,
        iterations: int = 100,
        warmup: int = 10,
    ) -> Dict[str, Any]:
        """
        Run inference benchmark.

        Args:
            iterations: Number of benchmark iterations
            warmup: Number of warmup iterations

        Returns:
            Benchmark results
        """
        # Create dummy aligned face
        dummy = np.random.randint(0, 255, (*self.input_size, 3), dtype=np.uint8)

        # Warmup
        for _ in range(warmup):
            self.get_embedding(dummy)

        # Benchmark
        self._inference_times.clear()
        times = []

        for _ in range(iterations):
            start = time.perf_counter()
            self.get_embedding(dummy)
            times.append((time.perf_counter() - start) * 1000)

        return {
            "iterations": iterations,
            "avg_total_ms": np.mean(times),
            "avg_inference_ms": self.avg_inference_time,
            "min_ms": np.min(times),
            "max_ms": np.max(times),
            "std_ms": np.std(times),
            "fps": 1000.0 / np.mean(times),
        }
