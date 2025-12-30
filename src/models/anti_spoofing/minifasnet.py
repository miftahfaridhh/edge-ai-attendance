"""
MiniFASNet anti-spoofing model.

Detects presentation attacks (printed photos, screen displays).
"""

import logging
import time
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class AntiSpoofingDetector:
    """
    Anti-spoofing detector using MiniFASNet.

    Classifies faces as real or fake (spoof).
    Supports multiple scales for better accuracy.
    """

    def __init__(
        self,
        model_path: str,
        input_size: Tuple[int, int] = (80, 80),
        device: str = "cuda",
        threshold: float = 0.5,
    ):
        """
        Initialize anti-spoofing detector.

        Args:
            model_path: Path to model file (.engine, .onnx)
            input_size: Model input size (height, width)
            device: Device to use ('cuda' or 'cpu')
            threshold: Liveness threshold (score > threshold = real)
        """
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.device = device
        self.threshold = threshold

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

        logger.info(f"Loaded anti-spoofing model from {self.model_path}")

    def _load_tensorrt(self):
        """Load TensorRT engine."""
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit

            self.backend = "tensorrt"

            trt_logger = trt.Logger(trt.Logger.WARNING)
            with open(self.model_path, "rb") as f:
                engine_data = f.read()

            runtime = trt.Runtime(trt_logger)
            self.engine = runtime.deserialize_cuda_engine(engine_data)
            self.context = self.engine.create_execution_context()

            # Allocate buffers
            self.inputs = []
            self.outputs = []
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

    def preprocess(
        self,
        face_image: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """
        Preprocess face image for anti-spoofing.

        Args:
            face_image: Face image or full image
            bbox: Optional bounding box (x1, y1, x2, y2) to crop face

        Returns:
            Preprocessed tensor
        """
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            # Expand bbox slightly for anti-spoofing
            w, h = x2 - x1, y2 - y1
            x1 = max(0, int(x1 - w * 0.1))
            y1 = max(0, int(y1 - h * 0.1))
            x2 = min(face_image.shape[1], int(x2 + w * 0.1))
            y2 = min(face_image.shape[0], int(y2 + h * 0.1))
            face_image = face_image[y1:y2, x1:x2]

        # Resize
        face_resized = cv2.resize(face_image, self.input_size[::-1])

        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)

        # Normalize to [0, 1]
        face_normalized = face_rgb.astype(np.float32) / 255.0

        # HWC to CHW, add batch
        input_tensor = face_normalized.transpose(2, 0, 1)[np.newaxis, ...]

        return input_tensor

    def _infer_tensorrt(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run TensorRT inference."""
        import pycuda.driver as cuda

        np.copyto(self.inputs[0]["host"], input_tensor.ravel())
        cuda.memcpy_htod_async(
            self.inputs[0]["device"],
            self.inputs[0]["host"],
            self.stream,
        )

        for inp in self.inputs:
            self.context.set_tensor_address(inp["name"], int(inp["device"]))
        for out in self.outputs:
            self.context.set_tensor_address(out["name"], int(out["device"]))

        self.context.execute_async_v3(stream_handle=self.stream.handle)

        for out in self.outputs:
            cuda.memcpy_dtoh_async(out["host"], out["device"], self.stream)

        self.stream.synchronize()

        return self.outputs[0]["host"].reshape(self.outputs[0]["shape"])

    def _infer_onnx(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run ONNX inference."""
        return self.session.run(
            [self.output_name],
            {self.input_name: input_tensor},
        )[0]

    def check_liveness(
        self,
        image: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[bool, float]:
        """
        Check if face is real or spoofed.

        Args:
            image: Input image (BGR)
            bbox: Optional face bounding box

        Returns:
            (is_real, liveness_score)
        """
        start = time.perf_counter()

        # Preprocess
        input_tensor = self.preprocess(image, bbox)

        # Infer
        if self.backend == "tensorrt":
            output = self._infer_tensorrt(input_tensor)
        else:
            output = self._infer_onnx(input_tensor)

        inference_time = (time.perf_counter() - start) * 1000
        self._inference_times.append(inference_time)
        if len(self._inference_times) > 100:
            self._inference_times.pop(0)

        # Get liveness score (assume output is [fake_prob, real_prob] or single real_prob)
        output = output.squeeze()
        if len(output.shape) > 0 and output.shape[0] == 2:
            liveness_score = float(output[1])  # Real probability
        else:
            liveness_score = float(output)

        is_real = liveness_score > self.threshold

        return is_real, liveness_score

    def check_liveness_multi_scale(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        scales: List[float] = [1.0, 2.7, 4.0],
    ) -> Tuple[bool, float]:
        """
        Check liveness at multiple scales for better accuracy.

        Args:
            image: Input image (BGR)
            bbox: Face bounding box
            scales: List of scale factors

        Returns:
            (is_real, average_liveness_score)
        """
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        w, h = x2 - x1, y2 - y1

        scores = []
        for scale in scales:
            # Scale the bbox
            new_w = int(w * scale)
            new_h = int(h * scale)
            new_x1 = max(0, cx - new_w // 2)
            new_y1 = max(0, cy - new_h // 2)
            new_x2 = min(image.shape[1], cx + new_w // 2)
            new_y2 = min(image.shape[0], cy + new_h // 2)

            scaled_bbox = (new_x1, new_y1, new_x2, new_y2)
            _, score = self.check_liveness(image, scaled_bbox)
            scores.append(score)

        avg_score = sum(scores) / len(scores)
        is_real = avg_score > self.threshold

        return is_real, avg_score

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
        """Run inference benchmark."""
        dummy = np.random.randint(0, 255, (*self.input_size, 3), dtype=np.uint8)

        for _ in range(warmup):
            self.check_liveness(dummy)

        self._inference_times.clear()
        times = []

        for _ in range(iterations):
            start = time.perf_counter()
            self.check_liveness(dummy)
            times.append((time.perf_counter() - start) * 1000)

        return {
            "iterations": iterations,
            "avg_total_ms": np.mean(times),
            "min_ms": np.min(times),
            "max_ms": np.max(times),
            "fps": 1000.0 / np.mean(times),
        }


class DummyAntiSpoofing:
    """
    Dummy anti-spoofing detector for development.

    Always returns real (is_real=True) with random score.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def check_liveness(
        self,
        image: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[bool, float]:
        """Always return real with high score."""
        score = np.random.uniform(0.7, 0.95)
        return True, score

    def check_liveness_multi_scale(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        scales: List[float] = [1.0, 2.7, 4.0],
    ) -> Tuple[bool, float]:
        """Always return real."""
        return self.check_liveness(image, bbox)
