"""
RetinaFace detector with TensorRT/ONNX backend.

Optimized for edge deployment on Jetson Nano.
"""

import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, Union

import cv2
import numpy as np

from .anchor import AnchorGenerator
from .postprocess import nms, format_detections, filter_detections, FaceDetection

logger = logging.getLogger(__name__)


class RetinaFaceDetector:
    """
    RetinaFace face detector with TensorRT/ONNX backend.

    Supports:
    - TensorRT engine (.engine, .trt)
    - ONNX model (.onnx)

    Model outputs:
    - loc: Box regression, shape (1, num_anchors, 4)
    - conf: Classification, shape (1, num_anchors, 2)
    - landms: Landmarks, shape (1, num_anchors, 10)
    """

    def __init__(
        self,
        model_path: str,
        input_size: Tuple[int, int] = (320, 320),
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        device: str = "cuda",
    ):
        """
        Initialize RetinaFace detector.

        Args:
            model_path: Path to model file (.engine, .onnx)
            input_size: Model input size (height, width)
            conf_threshold: Confidence threshold for detection
            nms_threshold: NMS IoU threshold
            device: Device to use ('cuda' or 'cpu')
        """
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.device = device

        # Initialize backend
        self.backend = None
        self.engine = None
        self.session = None

        # Anchor generator
        self.anchor_gen = AnchorGenerator(
            image_size=input_size,
            steps=[8, 16, 32],
            min_sizes=[[16, 32], [64, 128], [256, 512]],
        )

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

        logger.info(f"Loaded RetinaFace model from {self.model_path}")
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

                # Handle dynamic shapes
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

            logger.info(f"TensorRT engine loaded with {len(self.inputs)} inputs, {len(self.outputs)} outputs")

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

        # Get input/output info
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        logger.info(f"ONNX model loaded with provider: {self.session.get_providers()[0]}")

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], float]:
        """
        Preprocess image for inference.

        Args:
            image: Input image (BGR, HWC)

        Returns:
            input_tensor: Preprocessed tensor (NCHW)
            original_size: Original image size (width, height)
            scale: Scale factor applied
        """
        original_h, original_w = image.shape[:2]
        original_size = (original_w, original_h)

        # Calculate scale to fit input size
        target_h, target_w = self.input_size
        scale = min(target_w / original_w, target_h / original_h)

        # Resize with aspect ratio preserved
        new_w = int(original_w * scale)
        new_h = int(original_h * scale)
        resized = cv2.resize(image, (new_w, new_h))

        # Pad to target size
        padded = np.zeros((target_h, target_w, 3), dtype=np.float32)
        padded[:new_h, :new_w] = resized

        # Normalize (RetinaFace uses mean subtraction)
        padded = padded.astype(np.float32)
        padded -= np.array([104.0, 117.0, 123.0], dtype=np.float32)

        # HWC to CHW, add batch dimension
        input_tensor = padded.transpose(2, 0, 1)[np.newaxis, ...]

        return input_tensor, original_size, scale

    def _infer_tensorrt(self, input_tensor: np.ndarray) -> Dict[str, np.ndarray]:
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

        # Copy outputs to host
        outputs = {}
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out["host"], out["device"], self.stream)

        self.stream.synchronize()

        for out in self.outputs:
            outputs[out["name"]] = out["host"].reshape(out["shape"])

        return outputs

    def _infer_onnx(self, input_tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """Run ONNX inference."""
        results = self.session.run(
            self.output_names,
            {self.input_name: input_tensor},
        )
        return {name: result for name, result in zip(self.output_names, results)}

    def infer(self, input_tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Run inference on preprocessed input.

        Args:
            input_tensor: Preprocessed input tensor

        Returns:
            Dictionary of output tensors
        """
        start = time.perf_counter()

        if self.backend == "tensorrt":
            outputs = self._infer_tensorrt(input_tensor)
        else:
            outputs = self._infer_onnx(input_tensor)

        inference_time = (time.perf_counter() - start) * 1000
        self._inference_times.append(inference_time)
        if len(self._inference_times) > 100:
            self._inference_times.pop(0)

        return outputs

    def postprocess(
        self,
        outputs: Dict[str, np.ndarray],
        original_size: Tuple[int, int],
        scale: float,
    ) -> List[FaceDetection]:
        """
        Postprocess network outputs.

        Args:
            outputs: Network output tensors
            original_size: Original image size (width, height)
            scale: Scale factor used in preprocessing

        Returns:
            List of face detections
        """
        # Extract outputs (handle different naming conventions)
        loc = None
        conf = None
        landms = None

        for name, tensor in outputs.items():
            name_lower = name.lower()
            if "loc" in name_lower or "bbox" in name_lower:
                loc = tensor
            elif "conf" in name_lower or "cls" in name_lower:
                conf = tensor
            elif "land" in name_lower:
                landms = tensor

        if loc is None or conf is None:
            # Try by output order
            output_list = list(outputs.values())
            if len(output_list) >= 3:
                loc, conf, landms = output_list[:3]
            else:
                raise ValueError("Cannot identify model outputs")

        # Decode predictions
        boxes, landmarks, scores = self.anchor_gen.decode(
            loc, conf, landms,
            scale=original_size,
            conf_threshold=self.conf_threshold,
        )

        if len(boxes) == 0:
            return []

        # Rescale to original size
        boxes = boxes / scale
        landmarks = landmarks / scale

        # Apply NMS
        keep = nms(boxes, scores, self.nms_threshold)

        # Format results
        detections = format_detections(boxes, landmarks, scores, keep)

        # Filter by size and boundaries
        detections = filter_detections(
            detections,
            min_size=20,
            max_detections=100,
            image_size=original_size,
        )

        return detections

    def detect(
        self,
        image: np.ndarray,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
    ) -> List[FaceDetection]:
        """
        Detect faces in image.

        Args:
            image: Input image (BGR, HWC)
            conf_threshold: Optional confidence threshold override
            nms_threshold: Optional NMS threshold override

        Returns:
            List of face detections
        """
        # Use instance thresholds if not overridden
        old_conf = self.conf_threshold
        old_nms = self.nms_threshold

        if conf_threshold is not None:
            self.conf_threshold = conf_threshold
        if nms_threshold is not None:
            self.nms_threshold = nms_threshold

        try:
            # Preprocess
            input_tensor, original_size, scale = self.preprocess(image)

            # Infer
            outputs = self.infer(input_tensor)

            # Postprocess
            detections = self.postprocess(outputs, original_size, scale)

            return detections

        finally:
            # Restore thresholds
            self.conf_threshold = old_conf
            self.nms_threshold = old_nms

    def detect_batch(
        self,
        images: List[np.ndarray],
    ) -> List[List[FaceDetection]]:
        """
        Detect faces in multiple images.

        Args:
            images: List of input images

        Returns:
            List of detection lists for each image
        """
        return [self.detect(img) for img in images]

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
        # Create dummy input
        dummy = np.random.randint(0, 255, (*self.input_size, 3), dtype=np.uint8)

        # Warmup
        for _ in range(warmup):
            self.detect(dummy)

        # Benchmark
        self._inference_times.clear()
        times = []

        for _ in range(iterations):
            start = time.perf_counter()
            self.detect(dummy)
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
