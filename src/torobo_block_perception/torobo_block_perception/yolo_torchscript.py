"""CPU TorchScript YOLO26 detection and instance-mask inference."""

from dataclasses import dataclass
from pathlib import Path
import re
import time

import cv2
import numpy as np


CLASS_NAMES = {0: "castle_block_blue", 1: "castle_block_red"}


@dataclass
class Detection:
    """One inverse-letterboxed YOLO candidate."""

    bbox: np.ndarray
    confidence: float
    class_id: int
    class_name: str
    mask: np.ndarray | None
    inference_ms: float


def letterbox(image, size):
    """Return a fixed-size RGB tensor and inverse mapping metadata."""
    import torch

    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))
    resized = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    pad_width = size - resized_width
    pad_height = size - resized_height
    left = pad_width // 2
    top = pad_height // 2
    padded = cv2.copyMakeBorder(
        resized,
        top,
        pad_height - top,
        left,
        pad_width - left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(
        np.ascontiguousarray(rgb.transpose(2, 0, 1))
    ).float().unsqueeze(0) / 255.0
    return tensor, scale, left, top, resized_width, resized_height


class TorchscriptYolo:
    """Load one fixed-size end-to-end CPU export."""

    def __init__(self, model_path, confidence=0.25, threads=0):
        import torch

        self.torch = torch
        self.path = Path(model_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        size_match = re.search(r"_(320|416|512)\.torchscript\.pt$", self.path.name)
        if size_match is None:
            raise ValueError(f"fixed input size not found in {self.path.name}")
        self.size = int(size_match.group(1))
        self.segment = "_seg_" in self.path.name
        self.confidence = float(confidence)
        if threads > 0:
            torch.set_num_threads(int(threads))
        # Inter-op defaults to the full host core count.  Only one TorchScript
        # graph is evaluated at a time here, so extra inter-op workers add CPU
        # contention without adding frame throughput.  PyTorch only permits
        # changing this setting before parallel work starts; repeated model
        # construction in tests therefore needs the guarded fallback.
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self.model = torch.jit.load(str(self.path), map_location="cpu").eval()

    def infer(self, image):
        """Infer boxes and optional full-resolution instance masks."""
        tensor, scale, left, top, resized_width, resized_height = letterbox(
            image, self.size
        )
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model(tensor)
        inference_ms = (time.perf_counter() - started) * 1000.0
        if isinstance(output, (tuple, list)):
            predictions = output[0][0].detach().cpu().numpy()
            prototypes = output[1][0].detach().cpu().numpy()
        else:
            predictions = output[0].detach().cpu().numpy()
            prototypes = None
        predictions = predictions[predictions[:, 4] >= self.confidence]
        detections = []
        for prediction in predictions:
            input_box = prediction[:4].astype(np.float64)
            box = input_box.copy()
            box[[0, 2]] = (box[[0, 2]] - left) / scale
            box[[1, 3]] = (box[[1, 3]] - top) / scale
            box[[0, 2]] = np.clip(box[[0, 2]], 0, image.shape[1] - 1)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, image.shape[0] - 1)
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            class_id = int(round(float(prediction[5])))
            mask = None
            if prototypes is not None and len(prediction) >= 38:
                mask = self._decode_mask(
                    prediction[6:38],
                    prototypes,
                    input_box,
                    image.shape[:2],
                    left,
                    top,
                    resized_width,
                    resized_height,
                )
            detections.append(Detection(
                bbox=box,
                confidence=float(prediction[4]),
                class_id=class_id,
                class_name=CLASS_NAMES.get(class_id, str(class_id)),
                mask=mask,
                inference_ms=inference_ms,
            ))
        return detections

    def _decode_mask(
        self,
        coefficients,
        prototypes,
        input_box,
        image_shape,
        left,
        top,
        resized_width,
        resized_height,
    ):
        """Decode prototype coefficients and undo the 416 letterbox."""
        logits = coefficients @ prototypes.reshape(prototypes.shape[0], -1)
        probability = 1.0 / (1.0 + np.exp(-logits))
        probability = probability.reshape(prototypes.shape[1:])
        probability = cv2.resize(
            probability, (self.size, self.size), interpolation=cv2.INTER_LINEAR
        )
        input_roi = np.zeros((self.size, self.size), dtype=np.float32)
        x1, y1, x2, y2 = np.rint(input_box).astype(int)
        x1 = max(0, min(self.size - 1, x1))
        y1 = max(0, min(self.size - 1, y1))
        x2 = max(x1 + 1, min(self.size, x2))
        y2 = max(y1 + 1, min(self.size, y2))
        input_roi[y1:y2, x1:x2] = probability[y1:y2, x1:x2]
        unpadded = input_roi[
            top:top + resized_height,
            left:left + resized_width,
        ]
        restored = cv2.resize(
            unpadded,
            (image_shape[1], image_shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        return restored >= 0.50
