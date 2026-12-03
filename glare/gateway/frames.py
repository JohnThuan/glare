"""Client frame -> (small face crop, inverse affine) for the worker.

The browser runs a tiny face detector itself (2.5 MB) and sends the JPEG plus 5
landmarks. The gateway never runs detection, so the GPU only does the heavy part
(embedding). Landmarks come from the client, so they're validated: a lying client
can only misalign its own face, which lowers its own score. It can't fake a match.

To keep worker traffic small we crop just the face region (<= 192 px) and rewrite
the alignment matrix for the crop.
"""

from __future__ import annotations

import struct

import numpy as np

from glare.align import invert_affine, similarity_transform

ENROLL, VERIFY = 1, 2
HEADER = struct.Struct("<B10f")  # type + 5 landmarks (x, y)
MAX_JPEG = 300_000
MAX_CROP = 192


class FrameError(ValueError):
    pass


def parse_message(data: bytes) -> tuple[int, np.ndarray, bytes]:
    if len(data) < HEADER.size + 100:
        raise FrameError("message too small")
    if len(data) > HEADER.size + MAX_JPEG:
        raise FrameError("frame too large")
    kind, *lm = HEADER.unpack_from(data)
    if kind not in (ENROLL, VERIFY):
        raise FrameError("unknown message type")
    return kind, np.array(lm, np.float32).reshape(5, 2), data[HEADER.size:]


def decode_jpeg(jpeg: bytes) -> np.ndarray:
    import cv2

    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FrameError("not a decodable image")
    if img.shape[0] > 1080 or img.shape[1] > 1920:
        raise FrameError("frame larger than 1920x1080")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def validate_landmarks(lm: np.ndarray, w: int, h: int) -> None:
    if not np.all(np.isfinite(lm)):
        raise FrameError("landmarks not finite")
    margin = 0.25 * max(w, h)
    if (lm[:, 0] < -margin).any() or (lm[:, 0] > w + margin).any() or (lm[:, 1] < -margin).any() or (lm[:, 1] > h + margin).any():
        raise FrameError("landmarks outside the frame")
    eye_dist = float(np.linalg.norm(lm[1] - lm[0]))
    if eye_dist < 12:
        raise FrameError("face too small: move closer to the camera")


def crop_for_worker(rgb: np.ndarray, lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (crop uint8 HxWx3, inverse affine mapping 112x112 output -> crop pixels)."""
    import cv2

    h, w = rgb.shape[:2]
    validate_landmarks(lm, w, h)
    inv = invert_affine(similarity_transform(lm))  # output px -> frame px
    corners = np.array([[0, 0, 1], [111, 0, 1], [0, 111, 1], [111, 111, 1]], np.float32) @ inv.T
    x0, y0 = np.floor(corners.min(0)).astype(int) - 2
    x1, y1 = np.ceil(corners.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise FrameError("face is outside the frame")
    crop = rgb[y0:y1, x0:x1]
    s = min(1.0, MAX_CROP / max(crop.shape[:2]))
    if s < 1.0:
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                          interpolation=cv2.INTER_AREA)
    # frame px -> crop px is p' = s*(p - origin + 0.5) - 0.5 (pixel-centre convention; plain
    # s*(p - origin) would shift the face by up to half a pixel after resizing)
    a, b = inv[:, :2], inv[:, 2]
    if s < 1.0:
        shift = s * (b - [x0, y0] + 0.5) - 0.5
    else:
        shift = b - [x0, y0]
    inv_crop = np.hstack([s * a, shift[:, None]]).astype(np.float32)
    return np.ascontiguousarray(crop), inv_crop
