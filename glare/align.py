"""Face alignment: map 5 detected landmarks onto ArcFace's canonical 112x112 template.

Every recognition model in this project expects faces aligned the same way, so
alignment is shared by the Python harness, the CPU reference of the CUDA kernel,
and (via the 2x3 matrix it returns) the GPU kernel itself.
"""

from __future__ import annotations

import numpy as np

# Where ArcFace expects the eyes, nose tip and mouth corners in a 112x112 crop.
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float32,
)


def similarity_transform(src: np.ndarray, dst: np.ndarray = ARCFACE_TEMPLATE) -> np.ndarray:
    """Least-squares similarity transform (rotation + uniform scale + shift), Umeyama 1991.

    Returns the 2x3 matrix M with dst ~= M @ [x, y, 1]. We use a similarity (not a
    full affine) so faces never get sheared: shearing distorts identity features.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s_c, d_c = src - mu_s, dst - mu_d
    cov = d_c.T @ s_c / n
    u, sig, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:  # avoid a reflection
        d[-1] = -1
    r = u @ np.diag(d) @ vt
    var_s = (s_c**2).sum() / n
    scale = (sig * d).sum() / var_s
    t = mu_d - scale * r @ mu_s
    m = np.zeros((2, 3), dtype=np.float32)
    m[:, :2] = scale * r
    m[:, 2] = t
    return m


def invert_affine(m: np.ndarray) -> np.ndarray:
    """Inverse of a 2x3 affine. The GPU kernel samples source pixels per output pixel,
    so it needs the output->input mapping."""
    a = np.vstack([m, [0, 0, 1]]).astype(np.float64)
    return np.linalg.inv(a)[:2].astype(np.float32)


def warp_bilinear(img: np.ndarray, m: np.ndarray, size: int = 112) -> np.ndarray:
    """Pure-numpy reference warp (bilinear, zero border). Bit-for-bit the same math as
    the CUDA kernel, which is why it exists: tests compare the two. Use cv2 for speed."""
    inv = invert_affine(m)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    sx = inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]
    sy = inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]
    x0, y0 = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    h, w = img.shape[:2]
    out = np.zeros((size, size, img.shape[2]), dtype=np.float32)

    def tap(yy, xx):
        ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        v = np.zeros((size, size, img.shape[2]), dtype=np.float32)
        v[ok] = img[yy[ok], xx[ok]]
        return v

    out += tap(y0, x0) * (1 - fx) * (1 - fy)
    out += tap(y0, x0 + 1) * fx * (1 - fy)
    out += tap(y0 + 1, x0) * (1 - fx) * fy
    out += tap(y0 + 1, x0 + 1) * fx * fy
    return out


def align(img: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray:
    """Fast path used by the harness (OpenCV)."""
    import cv2

    m = similarity_transform(landmarks, ARCFACE_TEMPLATE * (size / 112.0))
    return cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
