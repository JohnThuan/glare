"""Turning per-frame similarity scores into a decision a person can live with.

One bad frame (blink, head turn, lamp flicker) shouldn't flag anyone, so we decide
on the MEDIAN of the last few frames. And the system never auto-rejects: after a run
of non-matches the state becomes NEEDS_REVIEW and a human checks ID instead. Our
sweep shows false rejects fall unevenly across groups, so the safe failure mode is
"ask a person", never "you're out".
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

MATCH, CHECKING, NEEDS_REVIEW = "match", "checking", "needs_review"


@dataclass
class VerifyState:
    threshold: float
    window: int = 5
    review_after: int = 8  # consecutive low frames before handing off to a human
    scores: deque = field(default_factory=lambda: deque(maxlen=5))
    low_streak: int = 0
    status: str = CHECKING

    def update(self, score: float) -> str:
        if self.scores.maxlen != self.window:
            self.scores = deque(self.scores, maxlen=self.window)
        self.scores.append(score)
        self.low_streak = self.low_streak + 1 if score < self.threshold else 0
        if self.status == NEEDS_REVIEW:
            return self.status  # only a human clears this
        if self.low_streak >= self.review_after:
            self.status = NEEDS_REVIEW
        elif len(self.scores) >= min(3, self.window) and float(np.median(self.scores)) >= self.threshold:
            self.status = MATCH
        else:
            self.status = CHECKING
        return self.status


def build_template(embeddings: np.ndarray, min_agreement: float = 0.5) -> tuple[np.ndarray | None, str]:
    """Average enrollment embeddings into one template. If the frames disagree with each
    other (two people, bad lighting, someone holding up a photo halfway), refuse."""
    e = np.asarray(embeddings, dtype=np.float32)
    if len(e) < 3:
        return None, "need at least 3 good frames"
    sims = e @ e.T
    off = sims[~np.eye(len(e), dtype=bool)]
    if off.min() < min_agreement:
        return None, "frames don't agree: hold still, face the camera, good light"
    t = e.mean(0)
    return t / np.linalg.norm(t), "ok"
