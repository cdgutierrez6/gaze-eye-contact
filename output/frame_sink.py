"""Output port. The runner depends on this abstraction, not on the concrete sinks, so a
new output is a new class rather than an edit to the loop (dependency inversion).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class FrameSink(ABC):
    @abstractmethod
    def send(self, original: np.ndarray, corrected: np.ndarray, fps: float) -> bool:
        """Present one processed frame. Return False to request a clean shutdown."""

    def close(self) -> None:
        """Release any resources. Default: no-op."""
