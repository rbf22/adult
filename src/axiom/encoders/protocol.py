"""Encoder protocol definition."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class EncoderProtocol(Protocol):
    """Protocol for encoders that transform raw representations into feature vectors."""

    name: str

    def encode(self, data: dict[str, str] | list[str]) -> np.ndarray:
        """Transform raw representations into feature vectors.

        Args:
            data: Either a dict mapping labels to raw representations,
                  or a list of raw representations.

        Returns:
            A 2D numpy array of shape (n_samples, n_features).
        """
        ...

    def encode_one(self, raw: str) -> np.ndarray:
        """Encode a single raw value into a feature vector."""
        ...

    @property
    def output_dim(self) -> int:
        """Dimensionality of encoded vectors."""
        ...
