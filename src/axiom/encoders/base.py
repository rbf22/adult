"""Base encoder with caching and batch encoding support."""

from __future__ import annotations

import numpy as np


class BaseEncoder:
    """Base class for encoders with caching support.

    Subclasses must implement ``_encode_one`` and set ``_output_dim``.
    """

    name: str = "base"

    def __init__(self, **kwargs):
        self._cache: dict[str, np.ndarray] = {}
        self._output_dim: int = 0

    def encode(self, data: dict[str, str] | list[str]) -> np.ndarray:
        """Encode a batch of raw representations.

        Args:
            data: Either a dict mapping labels to raw values,
                  or a list of raw values.

        Returns:
            2D array of shape (n_samples, output_dim).
        """
        if isinstance(data, dict):
            values = list(data.values())
        else:
            values = list(data)

        if not values:
            return np.zeros((0, self.output_dim))

        encoded = np.array([self.encode_one(v) for v in values])
        if encoded.ndim == 1:
            encoded = encoded.reshape(-1, 1)
        return encoded

    def encode_one(self, raw: str) -> np.ndarray:
        """Encode a single raw value with caching."""
        if raw not in self._cache:
            self._cache[raw] = self._encode_one(raw)
        return self._cache[raw]

    def _encode_one(self, raw: str) -> np.ndarray:
        """Subclass: encode a single raw value."""
        raise NotImplementedError

    @property
    def output_dim(self) -> int:
        """Dimensionality of encoded vectors."""
        return self._output_dim
