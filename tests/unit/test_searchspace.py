"""Unit tests for search space enumeration (Python fallback)."""

import pytest
import numpy as np

from axiom.rust.bindings import RUST_AVAILABLE, RustSearchSpace
from axiom.encoders import EncoderRegistry, OHEEncoder, LabelEncoder, KMerEncoder


class TestRustSearchSpace:
    def _make_simple(self):
        return RustSearchSpace([
            {"name": "a", "kind": "categorical", "values": ["x", "y"]},
            {"name": "b", "kind": "numerical_discrete", "values": [1, 2, 3]},
        ])

    def test_n_discrete_candidates(self):
        ss = self._make_simple()
        assert ss.n_discrete_candidates == 6

    def test_parameter_names(self):
        ss = self._make_simple()
        assert ss.parameter_names == ["a", "b"]

    def test_enumerate(self):
        ss = self._make_simple()
        candidates = ss.enumerate()
        assert len(candidates) == 6
        # Each candidate should have both params
        for c in candidates:
            assert "a" in c
            assert "b" in c

    def test_enumerate_matrix(self):
        ss = self._make_simple()
        matrix = ss.enumerate_matrix()
        assert len(matrix) == 6
        assert all(len(row) == 2 for row in matrix)

    def test_continuous_only(self):
        ss = RustSearchSpace([
            {"name": "x", "kind": "numerical_continuous", "bounds": (0.0, 1.0)},
        ])
        assert ss.n_discrete_candidates == 1


class TestEncoders:
    def test_ohe_encoder(self):
        enc = OHEEncoder()
        result = enc.encode(["ABC", "BCD"])
        assert result.shape[0] == 2
        assert result.shape[1] > 0

    def test_label_encoder(self):
        enc = LabelEncoder(labels=["A", "B", "C"])
        result = enc.encode(["A", "B", "C"])
        assert result.shape == (3, 1)
        assert result[0, 0] == 0.0
        assert result[1, 0] == 1.0
        assert result[2, 0] == 2.0

    def test_kmer_encoder(self):
        enc = KMerEncoder(k=2, alphabet="ACGT")
        result = enc.encode(["ACGT", "TTGG"])
        assert result.shape[0] == 2
        assert result.shape[1] == 16  # 4^2

    def test_kmer_frequency(self):
        enc = KMerEncoder(k=1, alphabet="AC")
        result = enc.encode(["AACC"])
        # A: 2, C: 2, total: 4
        assert np.isclose(result[0, 0], 0.5)  # A freq
        assert np.isclose(result[0, 1], 0.5)  # C freq

    def test_registry_available(self):
        names = EncoderRegistry.available()
        assert "ohe" in names
        assert "label" in names
        assert "dna_kmer" in names

    def test_registry_get(self):
        enc = EncoderRegistry.get("ohe")
        assert enc.output_dim >= 0

    def test_registry_unknown(self):
        with pytest.raises(KeyError):
            EncoderRegistry.get("nonexistent_encoder")

    def test_encode_one_caching(self):
        enc = OHEEncoder(alphabet="AB")
        r1 = enc.encode_one("AB")
        r2 = enc.encode_one("AB")
        assert np.array_equal(r1, r2)
