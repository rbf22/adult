"""Built-in encoders: OHE, label, k-mer (no extra dependencies)."""

from __future__ import annotations

import numpy as np

from axiom.encoders.base import BaseEncoder


class OHEEncoder(BaseEncoder):
    """One-hot encoder for categorical/sequence data."""

    name = "ohe"

    def __init__(self, alphabet: str | None = None, **kwargs):
        super().__init__()
        if alphabet:
            self._alphabet = list(alphabet)
        else:
            self._alphabet = None
        self._output_dim = 0

    def _encode_one(self, raw: str) -> np.ndarray:
        chars = list(raw)
        if self._alphabet is None:
            self._alphabet = sorted(set(chars))
            self._output_dim = len(self._alphabet)

        char_to_idx = {c: i for i, c in enumerate(self._alphabet)}
        encoded = np.zeros(len(self._alphabet))
        for c in chars:
            if c in char_to_idx:
                encoded[char_to_idx[c]] += 1
        return encoded

    def encode(self, data: dict[str, str] | list[str]) -> np.ndarray:
        if isinstance(data, dict):
            values = list(data.values())
        else:
            values = list(data)

        if not values:
            return np.zeros((0, max(self._output_dim, 1)))

        if self._alphabet is None:
            all_chars = set()
            for v in values:
                all_chars.update(v)
            self._alphabet = sorted(all_chars)
            self._output_dim = len(self._alphabet)

        return super().encode(values)


class LabelEncoder(BaseEncoder):
    """Integer label encoder."""

    name = "label"

    def __init__(self, labels: list[str] | None = None, **kwargs):
        super().__init__()
        self._labels = labels
        self._output_dim = 1

    def _encode_one(self, raw: str) -> np.ndarray:
        if self._labels is None:
            return np.array([0.0])
        try:
            idx = self._labels.index(raw)
        except ValueError:
            idx = -1
        return np.array([float(idx)])

    def encode(self, data: dict[str, str] | list[str]) -> np.ndarray:
        if isinstance(data, dict):
            values = list(data.keys())
            if self._labels is None:
                self._labels = values
        else:
            values = list(data)
            if self._labels is None:
                self._labels = sorted(set(values))

        return super().encode(values)


class KMerEncoder(BaseEncoder):
    """k-mer frequency encoder for DNA/protein sequences."""

    name = "dna_kmer"

    def __init__(self, k: int = 3, alphabet: str = "ACGT", **kwargs):
        super().__init__()
        self.k = k
        self.alphabet = alphabet
        self._kmers = self._generate_kmers()
        self._kmer_to_idx = {kmer: i for i, kmer in enumerate(self._kmers)}
        self._output_dim = len(self._kmers)

    def _generate_kmers(self) -> list[str]:
        """Generate all possible k-mers from the alphabet."""
        if self.k == 0:
            return [""]
        kmers = [""]
        for _ in range(self.k):
            kmers = [kmer + c for kmer in kmers for c in self.alphabet]
        return kmers

    def _encode_one(self, raw: str) -> np.ndarray:
        encoded = np.zeros(len(self._kmers))
        seq = raw.upper()
        for i in range(len(seq) - self.k + 1):
            kmer = seq[i : i + self.k]
            if kmer in self._kmer_to_idx:
                encoded[self._kmer_to_idx[kmer]] += 1
        total = encoded.sum()
        if total > 0:
            encoded /= total
        return encoded


class ProteinKMerEncoder(BaseEncoder):
    """k-mer frequency encoder for protein sequences."""

    name = "protein_kmer"

    def __init__(self, k: int = 3, alphabet: str = "ACDEFGHIKLMNPQRSTVWY", **kwargs):
        super().__init__()
        self.k = k
        self.alphabet = alphabet
        self._kmers = self._generate_kmers()
        self._kmer_to_idx = {kmer: i for i, kmer in enumerate(self._kmers)}
        self._output_dim = len(self._kmers)

    def _generate_kmers(self) -> list[str]:
        if self.k == 0:
            return [""]
        kmers = [""]
        for _ in range(self.k):
            kmers = [kmer + c for kmer in kmers for c in self.alphabet]
        return kmers

    def _encode_one(self, raw: str) -> np.ndarray:
        encoded = np.zeros(len(self._kmers))
        seq = raw.upper()
        for i in range(len(seq) - self.k + 1):
            kmer = seq[i : i + self.k]
            if kmer in self._kmer_to_idx:
                encoded[self._kmer_to_idx[kmer]] += 1
        total = encoded.sum()
        if total > 0:
            encoded /= total
        return encoded


class SmilesMordredEncoder(BaseEncoder):
    """Mordred descriptor encoder for SMILES strings.

    Requires ``rdkit`` and ``mordred`` packages (install via
    ``pip install rdkit mordred``).

    Falls back to a simple character-frequency encoding if
    the optional dependencies are not available.
    """

    name = "smiles_mordred"

    def __init__(self, use_3d: bool = False, **kwargs):
        super().__init__()
        self.use_3d = use_3d
        self._output_dim = 0
        self._available = False
        try:
            from rdkit import Chem  # noqa: F401
            from mordred import Calculator, descriptors  # noqa: F401

            self._available = True
            self._calc = Calculator(descriptors, ignore_3D=not use_3d)
            self._output_dim = len(self._calc.descriptors)
        except ImportError:
            self._available = False
            self._fallback_alphabet = sorted(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789()[]=#@+-."
            )
            self._char_to_idx = {c: i for i, c in enumerate(self._fallback_alphabet)}
            self._output_dim = len(self._fallback_alphabet)

    def _encode_one(self, raw: str) -> np.ndarray:
        if self._available:
            from rdkit import Chem
            from mordred import Calculator, descriptors

            mol = Chem.MolFromSmiles(raw)
            if mol is None:
                return np.zeros(self._output_dim)
            result = self._calc(mol)
            vec = np.array([float(v) if v is not None else 0.0 for v in result])
            vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
            return vec
        else:
            encoded = np.zeros(self._output_dim)
            for c in raw:
                if c in self._char_to_idx:
                    encoded[self._char_to_idx[c]] += 1
            total = encoded.sum()
            if total > 0:
                encoded /= total
            return encoded


class ProteinESMEncoder(BaseEncoder):
    """ESM (Evolutionary Scale Modeling) encoder for protein sequences.

    Requires ``torch`` and ``esm`` packages (install via
    ``pip install torch esm``).

    Falls back to ``ProteinKMerEncoder`` if the optional
    dependencies are not available.
    """

    name = "protein_esm"

    def __init__(
        self,
        model_name: str = "esm2_t6_8M_UR50D",
        repr_layers: list[int] | None = None,
        **kwargs,
    ):
        super().__init__()
        self.model_name = model_name
        self.repr_layers = repr_layers or [33]
        self._available = False
        try:
            import torch  # noqa: F401
            import esm  # noqa: F401

            self._available = True
            self._model, self._alphabet, self._batch_converter = self._load_model()
            self._output_dim = 320  # ESM2_t6 has 320-dim embeddings
        except ImportError:
            self._available = False
            self._fallback = ProteinKMerEncoder(k=3)
            self._output_dim = self._fallback.output_dim

    def _load_model(self):
        import torch
        import esm

        model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        batch_converter = alphabet.get_batch_converter()
        model.eval()
        return model, alphabet, batch_converter

    def _encode_one(self, raw: str) -> np.ndarray:
        if self._available:
            import torch

            data = [("protein", raw)]
            _, _, batch_tokens = self._batch_converter(data)
            with torch.no_grad():
                results = self._model(batch_tokens, repr_layers=self.repr_layers, return_contacts=False)
            token_representations = results["representations"][self.repr_layers[-1]]
            # Mean pool over sequence (excluding BOS/EOS tokens)
            seq_len = len(raw)
            embedding = token_representations[0, 1 : seq_len + 1].mean(dim=0).numpy()
            return embedding
        else:
            return self._fallback._encode_one(raw)
