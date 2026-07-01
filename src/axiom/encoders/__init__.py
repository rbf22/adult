"""Pluggable encoding system for domain-specific data."""

from axiom.encoders.protocol import EncoderProtocol
from axiom.encoders.registry import EncoderRegistry
from axiom.encoders.base import BaseEncoder
from axiom.encoders.builtin import (
    OHEEncoder,
    LabelEncoder,
    KMerEncoder,
    ProteinKMerEncoder,
    SmilesMordredEncoder,
    ProteinESMEncoder,
)

# Register built-in encoders at import
EncoderRegistry.register("ohe")(OHEEncoder)
EncoderRegistry.register("label")(LabelEncoder)
EncoderRegistry.register("dna_kmer")(KMerEncoder)
EncoderRegistry.register("protein_kmer")(ProteinKMerEncoder)
EncoderRegistry.register("smiles_mordred")(SmilesMordredEncoder)
EncoderRegistry.register("protein_esm")(ProteinESMEncoder)

__all__ = [
    "EncoderProtocol",
    "EncoderRegistry",
    "BaseEncoder",
    "OHEEncoder",
    "LabelEncoder",
    "KMerEncoder",
    "ProteinKMerEncoder",
    "SmilesMordredEncoder",
    "ProteinESMEncoder",
]
