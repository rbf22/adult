"""Rust-accelerated functions with pure Python fallbacks."""

from axiom.rust.bindings import (
    RUST_AVAILABLE,
    RustSearchSpace,
    RustGPRegressor,
    rust_score_candidates,
)

__all__ = [
    "RUST_AVAILABLE",
    "RustSearchSpace",
    "RustGPRegressor",
    "rust_score_candidates",
]
