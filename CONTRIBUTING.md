# Contributing to axiom

Thank you for your interest in contributing to axiom! This document outlines the process for contributing to the project.

## Development Setup

### Prerequisites

- Python 3.10+
- Rust toolchain (for building the native extension)
- [maturin](https://www.maturin.rs/) for building the Python/Rust hybrid package

### Getting Started

```bash
# Clone the repository
git clone https://github.com/example/axiom.git
cd axiom

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install in development mode with all dev dependencies
pip install maturin
maturin develop --release
pip install -e ".[dev,api,mcp,onnx,insights,visualization]"

# Verify installation
pytest tests/ -v
```

## Code Style

- **Python**: Follow [PEP 8](https://peps.python.org/pep-0008/) with line length 100
- **Linting**: `ruff check src/ tests/`
- **Type checking**: `mypy src/`
- **Formatting**: `ruff format src/ tests/`

## Testing

All new features must include tests. The test suite uses `pytest` with `pytest-asyncio`.

```bash
# Run all tests
pytest tests/ -v

# Run a specific test file
pytest tests/unit/test_high_priority.py -v

# Run with coverage
pytest tests/ --cov=axiom --cov-report=term-missing
```

### Test Organization

- `tests/unit/test_<feature>.py` — unit tests for each feature module
- Tests should be self-contained and not depend on external services
- Use `pytest.skip()` for tests requiring optional dependencies (e.g., ONNX, SHAP)
- Async tests are auto-detected (`asyncio_mode = "auto"` in `pyproject.toml`)

## Adding New Features

### New Recommender

1. Implement the `RecommenderProtocol` in `src/axiom/engine/recommender.py`
2. Add the kind to `RecommenderKind` enum in `src/axiom/models/recommenders.py`
3. Register in `create_recommender` and `create_recommender_for_space`
4. Export from `src/axiom/engine/__init__.py`
5. Add tests in `tests/unit/test_recommender.py`

### New Surrogate

1. Implement the `SurrogateProtocol` in `src/axiom/engine/surrogate.py`
2. Add the kind to `SurrogateKind` enum in `src/axiom/models/surrogates.py`
3. Register in `create_surrogate`
4. Export from `src/axiom/engine/__init__.py`
5. Add tests in `tests/unit/test_surrogate.py`

### New Acquisition Function

1. Implement in `src/axiom/engine/acquisition.py`
2. Add to `acquisition_values` dispatch
3. Export from `src/axiom/engine/__init__.py`
4. Add tests in `tests/unit/test_acquisition.py`

### New Encoder

1. Implement the `EncoderProtocol` in `src/axiom/encoders/builtin.py`
2. Register in `src/axiom/encoders/registry.py`
3. Export from `src/axiom/encoders/__init__.py`

## Pull Request Process

1. Create a feature branch: `git checkout -b feature/my-feature`
2. Write code and tests
3. Ensure all tests pass: `pytest tests/ -v`
4. Ensure linting passes: `ruff check src/ tests/`
5. Ensure types pass: `mypy src/`
6. Commit with a clear message
7. Open a pull request with a description of the changes

## License

By contributing, you agree that your contributions will be licensed under the Apache-2.0 License.
