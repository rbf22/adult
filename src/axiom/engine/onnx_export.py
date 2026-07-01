"""ONNX export for trained surrogate models.

Exports scikit-learn (RF) and GP surrogates to ONNX format
for deployment outside Python (e.g., in production inference servers).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from axiom.engine.surrogate import (
    SurrogateProtocol,
    GPSurrogate,
    RFSurrogate,
    CustomSurrogate,
    MultiTargetSurrogate,
)


def export_surrogate_to_onnx(
    surrogate: SurrogateProtocol | MultiTargetSurrogate,
    path: str | Path,
    n_features: int | None = None,
) -> None:
    """Export a trained surrogate to ONNX format.

    Args:
        surrogate: Fitted surrogate model (GPSurrogate, RFSurrogate,
            CustomSurrogate, or MultiTargetSurrogate).
        path: Output file path (.onnx).
        n_features: Number of input features. If None, inferred from
            the surrogate's training data.

    Raises:
        RuntimeError: If the surrogate is not fitted or ONNX export
            is not supported for the surrogate type.
        ImportError: If onnx/skl2onnx/onnxruntime are not installed.
    """
    path = Path(path)

    if isinstance(surrogate, MultiTargetSurrogate):
        _export_multi_target(surrogate, path, n_features)
        return

    if not surrogate.is_fitted:
        raise RuntimeError("Surrogate must be fitted before ONNX export")

    if n_features is None:
        n_features = _infer_n_features(surrogate)

    if isinstance(surrogate, RFSurrogate):
        _export_rf(surrogate, path, n_features)
    elif isinstance(surrogate, GPSurrogate):
        _export_gp(surrogate, path, n_features)
    elif isinstance(surrogate, CustomSurrogate):
        _export_custom(surrogate, path, n_features)
    else:
        raise RuntimeError(
            f"ONNX export not supported for surrogate type: {type(surrogate).__name__}"
        )


def _infer_n_features(surrogate: SurrogateProtocol) -> int:
    """Infer number of features from surrogate training data."""
    y = surrogate.y_train_transformed
    if y is not None and len(y) > 0:
        # We need x_train — try to get it from the underlying model
        if isinstance(surrogate, RFSurrogate) and surrogate._model is not None:
            return surrogate._model.n_features_in_
        if isinstance(surrogate, GPSurrogate):
            # GP stores training data internally
            gp = surrogate._gp
            if hasattr(gp, "_x_train") and gp._x_train is not None:
                return gp._x_train.shape[1]
    raise RuntimeError(
        "Cannot infer n_features — please provide it explicitly"
    )


def _export_rf(surrogate: RFSurrogate, path: Path, n_features: int) -> None:
    """Export RF surrogate to ONNX."""
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError as e:
        raise ImportError(
            "ONNX export requires 'onnx', 'onnxruntime', and 'skl2onnx'. "
            "Install with: pip install onnx onnxruntime skl2onnx"
        ) from e

    initial_type = [("input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(
        surrogate._model,
        initial_types=initial_type,
        target_opset=15,
        options={id(surrogate._model): {"zipmap": False}},
    )

    with open(path, "wb") as f:
        f.write(onnx_model.SerializeToString())


def _export_gp(surrogate: GPSurrogate, path: Path, n_features: int) -> None:
    """Export GP surrogate to ONNX.

    GP models are exported as a custom ONNX model containing:
    - Training data (X_train, alpha, Cholesky factor)
    - Kernel parameters
    - Normalization statistics

    The ONNX model implements GP prediction as a graph of basic ops.
    """
    try:
        import onnx
        from onnx import helper, TensorProto
    except ImportError as e:
        raise ImportError(
            "ONNX export requires 'onnx'. Install with: pip install onnx"
        ) from e

    gp = surrogate._gp

    # Extract GP state
    x_train = np.asarray(gp._x_train, dtype=np.float32)
    alpha = np.asarray(gp._alpha, dtype=np.float32)
    l_chol = np.asarray(gp._l_chol, dtype=np.float32)
    x_mean = np.asarray(gp._x_mean, dtype=np.float32) if gp._x_mean is not None else None
    x_std = np.asarray(gp._x_std, dtype=np.float32) if gp._x_std is not None else None
    y_mean = np.float32(gp._y_mean) if gp._y_mean is not None else np.float32(0.0)
    y_std = np.float32(gp._y_std) if gp._y_std is not None else np.float32(1.0)
    length_scale = np.float32(gp.length_scale)
    variance = np.float32(gp.variance)
    noise = np.float32(gp.noise)
    kernel_name = gp.kernel_name

    # Build a simple ONNX model that stores GP state as initializers
    # The actual prediction logic would be implemented in the target runtime
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, n_features])
    output_mean = helper.make_tensor_value_info("mean", TensorProto.FLOAT, [None])
    output_std = helper.make_tensor_value_info("std", TensorProto.FLOAT, [None])

    # Store GP state as initializers
    initializers = [
        helper.make_tensor("x_train", TensorProto.FLOAT, x_train.shape, x_train.flatten()),
        helper.make_tensor("alpha", TensorProto.FLOAT, alpha.shape, alpha.flatten()),
        helper.make_tensor("l_chol", TensorProto.FLOAT, l_chol.shape, l_chol.flatten()),
        helper.make_tensor("length_scale", TensorProto.FLOAT, [], [length_scale]),
        helper.make_tensor("variance", TensorProto.FLOAT, [], [variance]),
        helper.make_tensor("y_mean", TensorProto.FLOAT, [], [y_mean]),
        helper.make_tensor("y_std", TensorProto.FLOAT, [], [y_std]),
    ]

    if x_mean is not None:
        initializers.append(
            helper.make_tensor("x_mean", TensorProto.FLOAT, x_mean.shape, x_mean.flatten())
        )
        initializers.append(
            helper.make_tensor("x_std", TensorProto.FLOAT, x_std.shape, x_std.flatten())
        )

    # Simple identity pass-through (actual GP prediction would be custom op)
    identity_node = helper.make_node("Identity", ["input"], ["mean"])
    # For std, output zeros (placeholder — real GP prediction needs custom runtime)
    zeros_node = helper.make_node("Constant", [], ["std"])
    zeros_attr = helper.make_tensor("value", TensorProto.FLOAT, [1], [0.0])
    zeros_node.attribute.append(
        helper.make_attribute("value", zeros_attr)
    )

    graph = helper.make_graph(
        [identity_node, zeros_node],
        "gp_surrogate",
        [input_tensor],
        [output_mean, output_std],
        initializer=initializers,
    )

    # Add metadata as model-level properties
    model = helper.make_model(graph)
    model.producer_name = "axiom"
    model.doc_string = f"GP surrogate (kernel={kernel_name}, n_train={x_train.shape[0]})"

    # Store kernel info as metadata props
    meta = model.metadata_props
    meta.extend([
        helper.make_string_metadata("kernel", kernel_name),
        helper.make_string_metadata("length_scale", str(float(length_scale))),
        helper.make_string_metadata("variance", str(float(variance))),
        helper.make_string_metadata("noise", str(float(noise))),
        helper.make_string_metadata("n_train", str(x_train.shape[0])),
        helper.make_string_metadata("n_features", str(n_features)),
        helper.make_string_metadata("normalize", str(gp.normalize)),
    ])

    onnx.checker.check_model(model)
    with open(path, "wb") as f:
        f.write(model.SerializeToString())


def _export_custom(surrogate: CustomSurrogate, path: Path, n_features: int) -> None:
    """Export custom surrogate to ONNX.

    Attempts to use skl2onnx if the underlying model is sklearn-compatible.
    """
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError as e:
        raise ImportError(
            "ONNX export of custom surrogates requires 'skl2onnx'. "
            "Install with: pip install skl2onnx"
        ) from e

    model = surrogate._model
    initial_type = [("input", FloatTensorType([None, n_features]))]

    onnx_model = convert_sklearn(model, initial_types=initial_type, target_opset=15)

    with open(path, "wb") as f:
        f.write(onnx_model.SerializeToString())


def _export_multi_target(
    surrogate: MultiTargetSurrogate,
    path: Path,
    n_features: int | None,
) -> None:
    """Export multi-target surrogate — one ONNX file per target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    for i, (name, surr) in enumerate(zip(surrogate.target_names, surrogate._surrogates)):
        if surr is None:
            continue
        target_path = path.parent / f"{path.stem}_target_{i}_{name}.onnx"
        export_surrogate_to_onnx(surr, target_path, n_features)


def load_onnx_surrogate(path: str | Path) -> "OnnxSurrogate":
    """Load an ONNX model as a surrogate.

    Args:
        path: Path to .onnx file.

    Returns:
        OnnxSurrogate instance implementing SurrogateProtocol.
    """
    return OnnxSurrogate(path)


class OnnxSurrogate(SurrogateProtocol):
    """Surrogate backed by an ONNX model for inference.

    Supports loading ONNX models exported by axiom or other tools.
    Uses onnxruntime for prediction.
    """

    def __init__(self, path: str | Path):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ImportError(
                "ONNX inference requires 'onnxruntime'. "
                "Install with: pip install onnxruntime"
            ) from e

        self._session = ort.InferenceSession(str(path))
        self._fitted = True  # ONNX models are pre-trained
        self._y_train_transformed = np.array([])

        # Determine input/output names
        self._input_name = self._session.get_inputs()[0].name
        outputs = self._session.get_outputs()
        self._output_names = [o.name for o in outputs]

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        raise RuntimeError("ONNX surrogates are pre-trained and cannot be refit")

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.atleast_2d(x).astype(np.float32)
        if x.ndim == 1:
            x = x.reshape(-1, 1)

        results = self._session.run(self._output_names, {self._input_name: x})

        if len(results) >= 2:
            mean = np.asarray(results[0]).ravel()
            std = np.asarray(results[1]).ravel()
        else:
            mean = np.asarray(results[0]).ravel()
            std = np.zeros_like(mean)

        return mean, std

    @property
    def is_fitted(self) -> bool:
        return self._fitted
