"""SHAP-based feature importance for BO surrogates.

Provides feature importance analysis for trained surrogate models
using SHAP (SHapley Additive exPlanations) values. Falls back to
a built-in permutation importance when SHAP is not installed.
"""

from __future__ import annotations

import numpy as np

from axiom.engine.surrogate import (
    SurrogateProtocol,
    GPSurrogate,
    RFSurrogate,
    CustomSurrogate,
    MultiTargetSurrogate,
)


def compute_feature_importance(
    surrogate: SurrogateProtocol | MultiTargetSurrogate,
    x: np.ndarray,
    feature_names: list[str] | None = None,
    method: str = "auto",
) -> dict[str, np.ndarray]:
    """Compute feature importance for a trained surrogate.

    Args:
        surrogate: Fitted surrogate model.
        x: Background data samples for computing importance (n_samples, n_features).
        feature_names: Names for each feature. Defaults to ["x0", "x1", ...].
        method: Importance method: 'auto', 'shap', 'permutation', or 'tree'.

    Returns:
        Dict mapping feature names to importance values.
        For multi-target surrogates, values are arrays of shape (n_targets,).

    Raises:
        RuntimeError: If surrogate is not fitted.
    """
    if isinstance(surrogate, MultiTargetSurrogate):
        return _compute_multi_target_importance(surrogate, x, feature_names, method)

    if not surrogate.is_fitted:
        raise RuntimeError("Surrogate must be fitted before computing importance")

    if feature_names is None:
        n_features = x.shape[1]
        feature_names = [f"x{i}" for i in range(n_features)]

    if method == "auto":
        method = _select_method(surrogate)

    if method == "shap":
        return _shap_importance(surrogate, x, feature_names)
    elif method == "tree":
        return _tree_importance(surrogate, x, feature_names)
    elif method == "permutation":
        return _permutation_importance(surrogate, x, feature_names)
    else:
        return _permutation_importance(surrogate, x, feature_names)


def _select_method(surrogate: SurrogateProtocol) -> str:
    """Auto-select the best importance method for a surrogate."""
    if isinstance(surrogate, RFSurrogate):
        try:
            import shap
            return "shap"
        except ImportError:
            return "tree"
    return "permutation"


def _shap_importance(
    surrogate: SurrogateProtocol,
    x: np.ndarray,
    feature_names: list[str],
) -> dict[str, np.ndarray]:
    """Compute SHAP values for feature importance."""
    try:
        import shap
    except ImportError:
        return _permutation_importance(surrogate, x, feature_names)

    x = np.atleast_2d(x)
    if x.ndim == 1:
        x = x.reshape(-1, 1)

    if isinstance(surrogate, RFSurrogate):
        explainer = shap.TreeExplainer(surrogate._model)
        shap_values = explainer.shap_values(x)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        shap_values = np.abs(np.asarray(shap_values)).mean(axis=0)
        return {name: np.array(val) for name, val in zip(feature_names, shap_values)}

    elif isinstance(surrogate, GPSurrogate):
        # Use Kernel SHAP for GP
        def predict_fn(x_input):
            mean, _ = surrogate.predict(x_input)
            return mean

        explainer = shap.KernelExplainer(predict_fn, x[:1])
        shap_values = explainer.shap_values(x[:50])  # limit for speed
        shap_values = np.abs(np.asarray(shap_values)).mean(axis=0)
        return {name: np.array(val) for name, val in zip(feature_names, shap_values)}

    else:
        return _permutation_importance(surrogate, x, feature_names)


def _tree_importance(
    surrogate: SurrogateProtocol,
    x: np.ndarray,
    feature_names: list[str],
) -> dict[str, np.ndarray]:
    """Use built-in tree feature importance (RF only)."""
    if isinstance(surrogate, RFSurrogate) and surrogate._model is not None:
        importances = surrogate._model.feature_importances_
        return {name: np.array(val) for name, val in zip(feature_names, importances)}
    return _permutation_importance(surrogate, x, feature_names)


def _permutation_importance(
    surrogate: SurrogateProtocol,
    x: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 10,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute permutation importance for any surrogate.

    This is a model-agnostic fallback that measures how much
    prediction error increases when each feature is shuffled.
    """
    x = np.atleast_2d(x).astype(float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)

    rng = np.random.default_rng(seed)
    baseline_mean, _ = surrogate.predict(x)
    baseline = np.asarray(baseline_mean)

    n_features = x.shape[1]
    importances = np.zeros(n_features)

    for j in range(n_features):
        errors = []
        for _ in range(n_repeats):
            x_permuted = x.copy()
            rng.shuffle(x_permuted[:, j])
            perm_mean, _ = surrogate.predict(x_permuted)
            perm_pred = np.asarray(perm_mean)
            error = np.mean(np.abs(perm_pred - baseline))
            errors.append(error)
        importances[j] = np.mean(errors)

    return {name: np.array(val) for name, val in zip(feature_names, importances)}


def _compute_multi_target_importance(
    surrogate: MultiTargetSurrogate,
    x: np.ndarray,
    feature_names: list[str] | None,
    method: str,
) -> dict[str, np.ndarray]:
    """Compute importance for each target's surrogate."""
    if feature_names is None:
        feature_names = [f"x{i}" for i in range(x.shape[1])]

    result = {}
    for name, surr in zip(surrogate.target_names, surrogate._surrogates):
        if surr is None or not surr.is_fitted:
            result[name] = np.zeros(len(feature_names))
            continue
        target_importance = compute_feature_importance(surr, x, feature_names, method)
        # Stack into array
        result[name] = np.array([target_importance[fn] for fn in feature_names])

    return result


def feature_importance_summary(
    importance: dict[str, np.ndarray],
    top_k: int = 10,
) -> str:
    """Format feature importance as a human-readable summary.

    Args:
        importance: Dict from compute_feature_importance.
        top_k: Number of top features to show.

    Returns:
        Formatted string summary.
    """
    lines = []

    for target_name, values in importance.items():
        lines.append(f"Target: {target_name}")
        lines.append("-" * 40)

        # Sort features by importance
        if values.ndim == 0:
            lines.append(f"  importance = {float(values):.6f}")
        else:
            sorted_idx = np.argsort(-values)
            for rank, idx in enumerate(sorted_idx[:top_k]):
                lines.append(f"  {rank + 1}. Feature {idx}: {values[idx]:.6f}")

        lines.append("")

    return "\n".join(lines)
