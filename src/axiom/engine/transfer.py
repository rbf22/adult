"""Transfer learning for multi-campaign data sharing.

Allows mixing data from multiple campaigns to accelerate optimization
on a new, related problem. The key idea is that measurements from
previous campaigns on similar problems can inform the surrogate model
before any new measurements are made.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from axiom.engine.campaign import Campaign
    from axiom.models.campaign import CampaignConfig, Measurement


class TransferLearningConfig:
    """Configuration for transfer learning.

    Attributes:
        source_campaigns: List of source campaign IDs or Campaign objects.
        weight: How much to weight source data relative to target data.
        max_source_samples: Maximum number of source samples to use.
        similarity_threshold: Minimum similarity to include source data.
    """

    def __init__(
        self,
        source_campaigns: list[str | Campaign] | None = None,
        weight: float = 0.5,
        max_source_samples: int = 100,
        similarity_threshold: float = 0.0,
    ):
        self.source_campaigns = source_campaigns or []
        self.weight = weight
        self.max_source_samples = max_source_samples
        self.similarity_threshold = similarity_threshold


def compute_campaign_similarity(
    config_a: CampaignConfig,
    config_b: CampaignConfig,
) -> float:
    """Compute similarity between two campaign configurations.

    Similarity is based on:
    - Parameter name overlap (Jaccard)
    - Parameter kind compatibility
    - Target name overlap

    Returns:
        Similarity score in [0, 1].
    """
    params_a = {p.name: p.kind for p in config_a.search_space.parameters}
    params_b = {p.name: p.kind for p in config_b.search_space.parameters}

    names_a = set(params_a.keys())
    names_b = set(params_b.keys())

    if not names_a and not names_b:
        name_sim = 1.0
    else:
        name_sim = len(names_a & names_b) / len(names_a | names_b)

    # Kind compatibility for shared parameters
    shared = names_a & names_b
    if shared:
        kind_matches = sum(1 for n in shared if params_a[n] == params_b[n])
        kind_sim = kind_matches / len(shared)
    else:
        kind_sim = 0.0

    # Target similarity
    targets_a = {t.name for t in config_a.objective.get_targets()}
    targets_b = {t.name for t in config_b.objective.get_targets()}

    if not targets_a and not targets_b:
        target_sim = 1.0
    else:
        target_sim = len(targets_a & targets_b) / len(targets_a | targets_b)

    return 0.4 * name_sim + 0.3 * kind_sim + 0.3 * target_sim


def collect_transfer_data(
    source_campaigns: list[Campaign],
    target_config: CampaignConfig,
    config: TransferLearningConfig,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Collect and weight data from source campaigns for transfer learning.

    Args:
        source_campaigns: List of source Campaign objects.
        target_config: The target campaign's configuration.
        config: Transfer learning configuration.

    Returns:
        Tuple of (x_source, y_source, sample_weights) or (None, None, None).
    """
    target_param_names = target_config.search_space.parameter_names
    target_targets = target_config.objective.get_targets()
    target_target_names = {t.name for t in target_targets}

    all_x = []
    all_y = []
    all_weights = []

    for source in source_campaigns:
        similarity = compute_campaign_similarity(source.config, target_config)
        if similarity < config.similarity_threshold:
            continue

        source_param_names = source.config.search_space.parameter_names
        source_targets = source.config.objective.get_targets()

        # Find shared target
        shared_targets = [t for t in source_targets if t.name in target_target_names]
        if not shared_targets:
            continue

        target_name = shared_targets[0].name
        source_target = shared_targets[0]

        for m in source.state.measurements:
            # Map source params to target param space
            row = []
            for pname in target_param_names:
                if pname in source_param_names:
                    val = m.params.get(pname)
                    if val is None:
                        row.append(0.0)
                    elif isinstance(val, (int, float)):
                        row.append(float(val))
                    else:
                        param_spec = next(
                            (p for p in source.config.search_space.parameters if p.name == pname),
                            None,
                        )
                        if param_spec and param_spec.values:
                            try:
                                row.append(float(param_spec.values.index(val)))
                            except ValueError:
                                row.append(0.0)
                        else:
                            row.append(0.0)
                else:
                    row.append(0.0)

            raw_target = m.targets.get(target_name)
            if raw_target is None:
                continue

            y_val = source_target.transform(float(raw_target))
            weight = config.weight * similarity

            all_x.append(row)
            all_y.append(y_val)
            all_weights.append(weight)

            if len(all_x) >= config.max_source_samples:
                break

    if not all_x:
        return None, None, None

    return (
        np.array(all_x),
        np.array(all_y),
        np.array(all_weights),
    )


def augment_training_data(
    x_target: np.ndarray,
    y_target: np.ndarray,
    x_source: np.ndarray | None,
    y_source: np.ndarray | None,
    weights_source: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine target and source data for transfer learning.

    Args:
        x_target: Target training inputs.
        y_target: Target training outputs.
        x_source: Source training inputs (or None).
        y_source: Source training outputs (or None).
        weights_source: Per-sample weights for source data (or None).

    Returns:
        Tuple of (x_combined, y_combined, sample_weights).
    """
    n_target = len(x_target)
    target_weights = np.ones(n_target)

    if x_source is None or y_source is None or len(x_source) == 0:
        return x_target, y_target, target_weights

    x_combined = np.vstack([x_target, x_source])
    y_combined = np.concatenate([y_target, y_source])
    weights_combined = np.concatenate([target_weights, weights_source])

    return x_combined, y_combined, weights_combined
