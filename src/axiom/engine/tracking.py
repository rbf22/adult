"""Experiment tracking integration for axiom BO campaigns.

Provides hooks for logging BO campaign events to external tracking systems:
- MLflow (https://mlflow.org/)
- Weights & Biases (https://wandb.ai/)
- Generic callback-based logging

All integrations are optional — they gracefully degrade when the
tracking library is not installed.

Example:
    tracker = MLflowTracker(experiment_name="my_bo_run")
    campaign.add_tracker(tracker)
    # Now all recommend/add_measurements calls are logged
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger("axiom.tracking")


class Tracker(ABC):
    """Abstract base class for experiment trackers."""

    @abstractmethod
    def log_campaign_start(self, campaign_id: str, config: dict) -> None:
        """Log campaign creation."""
        ...

    @abstractmethod
    def log_recommendation(self, campaign_id: str, recommendations: list[dict]) -> None:
        """Log a batch of recommendations."""
        ...

    @abstractmethod
    def log_measurement(self, campaign_id: str, measurement: dict, iteration: int) -> None:
        """Log a single measurement."""
        ...

    @abstractmethod
    def log_metric(self, campaign_id: str, key: str, value: float, step: int | None = None) -> None:
        """Log a scalar metric."""
        ...

    @abstractmethod
    def log_params(self, campaign_id: str, params: dict) -> None:
        """Log parameters/configuration."""
        ...

    @abstractmethod
    def log_convergence(self, campaign_id: str, best_value: float, iteration: int) -> None:
        """Log convergence info."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Clean up resources."""
        ...


class CallbackTracker(Tracker):
    """Simple tracker that calls user-provided callbacks.

    Useful for custom logging without external dependencies.

    Args:
        on_event: Callable(event_type: str, data: dict) -> None.
    """

    def __init__(self, on_event=None) -> None:
        self._on_event = on_event or (lambda etype, data: None)

    def log_campaign_start(self, campaign_id: str, config: dict) -> None:
        self._on_event("campaign_start", {"campaign_id": campaign_id, "config": config})

    def log_recommendation(self, campaign_id: str, recommendations: list[dict]) -> None:
        self._on_event("recommendation", {"campaign_id": campaign_id, "recommendations": recommendations})

    def log_measurement(self, campaign_id: str, measurement: dict, iteration: int) -> None:
        self._on_event("measurement", {
            "campaign_id": campaign_id,
            "measurement": measurement,
            "iteration": iteration,
        })

    def log_metric(self, campaign_id: str, key: str, value: float, step: int | None = None) -> None:
        self._on_event("metric", {"campaign_id": campaign_id, "key": key, "value": value, "step": step})

    def log_params(self, campaign_id: str, params: dict) -> None:
        self._on_event("params", {"campaign_id": campaign_id, "params": params})

    def log_convergence(self, campaign_id: str, best_value: float, iteration: int) -> None:
        self._on_event("convergence", {
            "campaign_id": campaign_id,
            "best_value": best_value,
            "iteration": iteration,
        })

    def close(self) -> None:
        self._on_event("close", {})


class MLflowTracker(Tracker):
    """MLflow experiment tracker.

    Logs campaigns as MLflow runs, with recommendations and measurements
    logged as metrics and artifacts.

    Args:
        experiment_name: MLflow experiment name.
        tracking_uri: MLflow tracking URI (defaults to local).
        tags: Additional tags for all runs.
    """

    def __init__(
        self,
        experiment_name: str = "axiom_bo",
        tracking_uri: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        try:
            import mlflow
            self._mlflow = mlflow
            if tracking_uri:
                mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
            self._tags = tags or {}
            self._runs: dict[str, Any] = {}
        except ImportError:
            raise ImportError(
                "MLflowTracker requires 'mlflow'. Install with: pip install mlflow"
            )

    def log_campaign_start(self, campaign_id: str, config: dict) -> None:
        run = self._mlflow.start_run(run_name=f"campaign_{campaign_id[:8]}")
        self._runs[campaign_id] = run
        self._mlflow.log_params({"campaign_id": campaign_id, **self._tags})
        self._mlflow.log_param("config", str(config))

    def log_recommendation(self, campaign_id: str, recommendations: list[dict]) -> None:
        if campaign_id in self._runs:
            self._mlflow.log_metric("n_recommendations", len(recommendations))

    def log_measurement(self, campaign_id: str, measurement: dict, iteration: int) -> None:
        if campaign_id in self._runs:
            for key, value in measurement.items():
                if isinstance(value, (int, float)):
                    self._mlflow.log_metric(f"param_{key}", float(value), step=iteration)

    def log_metric(self, campaign_id: str, key: str, value: float, step: int | None = None) -> None:
        if campaign_id in self._runs:
            self._mlflow.log_metric(key, value, step=step)

    def log_params(self, campaign_id: str, params: dict) -> None:
        if campaign_id in self._runs:
            self._mlflow.log_params(params)

    def log_convergence(self, campaign_id: str, best_value: float, iteration: int) -> None:
        if campaign_id in self._runs:
            self._mlflow.log_metric("best_value", best_value, step=iteration)

    def close(self) -> None:
        for campaign_id in list(self._runs.keys()):
            self._mlflow.end_run()
            del self._runs[campaign_id]


class WandBTracker(Tracker):
    """Weights & Biases experiment tracker.

    Logs campaigns as W&B runs.

    Args:
        project: W&B project name.
        entity: W&B entity/team name.
        tags: Additional tags for all runs.
    """

    def __init__(
        self,
        project: str = "axiom_bo",
        entity: str | None = None,
        tags: list[str] | None = None,
    ) -> None:
        try:
            import wandb
            self._wandb = wandb
            self._project = project
            self._entity = entity
            self._tags = tags or []
            self._runs: dict[str, Any] = {}
        except ImportError:
            raise ImportError(
                "WandBTracker requires 'wandb'. Install with: pip install wandb"
            )

    def log_campaign_start(self, campaign_id: str, config: dict) -> None:
        run = self._wandb.init(
            project=self._project,
            entity=self._entity,
            name=f"campaign_{campaign_id[:8]}",
            tags=self._tags + ["axiom"],
            config=config,
        )
        self._runs[campaign_id] = run

    def log_recommendation(self, campaign_id: str, recommendations: list[dict]) -> None:
        if campaign_id in self._runs:
            self._wandb.log({"n_recommendations": len(recommendations)})

    def log_measurement(self, campaign_id: str, measurement: dict, iteration: int) -> None:
        if campaign_id in self._runs:
            log_dict = {"iteration": iteration}
            for key, value in measurement.items():
                if isinstance(value, (int, float)):
                    log_dict[f"param_{key}"] = float(value)
            self._wandb.log(log_dict)

    def log_metric(self, campaign_id: str, key: str, value: float, step: int | None = None) -> None:
        if campaign_id in self._runs:
            self._wandb.log({key: value}, step=step)

    def log_params(self, campaign_id: str, params: dict) -> None:
        if campaign_id in self._runs:
            self._wandb.config.update(params, allow_val_change=True)

    def log_convergence(self, campaign_id: str, best_value: float, iteration: int) -> None:
        if campaign_id in self._runs:
            self._wandb.log({"best_value": best_value, "iteration": iteration})

    def close(self) -> None:
        for campaign_id in list(self._runs.keys()):
            self._wandb.finish()
            del self._runs[campaign_id]


class TrackingMixin:
    """Mixin to add tracking support to Campaign.

    Usage:
        class TrackedCampaign(Campaign, TrackingMixin):
            pass

    Or simply call tracker methods manually from campaign hooks.
    """

    _trackers: list[Tracker] = []

    def add_tracker(self, tracker: Tracker) -> None:
        """Add an experiment tracker."""
        if not hasattr(self, "_trackers"):
            self._trackers = []
        self._trackers.append(tracker)
        tracker.log_campaign_start(self.state.id, self.config.model_dump(mode="json"))

    def remove_tracker(self, tracker: Tracker) -> None:
        """Remove a tracker."""
        if hasattr(self, "_trackers") and tracker in self._trackers:
            self._trackers.remove(tracker)

    def _notify_trackers(self, event: str, **kwargs) -> None:
        """Notify all trackers of an event."""
        if not hasattr(self, "_trackers"):
            return
        for tracker in self._trackers:
            try:
                method = getattr(tracker, event, None)
                if method:
                    method(self.state.id, **kwargs)
            except Exception as e:
                logger.warning("Tracker %s failed on %s: %s", type(tracker).__name__, event, e)

    def close_trackers(self) -> None:
        """Close all trackers."""
        if hasattr(self, "_trackers"):
            for tracker in self._trackers:
                try:
                    tracker.close()
                except Exception as e:
                    logger.warning("Tracker close failed: %s", e)
            self._trackers.clear()
