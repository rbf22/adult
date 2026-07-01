"""Tests for TaskParameter in search space, domain encoders, and disk persistence."""

import pytest
import numpy as np
import tempfile
import os

from axiom.engine.campaign import Campaign
from axiom.models.parameters import ParameterSpec, ParamKind
from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.targets import NumericalTarget, TargetMode
from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
from axiom.models.recommenders import RecommenderConfig, RecommenderKind
from axiom.models.campaign import CampaignConfig
from axiom.encoders import EncoderRegistry
from axiom.encoders.builtin import (
    ProteinKMerEncoder,
    SmilesMordredEncoder,
    ProteinESMEncoder,
)


class TestTaskParameterInSearchSpace:
    def test_task_param_enumerated(self):
        """Task parameters should be enumerated in the search space."""
        ss = SearchSpaceConfig(parameters=[
            ParameterSpec(name="task", kind=ParamKind.TASK, values=["A", "B"]),
            ParameterSpec(name="x", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2]),
        ])
        # Should have 4 candidates (2 tasks * 2 x values)
        assert ss.n_discrete_candidates == 4

    def test_task_param_active_values(self):
        """Task parameter with active_values should still enumerate all."""
        p = ParameterSpec(
            name="task", kind=ParamKind.TASK,
            values=["A", "B", "C"], active_values=["A", "B"],
        )
        assert p.active_task_values == ["A", "B"]
        assert p.n_categories == 3  # all values still count

    def test_task_param_in_campaign(self):
        """Campaign with task parameter should work."""
        config = CampaignConfig(
            name="task_campaign",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="task", kind=ParamKind.TASK, values=["A", "B"]),
                ParameterSpec(name="x", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="yield", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )
        campaign = Campaign(config)
        recs = campaign.recommend(batch_size=2)
        assert len(recs) == 2
        assert all("task" in r for r in recs)

    def test_task_param_validation(self):
        """Task parameter without values should raise."""
        with pytest.raises(ValueError, match="requires 'values'"):
            ParameterSpec(name="task", kind=ParamKind.TASK)


class TestProteinKMerEncoder:
    def test_basic(self):
        enc = ProteinKMerEncoder(k=2)
        result = enc.encode(["ACDE", "FGHI"])
        assert result.shape[0] == 2
        # 20 amino acids ^ 2 = 400
        assert result.shape[1] == 400

    def test_frequency(self):
        enc = ProteinKMerEncoder(k=1, alphabet="AC")
        result = enc.encode(["AACC"])
        assert np.isclose(result[0, 0], 0.5)  # A freq
        assert np.isclose(result[0, 1], 0.5)  # C freq

    def test_registered(self):
        names = EncoderRegistry.available()
        assert "protein_kmer" in names


class TestSmilesMordredEncoder:
    def test_fallback_mode(self):
        """Should work even without rdkit/mordred installed."""
        enc = SmilesMordredEncoder()
        result = enc.encode(["CCO", "c1ccccc1"])
        assert result.shape[0] == 2
        assert result.shape[1] > 0

    def test_fallback_normalized(self):
        enc = SmilesMordredEncoder()
        result = enc.encode(["CCO"])
        # Character frequency should sum to ~1
        assert np.isclose(result[0].sum(), 1.0)

    def test_invalid_smiles(self):
        enc = SmilesMordredEncoder()
        result = enc.encode(["not_a_smiles"])
        assert result.shape[0] == 1

    def test_registered(self):
        names = EncoderRegistry.available()
        assert "smiles_mordred" in names


class TestProteinESMEncoder:
    def test_fallback_mode(self):
        """Should work even without torch/esm installed."""
        enc = ProteinESMEncoder()
        result = enc.encode(["ACDEFGHIKLMNPQRSTVWY"])
        assert result.shape[0] == 1
        assert result.shape[1] > 0

    def test_fallback_uses_kmer(self):
        enc = ProteinESMEncoder()
        # Should fall back to protein k-mer encoding
        assert enc._available is False
        result = enc.encode(["ACDE"])
        assert result.shape[0] == 1

    def test_registered(self):
        names = EncoderRegistry.available()
        assert "protein_esm" in names


class TestDiskPersistence:
    def test_save_load_json(self, tmp_path):
        config = CampaignConfig(
            name="persist_test",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
                ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="yield", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )
        campaign = Campaign(config)
        campaign.add_measurements([
            {"a": "x", "b": 1, "yield": 5.0},
            {"a": "y", "b": 2, "yield": 8.0},
        ])

        path = str(tmp_path / "campaign.json")
        campaign.save(path)

        loaded = Campaign.load(path)
        assert loaded.config.name == "persist_test"
        assert loaded.n_measurements == 2
        assert loaded.best_value == 8.0
        assert loaded.state.iteration == campaign.state.iteration

    def test_save_load_empty_campaign(self, tmp_path):
        config = CampaignConfig(
            name="empty_persist",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y"]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="y", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )
        campaign = Campaign(config)
        path = str(tmp_path / "empty.json")
        campaign.save(path)
        loaded = Campaign.load(path)
        assert loaded.n_measurements == 0
        assert loaded.best_value is None

    def test_save_load_preserves_metadata(self, tmp_path):
        config = CampaignConfig(
            name="meta_persist",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y"]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="y", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
            metadata={"project": "test_project", "user": "alice"},
        )
        campaign = Campaign(config)
        path = str(tmp_path / "meta.json")
        campaign.save(path)
        loaded = Campaign.load(path)
        assert loaded.config.metadata["project"] == "test_project"
        assert loaded.config.metadata["user"] == "alice"

    def test_save_load_with_pending(self, tmp_path):
        config = CampaignConfig(
            name="pending_persist",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="y", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )
        campaign = Campaign(config)
        campaign.recommend(batch_size=2)  # auto-marks pending
        assert len(campaign.state.pending) == 2

        path = str(tmp_path / "pending.json")
        campaign.save(path)
        loaded = Campaign.load(path)
        assert len(loaded.state.pending) == 2

    def test_loaded_campaign_can_recommend(self, tmp_path):
        config = CampaignConfig(
            name="rec_after_load",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="y", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )
        campaign = Campaign(config)
        campaign.add_measurements([
            {"a": "x", "y": 5.0},
            {"a": "y", "y": 8.0},
        ])

        path = str(tmp_path / "rec.json")
        campaign.save(path)
        loaded = Campaign.load(path)
        recs = loaded.recommend(batch_size=1)
        assert len(recs) == 1
