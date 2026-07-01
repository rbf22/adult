"""Unit tests for the in-memory store."""

import pytest

from axiom import CampaignConfig, ParameterSpec, ParamKind, SearchSpaceConfig, ObjectiveConfig, NumericalTarget
from axiom.store import InMemoryStore


@pytest.mark.asyncio
async def test_create_and_get():
    store = InMemoryStore()
    config = CampaignConfig(
        name="test",
        search_space=SearchSpaceConfig(parameters=[
            ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
        ]),
        objective=ObjectiveConfig(
            kind="single",
            target=NumericalTarget(name="y", mode="max"),
        ),
    )
    cid = await store.create(config)
    state = await store.get(cid)
    assert state.config.name == "test"


@pytest.mark.asyncio
async def test_update():
    store = InMemoryStore()
    config = CampaignConfig(
        name="test",
        search_space=SearchSpaceConfig(parameters=[
            ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
        ]),
        objective=ObjectiveConfig(
            kind="single",
            target=NumericalTarget(name="y", mode="max"),
        ),
    )
    cid = await store.create(config)
    state = await store.get(cid)
    state.iteration = 5
    await store.update(cid, state)
    state2 = await store.get(cid)
    assert state2.iteration == 5


@pytest.mark.asyncio
async def test_delete():
    store = InMemoryStore()
    config = CampaignConfig(
        name="test",
        search_space=SearchSpaceConfig(parameters=[
            ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
        ]),
        objective=ObjectiveConfig(
            kind="single",
            target=NumericalTarget(name="y", mode="max"),
        ),
    )
    cid = await store.create(config)
    await store.delete(cid)
    with pytest.raises(KeyError):
        await store.get(cid)


@pytest.mark.asyncio
async def test_list():
    store = InMemoryStore()
    config = CampaignConfig(
        name="test",
        search_space=SearchSpaceConfig(parameters=[
            ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
        ]),
        objective=ObjectiveConfig(
            kind="single",
            target=NumericalTarget(name="y", mode="max"),
        ),
    )
    await store.create(config)
    await store.create(config)
    summaries = await store.list()
    assert len(summaries) == 2
