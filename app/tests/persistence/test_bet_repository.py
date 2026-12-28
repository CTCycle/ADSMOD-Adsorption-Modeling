# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from collections.abc import Iterator

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.exc import DetachedInstanceError

from server.configurations.settings import DatabaseConfig
from server.repositories.bet import BetAnalysisQuery, BetRepository
from server.repositories.database.manager import DatabaseManager
from server.repositories.datasets import DatasetRepository
from server.repositories.schemas import Base
from server.repositories.schemas.models import Adsorbent, Dataset, Isotherm


###############################################################################
@pytest.fixture
def database() -> Iterator[DatabaseManager]:
    manager = DatabaseManager(
        DatabaseConfig(
            embedded_database=True, connect_timeout=30, sqlite_path=":memory:"
        )
    )
    Base.metadata.create_all(manager.engine)
    with manager.transaction() as session:
        session.add(Dataset(id=1, name="Carbons", source="uploaded"))
        session.add(Adsorbent(id=1, key="carbon-black", name="Carbon black"))
        session.flush()
        session.add(
            Isotherm(
                id=1,
                dataset_id=1,
                external_key="a",
                name="A",
                adsorbent_id=1,
                temperature_original=77.35,
                temperature_original_unit="K",
                temperature_k=77.35,
                pressure_basis="relative",
            )
        )
    try:
        yield manager
    finally:
        manager.dispose()


def _create(repository: BetRepository, name: str, verdict: str, area: float | None):
    return repository.create(
        name=name,
        dataset_id=1,
        dataset_name="Carbons",
        isotherm_id=1,
        isotherm_name="A",
        adsorbent_name="Carbon black",
        input_sha256="0" * 64,
        method_version="1.0",
        configuration={"selection": "automatic"},
        verdict=verdict,
        surface_area_m2_g=area,
        result={"points": [{"relative_pressure": 0.1}]},
    )


###############################################################################
def test_analyses_are_filtered_sorted_and_paged(database) -> None:
    repository = BetRepository(database)
    _create(repository, "First", "valid", 120.0)
    _create(repository, "Second", "invalid", None)
    third = _create(repository, "Third", "caution", 900.0)

    items, total = repository.list_page(BetAnalysisQuery(page_size=2))
    assert ([item.name for item in items], total) == (["Third", "Second"], 3)
    with pytest.raises(DetachedInstanceError):
        _ = items[0].result  # the list never loads the stored points

    items, _ = repository.list_page(BetAnalysisQuery(sort="surface_area_m2_g"))
    assert [item.name for item in items] == ["Third", "First", "Second"]
    items, total = repository.list_page(BetAnalysisQuery(verdicts=("invalid",)))
    assert ([item.name for item in items], total) == (["Second"], 1)
    items, total = repository.list_page(BetAnalysisQuery(query="CARBON", dataset_id=1))
    assert total == 3

    assert repository.get(third).result["points"] == [{"relative_pressure": 0.1}]
    repository.delete(third)
    with pytest.raises(LookupError):
        repository.get(third)


###############################################################################
def test_an_invalid_analysis_cannot_store_a_surface_area(database) -> None:
    with pytest.raises(IntegrityError):
        _create(BetRepository(database), "Wrong", "invalid", 120.0)


###############################################################################
def test_analyses_outlive_their_experiment_but_not_their_dataset(database) -> None:
    repository = BetRepository(database)
    analysis = _create(repository, "First", "valid", 120.0)
    assert DatasetRepository(database).delete_impact(1)["bet_analysis_count"] == 1

    with database.transaction() as session:
        session.delete(session.get(Isotherm, 1))
    assert repository.get(analysis).isotherm_id is None

    with database.transaction() as session:
        session.delete(session.get(Dataset, 1))
    with pytest.raises(LookupError):
        repository.get(analysis)
