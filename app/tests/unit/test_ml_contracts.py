# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations
import inspect
import pytest
import numpy as np
from torch.utils.data import DataLoader

from server.domain.training import TrainingMetadata
from server.models.callbacks import WorkerInterrupted
from server.models.training.fitting import ModelTraining
from server.models.training.loader import TorchDictDataset
from server.models.training.qmodel import SCADSAtomicModel
from server.models.training.serialization.model import ModelSerializer
from server.services.ml_container import MlServiceContainer
from types import SimpleNamespace
from server.domain.training import TrainingStatusResponse
from server.models.training.manager import TrainingManager
from server.models.training.state import TrainingState
from server.models.training.process import TrainingProcessRunner
from server.services.data.sequences import PressureUptakeSeriesProcess
import pandas as pd


# Ml boundary


###############################################################################
def test_ml_container_consumes_in_process_snapshot_access() -> None:
    parameters = inspect.signature(MlServiceContainer).parameters
    assert "snapshot_access" in parameters
    assert "internal_token" not in parameters


# Interrupted training


###############################################################################
def test_interrupted_run_resumes_from_its_last_saved_epoch(tmp_path) -> None:
    configuration = {
        "epochs": 10,
        "save_checkpoints": True,
        "checkpoints_frequency": 2,
        "molecular_embedding_size": 64,
        "use_device_GPU": False,
    }
    metadata = TrainingMetadata(smile_vocabulary={"C": 1}, smile_sequence_size=4)
    rng = np.random.default_rng(0)
    features = rng.uniform(0.1, 1.0, size=(8, 4)).astype("float32")
    features[:, 2] = 0
    data = DataLoader(
        TorchDictDataset(
            {
                "adsorbate_input": np.ones((8, 4), dtype="int32"),
                "features_input": features,
            },
            features[:, 3:],
        ),
        batch_size=4,
    )
    serializer = ModelSerializer(tmp_path, model_name="run")
    folder = serializer.create_checkpoint_folder()
    runner = SimpleNamespace(model_serializer=serializer)

    def save(model, history) -> None:
        TrainingProcessRunner.save_checkpoint(
            runner, folder, configuration, metadata, model, history
        )

    def interrupt_after_fifth(epoch: int, _total: int, _logs: dict) -> None:
        if epoch == 5:
            raise WorkerInterrupted

    trainer = ModelTraining(configuration)
    model = SCADSAtomicModel(
        configuration,
        {**metadata.model_dump(), "adsorbent_vocabulary_size": 1},
    ).get_model(model_summary=False)
    with pytest.raises(WorkerInterrupted):
        trainer.train_model(model, data, data, save, on_epoch_end=interrupt_after_fifth)

    name = serializer.scan_checkpoints_folder()[0]
    restored, _, _, session, _ = serializer.load_checkpoint(name)
    assert session["epochs"] == 4
    assert len(session["history"]["val_loss"]) == 4

    _, history = trainer.resume_training(
        restored, data, data, save, session, additional_epochs=2
    )
    assert history["epochs"] == 6
    assert len(history["history"]["val_loss"]) == 6


# Resume validation


###############################################################################
def test_resume_validation_accepts_keras3_public_loss_state() -> None:
    optimizer = SimpleNamespace(variables=[object()])
    model = SimpleNamespace(optimizer=optimizer, loss=object())
    TrainingProcessRunner.validate_resume_model(object(), model)


###############################################################################
def test_resume_validation_rejects_missing_loss() -> None:
    optimizer = SimpleNamespace(variables=[object()])
    model = SimpleNamespace(optimizer=optimizer, loss=None)
    with pytest.raises(ValueError, match="not compiled"):
        TrainingProcessRunner.validate_resume_model(object(), model)


###############################################################################
def test_reconstructed_history_uses_one_based_epochs() -> None:
    manager = object.__new__(TrainingManager)

    history = manager.build_history_entries(
        {
            "history": {
                "loss": [0.5],
                "val_loss": [0.6],
                "MaskedR2": [0.25],
                "val_MaskedR2": [0.3],
            }
        }
    )

    assert history == [
        {
            "epoch": 1,
            "loss": 0.5,
            "val_loss": 0.6,
            "masked_r2": 0.25,
            "val_masked_r2": 0.3,
        }
    ]


###############################################################################
def test_diverged_epoch_metrics_keep_training_status_serializable() -> None:
    manager = object.__new__(TrainingManager)
    manager.state = TrainingState()
    nan = float("nan")

    manager._on_epoch_end(1, 2, {"loss": nan, "val_loss": 0.4, "MaskedR2": nan})
    state = manager.state.snapshot()
    status = TrainingStatusResponse(
        is_training=False,
        current_epoch=state["current_epoch"],
        total_epochs=state["total_epochs"],
        progress=state["progress"],
        metrics=state["metrics"],
        history=state["history"],
        log=state["log"],
    )

    assert state["metrics"] == {"val_loss": 0.4}
    assert "loss: nan" in state["log"][-1]
    status.model_dump_json()


###############################################################################
def test_training_snapshot_screening_excludes_multi_species_and_non_pascal_pressure() -> (
    None
):
    from server.services.training_data import TrainingDataService

    def row(isotherm_id: int, adsorbate_id: int, unit: str) -> dict:
        return {
            "isotherm_id": isotherm_id,
            "adsorbate_id": adsorbate_id,
            "pressure_canonical_unit": unit,
        }

    rows = [
        row(1, 10, "Pa"),
        row(1, 10, "Pa"),
        row(2, 20, "Pa"),
        row(2, 21, "Pa"),
        row(3, 30, "1"),
    ]

    kept, dropped = TrainingDataService._screen_training_rows(rows)

    assert [item["isotherm_id"] for item in kept] == [1, 1]
    assert dropped == {"multi_species_isotherms": 1, "non_pascal_pressure_isotherms": 1}
    assert all("adsorbate_id" not in item for item in kept)


###############################################################################
def test_leading_zero_trim_keeps_pressure_uptake_pairs_aligned() -> None:
    frame = pd.DataFrame(
        {"pressure": [[0.0, 0.0, 1.0, 2.0]], "adsorbed_amount": [[0.0, 1.0, 2.0, 3.0]]}
    )

    trimmed = PressureUptakeSeriesProcess({}).remove_leading_zeros(frame)

    assert trimmed.loc[0, "pressure"] == [0.0, 0.0, 1.0, 2.0]
    assert trimmed.loc[0, "adsorbed_amount"] == [0.0, 1.0, 2.0, 3.0]


###############################################################################
def test_long_series_are_subsampled_over_full_range_in_lockstep() -> None:
    processor = PressureUptakeSeriesProcess({"max_measurements": 5})
    pressure = [float(i) for i in range(20)]
    frame = pd.DataFrame({"pressure": [pressure], "adsorbed_amount": [pressure[::-1]]})

    filtered = processor.filter_by_sequence_size(frame)

    kept_pressure = filtered.loc[0, "pressure"]
    kept_uptake = filtered.loc[0, "adsorbed_amount"]
    assert len(kept_pressure) == len(kept_uptake) == 5
    assert kept_pressure[0] == 0.0 and kept_pressure[-1] == 19.0
    assert [p + q for p, q in zip(kept_pressure, kept_uptake)] == [19.0] * 5


###############################################################################
def test_cpu_fallback_keeps_the_requested_device_for_later_resumes() -> None:
    runner = TrainingProcessRunner.__new__(TrainingProcessRunner)
    runner.device = "cpu"
    runner.log = lambda message: None
    configuration = {"use_device_GPU": True, "device_ID": 0}
    runner.activate_device(configuration)
    assert configuration == {"use_device_GPU": True, "device_ID": 0}
