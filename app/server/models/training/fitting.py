# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from typing import Any

from keras import Model
from keras.utils import set_random_seed

from server.models.callbacks import SaveProgress, build_training_callbacks
from server.models.device import DeviceConfig, DeviceDataLoader


# [TOOLS FOR TRAINING MACHINE LEARNING MODELS]


###############################################################################
class ModelTraining:
    # -------------------------------------------------------------------------
    def __init__(
        self, configuration: dict[str, Any], metadata: dict[str, Any] | None = None
    ) -> None:
        set_random_seed(configuration.get("training_seed", 42))
        self.configuration = configuration
        self.metadata = metadata

    # -------------------------------------------------------------------------
    @staticmethod
    def _to_generator(loader: Any) -> Any:
        while True:
            for batch in loader:
                yield batch

    # -------------------------------------------------------------------------
    def train_model(
        self,
        model: Model,
        train_data: Any,
        validation_data: Any,
        save_progress: SaveProgress,
        **kwargs,
    ) -> tuple[Model, dict[str, Any]]:
        total_epochs = int(self.configuration.get("epochs", 10))
        callbacks_list = build_training_callbacks(
            self.configuration,
            save_progress,
            total_epochs=total_epochs,
            start_epoch=0,
            should_stop=kwargs.get("should_stop"),
            on_epoch_end=kwargs.get("on_epoch_end"),
            worker=kwargs.get("worker"),
        )

        device = DeviceConfig(self.configuration).set_device()
        train_data = DeviceDataLoader(train_data, device)
        validation_data = DeviceDataLoader(validation_data, device)

        session = model.fit(
            self._to_generator(train_data),
            steps_per_epoch=len(train_data),
            validation_data=self._to_generator(validation_data),
            validation_steps=len(validation_data),
            epochs=total_epochs,
            callbacks=callbacks_list,
        )

        history = {"history": session.history, "epochs": session.epoch[-1] + 1}

        return model, history

    # -------------------------------------------------------------------------
    def resume_training(
        self,
        model: Model,
        train_data: Any,
        validation_data: Any,
        save_progress: SaveProgress,
        session: dict | None = None,
        additional_epochs: int = 10,
        **kwargs,
    ) -> tuple[Model, dict[str, Any]]:
        session = session or {}
        from_epoch = session.get("epochs", 0)
        total_epochs = from_epoch + additional_epochs

        def save_resumed(model: Model, history: dict[str, Any]) -> None:
            save_progress(model, self._with_previous_epochs(session, history))

        callbacks_list = build_training_callbacks(
            self.configuration,
            save_resumed,
            total_epochs=total_epochs,
            start_epoch=from_epoch,
            should_stop=kwargs.get("should_stop"),
            on_epoch_end=kwargs.get("on_epoch_end"),
            worker=kwargs.get("worker"),
        )

        device = DeviceConfig(self.configuration).set_device()
        train_data = DeviceDataLoader(train_data, device)
        validation_data = DeviceDataLoader(validation_data, device)

        new_session = model.fit(
            self._to_generator(train_data),
            steps_per_epoch=len(train_data),
            validation_data=self._to_generator(validation_data),
            validation_steps=len(validation_data),
            epochs=total_epochs,
            callbacks=callbacks_list,
            initial_epoch=from_epoch,
        )

        history = {"history": new_session.history, "epochs": new_session.epoch[-1] + 1}
        return model, self._with_previous_epochs(session, history)

    # -------------------------------------------------------------------------
    @staticmethod
    def _with_previous_epochs(
        session: dict[str, Any], history: dict[str, Any]
    ) -> dict[str, Any]:
        previous = session.get("history")
        if not isinstance(previous, dict):
            return history
        current = history["history"]
        merged = {
            key: [*previous.get(key, []), *current.get(key, [])]
            for key in {*previous, *current}
        }
        return {**history, "history": merged}
