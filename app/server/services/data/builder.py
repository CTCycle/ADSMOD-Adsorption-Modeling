# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import pandas as pd

from server.common.utils.logger import logger
from server.domain.training import TrainingMetadata
from server.models.training.serialization.training import TrainingDataSerializer
from server.services.data.conversion import PQ_units_conversion
from server.services.data.sanitizer import (
    AdsorbentEncoder,
    AggregateDatasets,
    DataSanitizer,
    FeatureNormalizer,
    TrainValidationSplit,
)
from server.services.data.sequences import (
    PressureUptakeSeriesProcess,
    SMILETokenization,
)


# Why an experiment can be left out of a training dataset, phrased to follow
# any count ("1 with several species", "2 with several species").
EXCLUSION_REASONS = {
    "mixture": "with several species",
    "sampled_out": "left out by the sample size",
    "no_species_properties": "with an adsorbate without stored properties",
    "out_of_range": (
        "with too few points within the temperature, pressure and uptake limits"
    ),
    "no_smiles": "with an adsorbate without a usable SMILES",
    "single_pair": (
        "with an adsorbate-adsorbent pair found in no other experiment "
        "(the train/validation split needs at least two)"
    ),
}


###############################################################################
class ExclusionTally:
    """Count the experiments each build stage leaves out, by reason."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.counts: dict[str, int] = {}

    # -------------------------------------------------------------------------
    def note(self, reason: str, before: int, after: int) -> None:
        if before > after:
            self.counts[reason] = self.counts.get(reason, 0) + before - after

    # -------------------------------------------------------------------------
    def summary(self) -> str:
        """Describe the excluded experiments, or return an empty string."""
        count = sum(self.counts.values())
        if count == 0:
            return ""
        reasons = "; ".join(
            f"{number} {EXCLUSION_REASONS[reason]}"
            for reason, number in self.counts.items()
        )
        verb = "was" if count == 1 else "were"
        return f"{count} of {self.total} experiments {verb} excluded: {reasons}."

    # -------------------------------------------------------------------------
    def failed(self, error: dict[str, Any]) -> dict[str, Any]:
        """Append the exclusion summary to a build error."""
        summary = self.summary()
        if not summary:
            return error
        return {**error, "error": f"{error['error']}. {summary}"}


###############################################################################
class DatasetBuilderConfig:
    # -------------------------------------------------------------------------
    def __init__(
        self,
        sample_size: float = 1.0,
        validation_size: float = 0.2,
        min_measurements: int = 1,
        max_measurements: int = 30,
        smile_sequence_size: int = 20,
        max_pressure: float = 10000.0,
        max_uptake: float = 20.0,
        seed: int = 42,
        split_seed: int = 76,
    ) -> None:
        self.sample_size = sample_size
        self.validation_size = validation_size
        self.min_measurements = min_measurements
        self.max_measurements = max_measurements
        self.smile_sequence_size = smile_sequence_size
        self.max_pressure = max_pressure
        self.max_uptake = max_uptake
        self.seed = seed
        self.split_seed = split_seed

    # -------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_size": self.sample_size,
            "validation_size": self.validation_size,
            "min_measurements": self.min_measurements,
            "max_measurements": self.max_measurements,
            "smile_sequence_size": self.smile_sequence_size,
            "max_pressure": self.max_pressure,
            "max_uptake": self.max_uptake,
            "seed": self.seed,
            "split_seed": self.split_seed,
        }


###############################################################################
class DatasetBuilder:
    # -------------------------------------------------------------------------
    def __init__(
        self,
        config: DatasetBuilderConfig,
        *,
        serializer: TrainingDataSerializer,
        dataset_label: str,
    ) -> None:
        self.config = config
        self.configuration = config.to_dict()
        self.serializer = serializer
        self.dataset_label = dataset_label

    # -------------------------------------------------------------------------
    def build_training_dataset(
        self,
        adsorption_data: pd.DataFrame,
        guest_data: pd.DataFrame | None = None,
        host_data: pd.DataFrame | None = None,
        dataset_name: str = "default",
        reference_metadata: TrainingMetadata | None = None,
    ) -> dict[str, Any]:
        if adsorption_data.empty:
            logger.warning("No adsorption data provided for building dataset")
            return {"success": False, "error": "No adsorption data provided"}

        logger.debug("%s measurements in the dataset", len(adsorption_data))
        tally = ExclusionTally(int(adsorption_data["filename"].nunique()))
        processed_data = self._select_experiments(
            adsorption_data, guest_data, host_data, tally
        )

        error = self._validate_processed_data(processed_data, reference_metadata)
        if error:
            return tally.failed(error)

        before = len(processed_data)
        processed_data, smile_vocab, error = self._tokenize_smiles(
            processed_data, reference_metadata
        )
        if error:
            return tally.failed(error)
        tally.note("no_smiles", before, len(processed_data))

        logger.debug(
            "Generate train and validation datasets through stratified splitting"
        )
        splitter = TrainValidationSplit(self.configuration)
        before = len(processed_data)
        training_data = splitter.split_train_and_validation(processed_data)
        tally.note("single_pair", before, len(training_data))
        if training_data.empty:
            return tally.failed(
                {"success": False, "error": "No data remaining after filtering"}
            )
        train_samples = training_data[training_data["split"] == "train"]
        validation_samples = training_data[training_data["split"] == "validation"]

        reference_stats = None
        if reference_metadata is not None and reference_metadata.normalization_stats:
            reference_stats = reference_metadata.normalization_stats
        normalizer = FeatureNormalizer(
            self.configuration, train_samples, statistics=reference_stats
        )
        training_data = normalizer.normalize_molecular_features(training_data)
        training_data = normalizer.PQ_series_normalization(training_data)

        training_data = PressureUptakeSeriesProcess(
            self.configuration
        ).PQ_series_padding(training_data)

        training_data, adsorbent_vocab = self._encode_adsorbents(
            training_data, train_samples, reference_metadata
        )

        training_data["dataset_name"] = dataset_name
        training_data["dataset_label"] = self.dataset_label

        training_data = self._serialize_sequence_columns(training_data)

        metadata = self.build_training_metadata(
            train_samples=len(train_samples),
            validation_samples=len(validation_samples),
            smile_vocab=smile_vocab,
            adsorbent_vocab=adsorbent_vocab,
            statistics=normalizer.statistics,
        )
        self.save_training_dataset(training_data, metadata.dataset_hash or "")
        self.save_training_metadata(metadata)

        logger.info(
            "Saved training dataset: %s training and %s validation records",
            len(train_samples),
            len(validation_samples),
        )

        exclusions = tally.summary()
        if exclusions:
            logger.warning("Training dataset build: %s", exclusions)
        return {
            "success": True,
            "total_samples": len(training_data),
            "train_samples": len(train_samples),
            "validation_samples": len(validation_samples),
            "exclusions": exclusions,
        }

    # -------------------------------------------------------------------------
    def _select_experiments(
        self,
        adsorption_data: pd.DataFrame,
        guest_data: pd.DataFrame | None,
        host_data: pd.DataFrame | None,
        tally: ExclusionTally,
    ) -> pd.DataFrame:
        """Aggregate, convert and filter experiments, noting each one left out."""
        aggregator = AggregateDatasets(self.configuration)
        processed_data = aggregator.aggregate_adsorption_measurements(adsorption_data)
        tally.note("mixture", tally.total, len(processed_data))

        sample_size = self.config.sample_size
        if sample_size < 1.0:
            before = len(processed_data)
            processed_data = processed_data.sample(
                frac=sample_size, random_state=self.config.seed
            ).reset_index(drop=True)
            tally.note("sampled_out", before, len(processed_data))

        logger.debug("Aggregated dataset has %s experiments", len(processed_data))

        if guest_data is not None and host_data is not None:
            before = len(processed_data)
            processed_data = aggregator.join_materials_properties(
                processed_data, guest_data, host_data
            )
            tally.note("no_species_properties", before, len(processed_data))

        logger.debug("Converting pressure into Pascal and uptake into mmol/g")
        processed_data = PQ_units_conversion(processed_data)

        logger.debug("Filtering Out-of-Boundary values")
        before = len(processed_data)
        processed_data = DataSanitizer(self.configuration).exclude_OOB_values(
            processed_data
        )

        sequencer = PressureUptakeSeriesProcess(self.configuration)
        logger.debug("Performing sequence sanitization and filter by size")
        processed_data = sequencer.remove_leading_zeros(processed_data)
        processed_data = sequencer.filter_by_sequence_size(processed_data)
        tally.note("out_of_range", before, len(processed_data))
        return processed_data

    # -------------------------------------------------------------------------
    def _validate_processed_data(
        self,
        processed_data: pd.DataFrame,
        reference_metadata: TrainingMetadata | None,
    ) -> dict[str, Any] | None:
        if processed_data.empty:
            logger.warning("No data remaining after filtering")
            return {"success": False, "error": "No data remaining after filtering"}

        if "adsorbate_SMILE" not in processed_data.columns:
            logger.warning("Training data missing adsorbate_SMILE column")
            return {
                "success": False,
                "error": "Training data missing adsorbate_SMILE values.",
            }

        if reference_metadata is None:
            return None

        mismatches = []
        for field_name in [
            "sample_size",
            "validation_size",
            "min_measurements",
            "max_measurements",
            "smile_sequence_size",
            "max_pressure",
            "max_uptake",
        ]:
            current_value = getattr(self.config, field_name)
            reference_value = getattr(reference_metadata, field_name)
            if current_value != reference_value:
                mismatches.append(
                    f"{field_name}={current_value} (expected {reference_value})"
                )
        if mismatches:
            logger.warning(
                "Dataset build config does not match reference metadata: %s",
                ", ".join(mismatches),
            )
            return {
                "success": False,
                "error": "Dataset build config does not match reference metadata.",
            }
        return None

    # -------------------------------------------------------------------------
    def _tokenize_smiles(
        self,
        processed_data: pd.DataFrame,
        reference_metadata: TrainingMetadata | None,
    ) -> tuple[pd.DataFrame, dict, dict[str, Any] | None]:
        smile_vocab = {}
        reference_smile_vocab = None
        if reference_metadata is not None:
            reference_smile_vocab = reference_metadata.smile_vocabulary or {}

        tokenization = SMILETokenization(self.configuration)
        logger.debug("Tokenizing SMILE sequences for adsorbate species")
        processed_data, smile_vocab = tokenization.process_smile_sequences(
            processed_data, reference_vocabulary=reference_smile_vocab
        )
        if processed_data.empty:
            logger.warning("No data remaining after SMILE tokenization")
            return (
                processed_data,
                smile_vocab,
                {
                    "success": False,
                    "error": "No valid SMILE sequences found in the dataset.",
                },
            )
        if not smile_vocab:
            logger.warning("SMILE vocabulary is empty after tokenization")
            return (
                processed_data,
                smile_vocab,
                {
                    "success": False,
                    "error": "SMILE vocabulary is empty. Check adsorbate_SMILE values.",
                },
            )
        if reference_metadata is not None and reference_smile_vocab:
            smile_vocab = reference_smile_vocab
        return processed_data, smile_vocab, None

    # -------------------------------------------------------------------------
    def _encode_adsorbents(
        self,
        training_data: pd.DataFrame,
        train_samples: pd.DataFrame,
        reference_metadata: TrainingMetadata | None,
    ) -> tuple[pd.DataFrame, dict]:
        adsorbent_vocab: dict = {}
        if "adsorbent_name" not in training_data.columns:
            return training_data, adsorbent_vocab

        encoding = AdsorbentEncoder(self.configuration, train_samples)
        if reference_metadata is not None and reference_metadata.adsorbent_vocabulary:
            training_data, _ = encoding.encode_adsorbents_from_vocabulary(
                training_data, reference_metadata.adsorbent_vocabulary
            )
            adsorbent_vocab = reference_metadata.adsorbent_vocabulary
        else:
            training_data = encoding.encode_adsorbents_by_name(training_data)
            adsorbent_vocab = encoding.mapping
        return training_data, adsorbent_vocab

    # -------------------------------------------------------------------------
    @staticmethod
    def _serialize_sequence_columns(training_data: pd.DataFrame) -> pd.DataFrame:
        training_data["pressure"] = training_data["pressure"].apply(json.dumps)
        training_data["adsorbed_amount"] = training_data["adsorbed_amount"].apply(
            json.dumps
        )
        if "adsorbate_encoded_SMILE" in training_data.columns:
            training_data["adsorbate_encoded_SMILE"] = training_data[
                "adsorbate_encoded_SMILE"
            ].apply(json.dumps)
        return training_data

    # -------------------------------------------------------------------------
    def save_training_dataset(
        self, training_data: pd.DataFrame, dataset_hash: str
    ) -> None:
        columns_to_save = [
            "dataset_label",
            "dataset_name",
            "split",
            "temperature",
            "pressure",
            "adsorbed_amount",
        ]

        if "encoded_adsorbent" in training_data.columns:
            columns_to_save.append("encoded_adsorbent")
        if "adsorbate_molecular_weight" in training_data.columns:
            columns_to_save.append("adsorbate_molecular_weight")
        if "adsorbate_encoded_SMILE" in training_data.columns:
            columns_to_save.append("adsorbate_encoded_SMILE")

        available_columns = [c for c in columns_to_save if c in training_data.columns]
        data_to_save = training_data[available_columns].copy()

        self.serializer.save_training_dataset(
            data_to_save, self.dataset_label, dataset_hash
        )

    # -------------------------------------------------------------------------
    def build_training_metadata(
        self,
        train_samples: int,
        validation_samples: int,
        smile_vocab: dict,
        adsorbent_vocab: dict,
        statistics: dict | None,
    ) -> TrainingMetadata:
        metadata = TrainingMetadata(
            created_at=datetime.now().isoformat(),
            sample_size=self.config.sample_size,
            validation_size=self.config.validation_size,
            min_measurements=self.config.min_measurements,
            max_measurements=self.config.max_measurements,
            smile_sequence_size=self.config.smile_sequence_size,
            max_pressure=self.config.max_pressure,
            max_uptake=self.config.max_uptake,
            total_samples=train_samples + validation_samples,
            train_samples=train_samples,
            validation_samples=validation_samples,
            smile_vocabulary=smile_vocab,
            adsorbent_vocabulary=adsorbent_vocab,
            normalization_stats=statistics or {},
        )

        # Compute hash using the centralized logic in serializer
        dataset_hash = TrainingDataSerializer.compute_metadata_hash(metadata)
        metadata.dataset_hash = dataset_hash

        return metadata

    # -------------------------------------------------------------------------
    def save_training_metadata(self, metadata: TrainingMetadata) -> None:

        metadata_df = pd.DataFrame(
            [
                {
                    "dataset_label": self.dataset_label,
                    "created_at": metadata.created_at,
                    "dataset_hash": metadata.dataset_hash,
                    "sample_size": metadata.sample_size,
                    "validation_size": metadata.validation_size,
                    "min_measurements": metadata.min_measurements,
                    "max_measurements": metadata.max_measurements,
                    "smile_sequence_size": metadata.smile_sequence_size,
                    "max_pressure": metadata.max_pressure,
                    "max_uptake": metadata.max_uptake,
                    "total_samples": metadata.total_samples,
                    "train_samples": metadata.train_samples,
                    "validation_samples": metadata.validation_samples,
                    "smile_vocabulary": json.dumps(metadata.smile_vocabulary),
                    "adsorbent_vocabulary": json.dumps(metadata.adsorbent_vocabulary),
                    "normalization_stats": json.dumps(metadata.normalization_stats),
                }
            ]
        )

        self.serializer.save_training_metadata(metadata_df, self.dataset_label)
