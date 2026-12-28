# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

###############################################################################
FASTAPI_TITLE = "ADSMOD Backend"
FASTAPI_DESCRIPTION = "FastAPI backend"
FASTAPI_VERSION = "4.1.0"
MAX_UPLOAD_SIZE_BYTES = 25 * 1024 * 1024
TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


###############################################################################
COLUMN_ID = "id"
COLUMN_EXPERIMENT = "experiment"
COLUMN_EXPERIMENT_NAME = "experiment name"
COLUMN_DATASET_NAME = "dataset_name"
COLUMN_FILENAME = "filename"
COLUMN_ADSORBENT = "adsorbent"
COLUMN_ADSORBATE = "adsorbate"
COLUMN_TEMPERATURE_K = "temperature [K]"
COLUMN_PRESSURE_PA = "pressure [Pa]"
COLUMN_UPTAKE_MOL_G = "uptake [mol/g]"
COLUMN_MEASUREMENT_COUNT = "measurement_count"
COLUMN_MIN_PRESSURE = "min_pressure"
COLUMN_MAX_PRESSURE = "max_pressure"
COLUMN_MIN_UPTAKE = "min_uptake"
COLUMN_MAX_UPTAKE = "max_uptake"
COLUMN_OPTIMIZATION_METHOD = "optimization method"
COLUMN_SCORE = "score"
COLUMN_AIC = "AIC"
COLUMN_AICC = "AICc"
COLUMN_BEST_MODEL = "best model"
COLUMN_WORST_MODEL = "worst model"


###############################################################################
DEFAULT_DATASET_COLUMN_MAPPING = {
    "experiment": COLUMN_EXPERIMENT,
    "temperature": COLUMN_TEMPERATURE_K,
    "pressure": COLUMN_PRESSURE_PA,
    "uptake": COLUMN_UPTAKE_MOL_G,
}

DATASET_FALLBACK_DELIMITERS = (";", "\t", "|")
PAD_VALUE = 0.0
SCADS_SERIES_MODEL = "SCADS Series"
SCADS_ATOMIC_MODEL = "SCADS Atomic"

###############################################################################
DATASETS_ROUTER_PREFIX = "/datasets"
FITTING_ROUTER_PREFIX = "/fitting"
FITTING_MODELS_ENDPOINT = "/models"
FITTING_MODEL_ENDPOINT = "/models/{model_key}"
FITTING_MODEL_RESET_ENDPOINT = "/models/{model_key}/reset"
FITTING_SESSIONS_ENDPOINT = "/sessions"
FITTING_SESSION_ENDPOINT = "/sessions/{session_id}"
FITTING_SESSION_CURVES_ENDPOINT = "/sessions/{session_id}/curves"
FITTING_JOBS_ENDPOINT = "/jobs"
FITTING_JOB_STATUS_ENDPOINT = "/jobs/{job_id}"
BET_ROUTER_PREFIX = "/bet"
BET_ADSORBATES_ENDPOINT = "/adsorbates"
BET_EVALUATE_ENDPOINT = "/evaluate"
BET_ANALYSES_ENDPOINT = "/analyses"
BET_ANALYSIS_ENDPOINT = "/analyses/{analysis_id}"
BET_ANALYSIS_EXPORT_ENDPOINT = "/analyses/{analysis_id}/export"
ROOT_ENDPOINT = "/"
DOCS_ENDPOINT = "/docs"
