# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Stdlib-only helpers for the optional deep learning dependencies.

The module is free of ``server`` imports because the verification probe runs
it as a script with the virtual-environment interpreter in isolated mode
(``python -I deep_learning_runner.py probe [--cuda]``), where the application
package is not importable. The backend also imports the lock-file, state-file
and uv-output helpers from here.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import tomllib
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROBE_MARKER = "ADSMOD_DL_PROBE:"
OPTIONAL_PACKAGES = ("torch", "keras", "scikit-learn")
PROFILE_BASE = "Base"
PROFILE_ML = "ML"
ROOT_PACKAGE = "adsmod-backend-workspace"
EXTRA_NAME = "ml"
FILE_RETRIES = 6
HINTS = {
    "network": "Check the internet connection (and any proxy settings) and retry.",
    "disk_full": "Free disk space on the drive that holds ADSMOD (about 8 GB) and retry.",
    "resolution": "The locked dependency set could not be resolved. Run 'Install/Update dependencies' from the launcher menu.",
    "file_locked": "Close every other program using the ADSMOD environment (terminals, editors, another ADSMOD) and retry.",
    "core_drift": "The core packages differ from uv.lock. Run 'Install/Update dependencies' from the launcher menu, then retry.",
    "validation": "The installed packages failed verification. Use Repair; if it persists, review the operation log and the NVIDIA driver.",
    "timeout": "The step took too long and was stopped. Check the connection and retry.",
    "uv_failed": "Review the operation log for the uv error output, then retry or use Repair.",
    "interrupted": "ADSMOD stopped before the operation finished. Start it again from Settings > Deep Learning (Install, or Repair when the packages are present).",
    "cancelled": "The operation was cancelled and the previous environment was restored.",
    "rollback_failed": "The previous environment could not be restored automatically. Use Repair, or run 'Install/Update dependencies' from the launcher menu.",
}
ERROR_PATTERNS = (
    ("disk_full", re.compile(r"os error 112|no space left|not enough space", re.I)),
    (
        "file_locked",
        re.compile(
            r"os error 32|os error 5\b|being used by another process|access is denied",
            re.I,
        ),
    ),
    (
        "network",
        re.compile(
            r"error sending request|dns error|connection (?:reset|refused|closed)|timed out|failed to download|failed to fetch|tcp connect|proxy|network|offline",
            re.I,
        ),
    ),
    (
        "resolution",
        re.compile(
            r"no solution found|failed to resolve|resolution failed|lockfile .* needs to be updated",
            re.I,
        ),
    ),
)
UV_PLAN_LINE = re.compile(r"^\s*([+-])\s+([A-Za-z0-9_.\-]+)==(\S+)", re.M)
UV_SIZE = re.compile(r"\((\d+(?:\.\d+)?)([KMG]?)i?B\)")
UV_DOWNLOAD_COUNT = re.compile(r"Would download (\d+) package")


###############################################################################
def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


# -----------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# -----------------------------------------------------------------------------
def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        for attempt in range(FILE_RETRIES):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                # Windows refuses to replace a file a reader currently has open.
                if attempt == FILE_RETRIES - 1:
                    raise
                time.sleep(0.05)
    finally:
        temporary.unlink(missing_ok=True)


# -----------------------------------------------------------------------------
def read_json(path: Path) -> dict[str, Any] | None:
    for _ in range(FILE_RETRIES):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            # A concurrent atomic replace briefly locks the file on Windows.
            time.sleep(0.05)
            continue
        except OSError, ValueError:
            return None
        return payload if isinstance(payload, dict) else None
    return None


###############################################################################
# Installed files
###############################################################################
def read_record(directory: Path) -> list[tuple[str, int | None]] | None:
    """Files and sizes a distribution lists; ``None`` without a usable RECORD.

    uv writes and deletes packages file by file, so one that was stopped midway
    can leave a ``*.dist-info`` directory that has no RECORD.
    """
    try:
        text = (directory / "RECORD").read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    rows = [row for row in csv.reader(text.splitlines()) if row]
    return [
        (row[0], int(row[2]) if len(row) > 2 and row[2].isdigit() else None)
        for row in rows
    ] or None


# -----------------------------------------------------------------------------
def is_damaged(directory: Path) -> bool:
    """Whether a distribution lost its RECORD or any file listed in it."""
    record = read_record(directory)
    if record is None:
        return True
    for name, size in record:
        if name.endswith(".pyc"):
            continue
        try:
            actual = os.stat(directory.parent / name).st_size
        except FileNotFoundError:
            return True
        if size is not None and size != actual:
            return True
    return False


# -----------------------------------------------------------------------------
def unowned_entries(site_packages: Path) -> set[str]:
    """Top-level names that no installed distribution lists as its own."""
    names = set(os.listdir(site_packages)) - {"__pycache__"}
    owned: set[str] = set()
    for name in names:
        if name.endswith(".dist-info"):
            record = read_record(site_packages / name)
            if record is not None:
                owned.add(os.path.normcase(name))
                owned.update(
                    os.path.normcase(re.split(r"[\\/]", file, maxsplit=1)[0])
                    for file, _ in record
                )
    return {name for name in names if os.path.normcase(name) not in owned}


###############################################################################
# uv output
###############################################################################
def classify(output: str) -> str:
    for code, pattern in ERROR_PATTERNS:
        if pattern.search(output):
            return code
    return "uv_failed"


# -----------------------------------------------------------------------------
def summarize(lines: list[str], exit_code: int | None) -> str:
    meaningful = [line.strip() for line in lines if line.strip()]
    # uv opens a failure with a "× ..." or "error: ..." headline; the lines
    # below it are wrapped, often localized, causes.
    headlines = [
        line.removeprefix("×").strip()
        for line in meaningful
        if line.startswith(("×", "error:"))
    ]
    errors = [line for line in meaningful if "error" in line.lower()]
    detail = (headlines or errors or meaningful or [""])[0 if headlines else -1]
    prefix = f"uv exited with code {exit_code}"
    return f"{prefix}: {detail}" if detail else prefix


# -----------------------------------------------------------------------------
def parse_dry_run(output: str) -> tuple[set[str], set[str], int]:
    """Names uv would install and remove, and the number of downloads."""
    added: set[str] = set()
    removed: set[str] = set()
    for match in UV_PLAN_LINE.finditer(output.replace("\r", "")):
        (added if match.group(1) == "+" else removed).add(normalize(match.group(2)))
    downloads = UV_DOWNLOAD_COUNT.search(output)
    return added, removed, int(downloads.group(1)) if downloads else 0


# -----------------------------------------------------------------------------
def announced_size(text: str) -> float:
    """Bytes in a uv download line such as ``torch (1.7GiB)``."""
    match = UV_SIZE.search(text)
    if match is None:
        return 0.0
    return float(match.group(1)) * 1024 ** " KMG".index(match.group(2) or " ")


###############################################################################
# Lock-file analysis
###############################################################################
def load_lock_packages(lock_path: Path) -> dict[str, dict[str, Any]]:
    document = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    return {
        normalize(package["name"]): package for package in document.get("package", [])
    }


# -----------------------------------------------------------------------------
def _closure(
    packages: dict[str, dict[str, Any]], seeds: list[dict[str, Any]]
) -> set[str]:
    """Name-level dependency closure; markers are ignored on purpose.

    Ignoring markers can only over-approximate a closure, so the core closure
    can only grow and an optional package is never mistaken for a core one.
    """
    seen: set[str] = set()
    queue: deque[dict[str, Any]] = deque(seeds)
    while queue:
        entry = queue.popleft()
        name = normalize(entry["name"])
        package = packages.get(name)
        if package is None or name in seen:
            continue
        seen.add(name)
        queue.extend(package.get("dependencies", []))
        optional = package.get("optional-dependencies", {})
        for extra in entry.get("extra", []):
            queue.extend(optional.get(extra, []))
    return seen


# -----------------------------------------------------------------------------
def core_packages(
    packages: dict[str, dict[str, Any]], *, development: bool
) -> set[str]:
    """Packages an installation has without the ``ml`` extra."""
    root = packages[ROOT_PACKAGE]
    seeds = list(root.get("dependencies", []))
    if development:
        seeds += root.get("dev-dependencies", {}).get("dev", [])
    return _closure(packages, seeds) | {ROOT_PACKAGE}


# -----------------------------------------------------------------------------
def optional_packages(packages: dict[str, dict[str, Any]]) -> set[str]:
    """Everything the ``ml`` extra of the project needs."""
    extras = packages[ROOT_PACKAGE].get("optional-dependencies", {})
    return _closure(packages, list(extras.get(EXTRA_NAME, [])))


# -----------------------------------------------------------------------------
def exclusive_packages(packages: dict[str, dict[str, Any]]) -> set[str]:
    """Packages reachable only through the ``ml`` extra of the project.

    The dev group counts as core here, so these packages can be removed
    whatever the installation type.
    """
    return optional_packages(packages) - core_packages(packages, development=True)


# -----------------------------------------------------------------------------
def wheel_for_windows(package: dict[str, Any]) -> dict[str, Any] | None:
    wheels = package.get("wheels", [])
    for marker in ("cp314-cp314-win_amd64", "win_amd64", "none-any"):
        for wheel in wheels:
            if marker in str(wheel.get("url", "")):
                return wheel
    return None


###############################################################################
# Verification probe (runs in a child process)
###############################################################################
def probe_cpu() -> dict[str, Any]:
    """Real CPU work with every package; the parent hides all GPUs."""
    result: dict[str, Any] = {
        "ok": False,
        "versions": {},
        "torch_cuda": None,
        "error": None,
    }
    try:
        os.environ.setdefault("KERAS_BACKEND", "torch")
        os.environ.setdefault("MPLBACKEND", "Agg")
        import keras  # noqa: PLC0415
        import sklearn  # noqa: PLC0415
        import torch  # noqa: PLC0415
        from sklearn.preprocessing import LabelEncoder  # noqa: PLC0415

        result["versions"] = {
            "torch": str(torch.__version__),
            "keras": str(keras.__version__),
            "scikit-learn": str(sklearn.__version__),
        }
        result["torch_cuda"] = torch.version.cuda
        matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        total = (matrix @ matrix).sum()
        total.backward()
        if float(total.item()) != 54.0 or not bool(torch.isfinite(matrix.grad).all()):
            raise RuntimeError("torch CPU matrix product or gradient is wrong")
        output = keras.layers.Dense(3)(keras.ops.ones((2, 4)))
        if tuple(output.shape) != (2, 3):
            raise RuntimeError("Keras dense layer returned a wrong shape")
        if LabelEncoder().fit_transform(["a", "b", "a"]).tolist() != [0, 1, 0]:
            raise RuntimeError("scikit-learn label encoding is wrong")
        result["ok"] = True
    except BaseException as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


# -----------------------------------------------------------------------------
def probe_cuda() -> dict[str, Any]:
    """CUDA on its own, so a GPU fault can never hide a working CPU stack."""
    result: dict[str, Any] = {"cuda_available": False, "devices": [], "error": None}
    try:
        import torch  # noqa: PLC0415

        if torch.version.cuda is None:
            raise RuntimeError("this PyTorch build has no CUDA support")
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"PyTorch (CUDA {torch.version.cuda}) cannot use a GPU; "
                "the NVIDIA driver may be missing or too old"
            )
        ones = torch.ones((64, 64), device="cuda")
        value = float((ones @ ones).sum().item())
        torch.cuda.synchronize()
        if value != 64.0**3:
            raise RuntimeError("CUDA matrix product returned a wrong result")
        result["devices"] = [
            str(torch.cuda.get_device_name(index))
            for index in range(torch.cuda.device_count())
        ]
        result["cuda_available"] = True
    except BaseException as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


# -----------------------------------------------------------------------------
def parse_probe_output(lines: list[str]) -> dict[str, Any] | None:
    for line in reversed(lines):
        if line.startswith(PROBE_MARKER):
            try:
                payload = json.loads(line[len(PROBE_MARKER) :])
            except ValueError:
                return None
            return payload if isinstance(payload, dict) else None
    return None


###############################################################################
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("probe")
    probe.add_argument("--cuda", action="store_true")
    arguments = parser.parse_args(argv)
    result = probe_cuda() if arguments.cuda else probe_cpu()
    print(PROBE_MARKER + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
