import json
import logging
import os
import shutil
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
MiB = 1024**2
GiB = 1024**3


def initialize():
    for path in (RAW, PROCESSED, ROOT / "data/samples", MODELS, LOGS, RESULTS):
        path.mkdir(parents=True, exist_ok=True)


def settings():
    path = ROOT / "config.yaml"
    return _settings(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _settings(path, modification_time):
    with path.open(encoding="utf-8-sig") as file:
        return yaml.safe_load(file)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        for attempt in range(8):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(.02 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def resources():
    memory = psutil.virtual_memory()
    return {
        "cpu_pct": psutil.cpu_percent(),
        "ram_pct": memory.percent,
        "available_mib": round(memory.available / MiB),
        "total_mib": round(memory.total / MiB),
        "process_mib": round(psutil.Process().memory_info().rss / MiB),
        "free_gib": round(shutil.disk_usage(ROOT).free / GiB, 2),
    }


def check_space(extra_bytes=0):
    if shutil.disk_usage(ROOT).free - extra_bytes < settings()["disk_reserve_gib"] * GiB:
        raise OSError("Storage reserve would be exceeded. Free workspace disk space or adjust config.yaml.")


class Stopped(RuntimeError):
    pass


def guard(cancel=None):
    if cancel is not None and cancel():
        raise Stopped("Training cancelled. Variational checkpoints can be resumed.")
    if psutil.virtual_memory().available < settings()["memory_stop_mib"] * MiB:
        raise Stopped("Available RAM is critically low. Free memory or retry with a smaller preset.")


@contextmanager
def exclusive(path):
    """An OS-held lock shared by CLI and dashboard, released even on process death."""
    with path.open("a+b") as handle:
        if path.stat().st_size == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("A local job is already running.") from error
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("A local job is already running.") from error
        yield


def logging_setup():
    initialize()
    logging.basicConfig(filename=LOGS / "qml-nids.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")

