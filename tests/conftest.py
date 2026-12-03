import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    from src import coverage, dashboard_ops, datasets, runtime, training

    raw = tmp_path / "data/raw"
    processed = tmp_path / "data/processed"
    models = tmp_path / "models"
    results = tmp_path / "results"
    logs = tmp_path / "logs"
    for name, path in (("ROOT", tmp_path), ("RAW", raw), ("PROCESSED", processed),
                       ("MODELS", models), ("RESULTS", results), ("LOGS", logs)):
        monkeypatch.setattr(runtime, name, path)
    for module, changes in (
        (datasets, {"LOGS": logs, "PROCESSED": processed}),
        (coverage, {"MODELS": models}),
        (training, {"LOGS": logs, "MODELS": models, "STATUS": logs / "training.json",
                    "CANCEL": logs / "cancel-request", "LOCK": logs / "training.lock"}),
        (dashboard_ops, {"LOGS": logs, "MODELS": models, "PROCESSED": processed, "RESULTS": results,
                         "LOCK": logs / "training.lock", "LAUNCH_LOCK": logs / "launch.lock",
                         "RUNNER": logs / "dashboard-worker.json"}),
    ):
        for key, value in changes.items():
            monkeypatch.setattr(module, key, value)
    project_config = Path(__file__).resolve().parents[1] / "config.yaml"
    import yaml

    with project_config.open(encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)
    config.update(disk_reserve_gib=0, memory_stop_mib=0, csv_chunk_rows=17)
    for module in (runtime, datasets, training, dashboard_ops):
        monkeypatch.setattr(module, "settings", lambda: config)
    runtime.initialize()
    return runtime


@pytest.fixture
def sample_csv(workspace):
    from src.datasets import FEATURES

    rng = np.random.default_rng(18)
    frames = []
    for i, label in enumerate((" BENIGN ", "DoS Hulk", " Web Attack \x96 Brute Force ", "Unlisted attack")):
        data = pd.DataFrame(rng.normal(i, 1, (38, 10)), columns=FEATURES[:10])
        data[" Label "] = label
        frames.append(data)
    rows = pd.concat([*frames, frames[0].head(5)], ignore_index=True)
    rows.iloc[0, 0] = np.inf
    rows.iloc[0, 1] = np.nan
    rows["Src IP"] = "192.0.2.1"
    path = workspace.RAW / "test.csv"
    rows.to_csv(path, index=False, encoding="latin-1")
    return path


@pytest.fixture
def dataset(sample_csv):
    from src.datasets import prepare

    return prepare(sample_csv, per_class=38)


@pytest.fixture
def quick_vqc(dataset):
    from src.training import preset, train

    cfg = preset("Quick Test", "VQC")
    cfg.update(epochs=2, train=36, validation=12, test=12)
    return train(dataset["id"], cfg)

