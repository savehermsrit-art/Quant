import os
import subprocess
import sys
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd
import psutil

from src.runtime import LOGS, MODELS, PROCESSED, RESULTS, ROOT, exclusive, read_json, settings, write_json
from src.training import LOCK, model_dir, predict

RUNNER = LOGS / "dashboard-worker.json"
LAUNCH_LOCK = LOGS / "dashboard.launch.lock"


def job_running():
    if RUNNER.is_file():
        info = read_json(RUNNER)
        try:
            process = psutil.Process(info["pid"])
            if process.is_running() and process.create_time() == info["started"]:
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        with exclusive(LOCK):
            return False
    except RuntimeError:
        return True


def launch(dataset_id, config, resume=None):
    with exclusive(LAUNCH_LOCK):
        if job_running():
            raise RuntimeError("A local training job is already running.")
        request_id = uuid4().hex
        request = LOGS / f"request-{request_id}.json"
        write_json(request, dict(dataset_id=dataset_id, config=config,
                                 identifier=resume or uuid4().hex, resume=bool(resume)))
        with (LOGS / "worker.log").open("ab") as log:
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            child = subprocess.Popen([sys.executable, "-m", "src.cli", "worker", request_id],
                                     cwd=ROOT, stdout=log, stderr=log, creationflags=flags)
        try:
            started = psutil.Process(child.pid).create_time()
            write_json(RUNNER, {"pid": child.pid, "started": started})
        except psutil.NoSuchProcess:
            child.wait()
            raise RuntimeError("Training worker exited during startup. See logs/worker.log.") from None
        return child


def cleanup_model(identifier):
    directory = model_dir(identifier)
    # Remove only app-owned, documented artifact names within this one model.
    allowed = {"request.json", "metadata.json", "preprocessing.joblib", "checkpoint.pt", "weights.pt",
               "classifier.joblib", "predictions.csv", "train_ids.csv", "validation_ids.csv", "test_ids.csv"}
    with exclusive(LAUNCH_LOCK), exclusive(LOCK):
        if any(path.name not in allowed or not path.is_file() for path in directory.iterdir()):
            raise ValueError("Unexpected model directory contents. Review them before removing the artifact.")
        for path in directory.iterdir():
            path.unlink()
        directory.rmdir()


def cleanup_processed(identifier):
    import re

    if not re.fullmatch(r"[a-z0-9-]+", identifier):
        raise ValueError("Invalid dataset identifier.")
    from src.training import model_index

    with exclusive(LAUNCH_LOCK), exclusive(LOCK), exclusive(LOGS / "prepare.lock"):
        if any(model["dataset"] == identifier for model in model_index()):
            raise ValueError("Remove models that reference this processed dataset before clearing its cache.")
        if any(read_json(path).get("dataset") == identifier
               for path in MODELS.glob("*/request.json") if not path.with_name("metadata.json").exists()):
            raise ValueError("Remove incomplete training artifacts that reference this processed dataset first.")
        (PROCESSED / f"{identifier}.json").unlink()
        (PROCESSED / f"{identifier}.parquet").unlink(missing_ok=True)


def batch_predict(artifact, file, size):
    cfg = settings()
    meta = artifact[0]
    if size > cfg["batch_csv_mb"] * 1024**2:
        raise ValueError(f"CSV exceeds the {cfg['batch_csv_mb']} MiB limit.")
    if size <= 0:
        raise ValueError("The CSV is empty.")
    file.seek(0)
    count, pieces = 0, []
    use = set(meta["features"])
    from src.datasets import column_name

    header = pd.read_csv(file, nrows=0, encoding="utf-8-sig")
    names = [column_name(name) for name in header.columns]
    missing = use - set(names)
    if missing:
        raise ValueError(f"Incompatible CSV. Missing feature columns: {', '.join(sorted(missing))}.")
    file.seek(0)
    chunk_rows = max(1, min(1024, cfg["prediction_chunk_rows"]))
    for frame in pd.read_csv(file, chunksize=chunk_rows, encoding="utf-8-sig", usecols=lambda name: column_name(name) in use):
        if frame.empty:
            continue
        count += len(frame)
        if count > cfg["batch_csv_rows"]:
            raise ValueError(f"CSV exceeds the {cfg['batch_csv_rows']:,} row limit.")
        result = predict(artifact, frame)
        result.insert(0, "row", range(count - len(result) + 1, count + 1))
        pieces.append(result)
    if not pieces:
        raise ValueError("The CSV has no records with compatible feature columns.")
    return pd.concat(pieces, ignore_index=True)


def replay_event(artifact, row, sequence):
    output = predict(artifact, row.to_frame().T).iloc[0].to_dict()
    return dict(sequence=sequence, timestamp=datetime.now(timezone.utc).isoformat(),
                record=row["id"], actual=row["original_label"], **output)


def record_events(events, session_id, model, mode):
    from src.runtime import check_space

    check_space()
    path = RESULTS / f"events-{session_id}.csv"
    frame = pd.DataFrame(events).assign(model=model, mode=mode)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)

