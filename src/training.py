import logging
import re
import time
from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from torch import nn

from src.datasets import NAMES, load_dataset
from src.preprocessing import feature_frame, fit_pipeline
from src.quantum import Variational, feature_map, fidelity, quantum_states
from src.runtime import (LOGS, MODELS, check_space, exclusive, guard, initialize, read_json,
                         resources, settings, write_json)

ALGORITHMS = ("VQC", "QSVM", "Hybrid QNN", "Random Forest")
NEURAL = ("VQC", "Hybrid QNN")
VERSION = 1
STATUS = LOGS / "training.json"
CANCEL = LOGS / "cancel-request"
LOCK = LOGS / "training.lock"


def preset(name, algorithm):
    defaults = dict(settings()["presets"][name])
    kernel_train = defaults.pop("kernel_train")
    if algorithm == "QSVM":
        defaults["train"] = kernel_train
    return dict(defaults, algorithm=algorithm, mode="binary", method="selection",
                seed=settings()["seed"], lr=.025, patience=5, balanced=True, categories=None)


def validate(config):
    if config["algorithm"] not in ALGORITHMS or config["mode"] not in ("binary", "multiclass"):
        raise ValueError("Invalid algorithm or classification mode.")
    if config["method"] not in ("PCA", "selection"):
        raise ValueError("Choose feature selection or PCA.")
    if config["qubits"] not in (4, 6, 8):
        raise ValueError("The feature dimension must be 4, 6 or 8.")
    limit = 1000 if config["algorithm"] == "QSVM" else 5000
    bounds = {"layers": (1, 3), "epochs": (1, 80), "batch": (1, 32), "workers": (1, 8),
              "train": (2, limit), "validation": (2, 1000), "test": (2, 1000),
              "seed": (0, 2**32 - 1), "lr": (.0001, .3), "patience": (1, 20)}
    for key, (low, high) in bounds.items():
        if not low <= config[key] <= high:
            raise ValueError(f"{key} must be between {low} and {high}.")


def sample(frame, size, seed, balanced=False, binary=False):
    """Sample without replacement, ensuring every represented source category is retained."""
    groups = {int(code): part.sample(frac=1, random_state=seed)
              for code, part in frame.groupby("category", sort=True)}
    if not groups or size < len(groups):
        raise ValueError("Increase the sample limit so every enabled category can be represented.")
    if len(frame) <= size:
        return frame.sort_values("id").reset_index(drop=True)
    target = {code: 1 for code in groups}
    weights = {code: (len(groups) - 1 if binary and code == 0 else 1)
               if balanced else len(group) for code, group in groups.items()}
    for _ in range(size - len(groups)):
        available = [code for code, group in groups.items() if target[code] < len(group)]
        code = min(available, key=lambda c: target[c] / weights[c])
        target[code] += 1
    return pd.concat([groups[code].head(target[code]) for code in groups]).sort_values("id").reset_index(drop=True)


def select_partitions(dataset_id, config):
    dataset, all_rows = load_dataset(dataset_id)
    # Secondary labels require explicit selection when training on the primary dataset.
    classes = config.get("categories")
    if classes is None:
        classes = [c for c in dataset["classes"] if c < 8 or dataset["dataset"] == "CICIoT2023"]
    classes = sorted(set(classes))
    if 0 not in classes or len(classes) < 2 or not set(classes) <= set(dataset["classes"]):
        raise ValueError("Select Benign and at least one eligible attack category.")
    if config["mode"] == "binary":
        label_ids = [0, 1]
        labels = ["Benign", "Malicious"]
    else:
        label_ids = classes
        labels = [NAMES[code] for code in classes]
    frames = {}
    for name, limit in (("train", "train"), ("validation", "validation"), ("test", "test")):
        frame = all_rows.loc[(all_rows["split"] == name) & all_rows["category"].isin(classes)]
        frames[name] = sample(frame, config[limit], config["seed"], name == "train" and config["balanced"],
                              config["mode"] == "binary")
        codes = frames[name]["category"]
        frames[name]["target"] = (codes.ne(0).astype(int) if config["mode"] == "binary"
                                  else codes.map({code: i for i, code in enumerate(label_ids)}))
    return dataset, classes, labels, frames


def model_dir(identifier):
    if not re.fullmatch(r"[a-f0-9]{32}", identifier):
        raise ValueError("Invalid model identifier.")
    directory = MODELS / identifier
    if directory.resolve().parent != MODELS.resolve():
        raise ValueError("Model directory must remain inside the local artifact store.")
    return directory


def model_index():
    return sorted((read_json(path) for path in MODELS.glob("*/metadata.json")),
                  key=lambda result: result["created"], reverse=True)


def checkpoint_index():
    return [path.parent.name for path in MODELS.glob("*/checkpoint.pt")
            if not path.with_name("metadata.json").exists()]


def save_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def as_tensor(array):
    return torch.as_tensor(np.asarray(array), dtype=torch.float32)


def train_neural(config, labels, arrays, targets, directory, recover, progress):
    torch.set_num_threads(config["workers"])
    torch.manual_seed(config["seed"])
    rng = torch.Generator().manual_seed(config["seed"])
    model = Variational(config["qubits"], config["layers"], len(labels), config["algorithm"] == "Hybrid QNN")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_function = nn.CrossEntropyLoss()
    train_x = as_tensor(arrays["train"])
    train_y = torch.as_tensor(targets["train"], dtype=torch.long)
    val_x = as_tensor(arrays["validation"])
    val_y = torch.as_tensor(targets["validation"], dtype=torch.long)
    checkpoint = directory / "checkpoint.pt"
    history, best, best_loss, stale = [], None, float("inf"), 0
    initial = model.weights.detach().clone()
    if recover:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        history, best, best_loss, stale = (state[key] for key in ("history", "best", "best_loss", "stale"))
        initial = state["initial"]
    for epoch in range(len(history), config["epochs"]):
        if stale >= config["patience"]:
            break
        perm = torch.randperm(len(train_x), generator=rng)
        correct, total_loss = 0, 0.
        model.train()
        for indices in perm.split(config["batch"]):
            guard(CANCEL.exists)
            optimizer.zero_grad()
            logits = model(train_x[indices])
            loss = loss_function(logits, train_y[indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
            correct += int((logits.argmax(dim=1) == train_y[indices]).sum())
        model.eval()
        with torch.no_grad():
            predictions = []
            for block in val_x.split(config["batch"]):
                guard(CANCEL.exists)
                predictions.append(model(block))
            val_logits = torch.cat(predictions)
            val_loss = loss_function(val_logits, val_y).item()
        history.append({"epoch": epoch + 1, "train_loss": total_loss / len(train_x),
                        "train_accuracy": correct / len(train_x), "validation_loss": val_loss,
                        "validation_accuracy": float((val_logits.argmax(dim=1) == val_y).float().mean())})
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        save_checkpoint(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                        rng=rng.get_state(), history=history, best=best, best_loss=best_loss,
                                        stale=stale, initial=initial))
        progress("Variational training", (epoch + 1) / config["epochs"] * .8, **history[-1])
    if best is None:
        raise ValueError("No finite validation checkpoint was produced.")
    model.load_state_dict(best)
    change = float(torch.linalg.vector_norm(model.weights.detach() - initial))
    save_checkpoint(directory / "weights.pt", best)
    return model, history, change


def classify(model, config, angles, advance=lambda *_: None):
    algorithm = config["algorithm"]
    if algorithm == "QSVM":
        classifier, reference = model
        states = quantum_states(feature_map(config["qubits"]), angles, config["batch"], advance)
        kernel = fidelity(states, reference, advance)
        return classifier.predict(kernel), classifier.predict_proba(kernel)
    if algorithm == "Random Forest":
        return model.predict(angles), model.predict_proba(angles)
    model.eval()
    logits = []
    with torch.no_grad():
        for start, block in enumerate(as_tensor(angles).split(config["batch"])):
            advance(start * config["batch"], len(angles))
            logits.append(model(block))
        probs = torch.cat(logits).softmax(dim=1).numpy()
    return probs.argmax(axis=1), probs


def evaluate(model, config, labels, frame, angles, advance=lambda *_: None):
    start = time.perf_counter()
    predicted, scores = classify(model, config, angles, advance)
    seconds = time.perf_counter() - start
    expected = frame["target"].to_numpy()
    cm = confusion_matrix(expected, predicted, labels=np.arange(len(labels)))
    report = classification_report(expected, predicted, labels=np.arange(len(labels)),
                                   target_names=labels, output_dict=True, zero_division=0)
    correct = int((expected == predicted).sum())
    metrics = dict(accuracy=accuracy_score(expected, predicted), report=report, confusion=cm.tolist(),
                   evaluated=len(expected), correct=correct, incorrect=len(expected) - correct,
                   inference_seconds=seconds, latency_ms=seconds * 1000 / len(expected),
                   false_positive_rate=float(cm[0, 1:].sum() / cm[0].sum()),
                   false_negative_rate=float(cm[1:, 0].sum() / cm[1:, :].sum()))
    metrics["per_class_rates"] = {}
    for i, label in enumerate(labels):
        positives = int(cm[i, :].sum())
        negatives = len(expected) - positives
        metrics["per_class_rates"][label] = {
            "false_positive_rate": float((cm[:, i].sum() - cm[i, i]) / negatives),
            "false_negative_rate": float((positives - cm[i, i]) / positives),
        }
    try:
        metrics["roc_auc"] = (roc_auc_score(expected, scores[:, 1]) if len(labels) == 2
                              else roc_auc_score(expected, scores, multi_class="ovr", average="macro"))
    except ValueError:
        metrics["roc_auc"] = None
    events = frame[["id", "category", "original_label"]].copy()
    events["actual"] = np.asarray(labels)[expected]
    events["predicted"] = np.asarray(labels)[predicted]
    events["score"] = scores[np.arange(len(predicted)), predicted]
    events["correct"] = expected == predicted
    return metrics, events


def train(dataset_id, config, identifier=None, resume=False):
    initialize()
    with exclusive(LOCK):
        CANCEL.unlink(missing_ok=True)
        check_space(128 * 1024**2)
        run_id = identifier or uuid4().hex
        directory = model_dir(run_id)
        start = time.perf_counter()
        peak = {"process_mib": 0, "min_available_mib": float("inf")}

        def progress(stage, fraction, **details):
            snapshot = resources()
            peak["process_mib"] = max(peak["process_mib"], snapshot["process_mib"])
            peak["min_available_mib"] = min(peak["min_available_mib"], snapshot["available_mib"])
            write_json(STATUS, dict(id=run_id, state=stage, progress=fraction,
                                    elapsed=time.perf_counter() - start, resources=snapshot, **details))

        try:
            progress("Preparing training", 0)
            if resume:
                request = read_json(directory / "request.json")
                dataset_id, config = request["dataset"], request["config"]
                if not (directory / "checkpoint.pt").is_file() or (directory / "metadata.json").exists():
                    raise ValueError("Choose an interrupted variational checkpoint.")
            else:
                validate(config)
                directory.mkdir()
                write_json(directory / "request.json", {"dataset": dataset_id, "config": config})
            validate(config)
            guard(CANCEL.exists)
            dataset, classes, labels, frames = select_partitions(dataset_id, config)
            targets = {split: frame["target"].to_numpy() for split, frame in frames.items()}
            pipeline, features, components = fit_pipeline(frames["train"], dataset["features"], targets["train"],
                                                          config["qubits"], config["method"], config["seed"])
            joblib.dump(pipeline, directory / "preprocessing.joblib")
            arrays = {split: pipeline.transform(frame[features]).astype("float32") for split, frame in frames.items()}
            model, history, change = None, [], None
            algorithm = config["algorithm"]
            training_clock = time.perf_counter()
            with threadpool_limits(limits=config["workers"]):
                if algorithm in NEURAL:
                    model, history, change = train_neural(config, labels, arrays, targets, directory, resume, progress)
                elif algorithm == "QSVM":
                    def report_kernel(stage, start_fraction, length):
                        def update(count, total):
                            guard(CANCEL.exists)
                            progress(stage, start_fraction + length * count / total, completed=count, total=total)
                        return update
                    reference = quantum_states(feature_map(config["qubits"]), arrays["train"], config["batch"],
                                               report_kernel("Quantum feature states", .05, .40))
                    kernel = fidelity(reference, reference, report_kernel("Training fidelity kernel", .45, .2))
                    if not (np.allclose(kernel, kernel.T, atol=1e-5) and np.allclose(kernel.diagonal(), 1, atol=1e-5)):
                        raise ValueError("Quantum kernel failed symmetry or unit-diagonal validation.")
                    progress("Fitting support vector classifier", .7)
                    classifier = SVC(kernel="precomputed", probability=True, random_state=config["seed"])
                    classifier.fit(kernel, targets["train"])
                    model = classifier, reference
                    joblib.dump(model, directory / "classifier.joblib")
                else:
                    progress("Fitting random forest", .35)
                    model = RandomForestClassifier(n_estimators=120, random_state=config["seed"], n_jobs=config["workers"])
                    model.fit(arrays["train"], targets["train"])
                    joblib.dump(model, directory / "classifier.joblib")
                training_seconds = time.perf_counter() - training_clock
                guard(CANCEL.exists)
                progress("Evaluating fixed held-out records", .85)

                def evaluation_progress(count, total):
                    guard(CANCEL.exists)
                    if count == 0 or count % 64 == 0:
                        progress("Evaluating fixed held-out records", .85 + .13 * count / total)

                metrics, events = evaluate(model, config, labels, frames["test"], arrays["test"], evaluation_progress)
            events.to_csv(directory / "predictions.csv", index=False)
            for split, frame in frames.items():
                frame[["id", "category"]].to_csv(directory / f"{split}_ids.csv", index=False)
            test_ids = frames["test"]["id"].tolist()
            for code, rows in events.groupby("category"):
                metrics.setdefault("category_breakdown", {})[str(code)] = {
                    "count": len(rows), "correct": int(rows["correct"].sum()),
                    "recall": float(rows["correct"].mean()),
                }
            meta = dict(version=VERSION, id=run_id, created=datetime.now(timezone.utc).isoformat(),
                        config=config, dataset=dataset_id, dataset_name=dataset["dataset"], classes=classes, labels=labels,
                        features=features, components=components, training_seconds=training_seconds,
                        quantum_weight_change=change, history=history, metrics=metrics, resources=peak,
                        split_counts={split: {str(code): int(count) for code, count in frame["category"].value_counts().items()}
                                      for split, frame in frames.items()},
                        counts={split: len(frame) for split, frame in frames.items()},
                        test_identity=sha256("".join(test_ids).encode()).hexdigest())
            write_json(directory / "metadata.json", meta)
            (directory / "checkpoint.pt").unlink(missing_ok=True)
            progress("Saved and evaluated", 1, accuracy=metrics["accuracy"], test=len(test_ids))
            return meta
        except Exception as error:
            logging.exception("Training error for %s", run_id)
            progress("Stopped" if type(error).__name__ == "Stopped" else "Failed", 0, error=str(error))
            raise


def load_model(identifier):
    directory = model_dir(identifier)
    meta = read_json(directory / "metadata.json")
    if meta["version"] != VERSION or meta["id"] != identifier:
        raise ValueError("Model format is incompatible. Retrain with the current application.")
    config = meta["config"]
    validate(config)
    pipeline = joblib.load(directory / "preprocessing.joblib")
    if list(pipeline.feature_names_in_) != meta["features"]:
        raise ValueError("Saved preprocessing and feature schema differ. Restore or retrain the model.")
    if config["algorithm"] in NEURAL:
        model = Variational(config["qubits"], config["layers"], len(meta["labels"]), config["algorithm"] == "Hybrid QNN")
        model.load_state_dict(torch.load(directory / "weights.pt", map_location="cpu", weights_only=True))
    else:
        model = joblib.load(directory / "classifier.joblib")
    return meta, pipeline, model


def predict(artifact, frame):
    meta, pipeline, model = artifact
    features = feature_frame(frame, meta["features"])
    angles = pipeline.transform(features).astype("float32")
    start = time.perf_counter()
    with threadpool_limits(limits=meta["config"]["workers"]):
        classes, scores = classify(model, meta["config"], angles, lambda *_: guard())
    seconds = time.perf_counter() - start
    labels = np.asarray(meta["labels"])[classes]
    return pd.DataFrame({"predicted": labels, "verdict": np.where(classes == 0, "Benign", "Malicious"),
                         "model_score": scores[np.arange(len(classes)), classes],
                         "mean_batch_latency_ms": seconds * 1000 / len(classes)})


def heldout(meta):
    _, test = load_dataset(meta["dataset"], "test")
    ids = pd.read_csv(model_dir(meta["id"]) / "test_ids.csv", dtype={"id": str})["id"]
    result = test.set_index("id").reindex(ids)
    if result["category"].isna().any():
        raise ValueError("The model's held-out records are missing. Restore the matching processed dataset.")
    return result.reset_index()


def reevaluate(identifier):
    artifact = load_model(identifier)
    meta, pipeline, model = artifact
    frame = heldout(meta)
    if meta["config"]["mode"] == "binary":
        frame["target"] = frame["category"].ne(0).astype(int)
    else:
        frame["target"] = frame["category"].map({code: i for i, code in enumerate(meta["classes"])})
    metrics, _ = evaluate(model, meta["config"], meta["labels"], frame,
                          pipeline.transform(frame[meta["features"]]).astype("float32"))
    return metrics

