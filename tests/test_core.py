import io

import numpy as np
import pandas as pd
import pennylane as qml
import pytest
import torch

from src import datasets, runtime, training
from src.dashboard_ops import batch_predict, replay_event
from src.preprocessing import feature_frame
from src.quantum import Variational, feature_map, fidelity, inspect_circuit, quantum_states


def test_environment_and_circuits(workspace):
    from src.cli import environment

    verification = environment()
    assert verification["bell_state"] == "verified"
    assert verification["resources"]["free_gib"] >= 0
    assert runtime.MODELS.is_dir()
    qubit = qml.device("default.qubit", wires=1)

    @qml.qnode(qubit)
    def angle(value):
        qml.RY(value, wires=0)
        return qml.expval(qml.Z(0))

    assert np.isclose(angle(np.pi), -1)
    features = np.random.default_rng(0).uniform(-np.pi, np.pi, (7, 4))
    encoded = quantum_states(feature_map(4), features, batch=3)
    matrix = fidelity(encoded, encoded)
    assert encoded.shape == (7, 16)
    assert np.allclose(matrix, matrix.T) and np.allclose(matrix.diagonal(), 1)
    assert np.allclose(matrix, np.abs(encoded @ encoded.conj().T) ** 2, atol=1e-6)
    assert matrix[0, 1] < .99
    assert inspect_circuit("VQC", 4, 1, .4)[1].num_gates > 4
    for hybrid in (False, True):
        model = Variational(4, 1, 3, hybrid=hybrid)
        outputs = model(torch.tensor(features, dtype=torch.float32))
        assert outputs.shape == (7, 3)
        outputs.sum().backward()
        assert torch.linalg.vector_norm(model.weights.grad) > 0
        if hybrid:
            assert torch.linalg.vector_norm(model.pre[0].weight.grad) > 0


def test_import_and_splits(dataset):
    assert dataset["classes"] == [0, 1, 7]
    assert dataset["excluded_labels"] == {"Unlisted attack": 38}
    assert dataset["invalid_numeric"][datasets.FEATURES[0]] >= 1
    assert dataset["dedup"]["duplicates_observed"] >= 4
    assert datasets.label_key(" WEB Attack – Brute Force ") in datasets.MAPPING
    assert datasets.label_key(" Web Attack â€“ Brute Force ") in datasets.MAPPING
    assert datasets.label_key("webattackSQLinjectionattempted") not in datasets.MAPPING
    _, frame = datasets.load_dataset(dataset["id"])
    assert frame["id"].is_unique
    assert "src ip" not in dataset["features"]
    assert set(frame["split"]) == {"train", "validation", "test"}
    with pytest.raises(ValueError, match="Missing required"):
        feature_frame(pd.DataFrame({"unrelated": [1]}), dataset["features"])


@pytest.mark.parametrize("algorithm,mode", [
    ("VQC", "multiclass"), ("QSVM", "binary"), ("QSVM", "multiclass"),
    ("Hybrid QNN", "binary"), ("Hybrid QNN", "multiclass"), ("Random Forest", "binary"),
])
def test_train_and_reload(dataset, algorithm, mode):
    cfg = training.preset("Quick Test", algorithm)
    cfg.update(mode=mode, epochs=1, train=30, validation=12, test=12,
               method="PCA" if algorithm == "Hybrid QNN" else "selection")
    model = training.train(dataset["id"], cfg)
    assert model["counts"] == {"train": 30, "validation": 12, "test": 12}
    if algorithm in training.NEURAL:
        assert model["quantum_weight_change"] > 0
    artifact = training.load_model(model["id"])
    held_out = training.heldout(model)
    transformed = artifact[1].transform(held_out[model["features"]])
    assert transformed.shape == (12, 4)
    assert np.max(np.abs(transformed)) <= np.pi + 1e-6
    predicted = training.predict(artifact, held_out)
    assert set(predicted["predicted"]) <= set(model["labels"])
    assert len(predicted) == 12
    assert model["metrics"]["accuracy"] == training.reevaluate(model["id"])["accuracy"]
    persisted = pd.read_csv(training.model_dir(model["id"]) / "predictions.csv")
    assert predicted["predicted"].tolist() == persisted["predicted"].tolist()
    assert np.array(model["metrics"]["confusion"]).sum() == 12


def test_batch_and_replay(quick_vqc):
    artifact = training.load_model(quick_vqc["id"])
    frame = training.heldout(quick_vqc)
    csv = frame.to_csv(index=False).encode()
    outputs = batch_predict(artifact, io.BytesIO(csv), len(csv))
    assert outputs["row"].tolist() == list(range(1, len(frame) + 1))
    event = replay_event(artifact, frame.iloc[0], 1)
    assert outputs["predicted"].iloc[0] == event["predicted"]
    assert event["record"] == frame["id"].iloc[0]
    with pytest.raises(ValueError, match="Incompatible"):
        batch_predict(artifact, io.BytesIO(b"bad\n1\n"), 6)


def test_training_lock(workspace):
    with runtime.exclusive(training.LOCK):
        with pytest.raises(RuntimeError, match="already running"):
            training.train("dummy", training.preset("Quick Test", "VQC"))


def test_resume_variational_checkpoint(dataset, monkeypatch):
    identifier = "a" * 32
    cfg = training.preset("Quick Test", "VQC")
    cfg.update(epochs=2, train=24, validation=9, test=12)

    def stop_after_one_epoch(cancel=None):
        if training.STATUS.is_file() and runtime.read_json(training.STATUS).get("epoch") == 1:
            raise runtime.Stopped("Simulated cancellation.")

    with monkeypatch.context() as temporary:
        temporary.setattr(training, "guard", stop_after_one_epoch)
        with pytest.raises(runtime.Stopped):
            training.train(dataset["id"], cfg, identifier=identifier)
    assert identifier in training.checkpoint_index()
    model = training.train(None, None, identifier=identifier, resume=True)
    assert [row["epoch"] for row in model["history"]] == [1, 2]
    assert identifier not in training.checkpoint_index()

