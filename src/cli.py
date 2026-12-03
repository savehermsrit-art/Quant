import argparse
import importlib.metadata
import json
import os
import platform
import sys
from uuid import uuid4

# Cap implicit pools before importing numeric packages. Training applies its chosen limit.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")


def environment():
    import numpy as np
    import pennylane as qml
    import torch

    from src.runtime import initialize, resources

    initialize()
    device = qml.device("default.qubit", wires=2)

    @qml.qnode(device)
    def bell():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        return qml.probs(wires=[0, 1])

    np.testing.assert_allclose(bell(), [.5, 0, 0, .5], atol=1e-8)
    if torch.version.cuda:
        raise RuntimeError("Expected a CPU-only PyTorch wheel. Run setup.bat to install the pinned CPU build.")
    packages = ("torch", "pennylane", "numpy", "pandas", "scikit-learn", "streamlit",
                "plotly", "pyarrow", "matplotlib", "joblib", "psutil", "pytest", "pyyaml")
    return dict(python=sys.version.split()[0], system=platform.platform(), logical_processors=os.cpu_count(),
                simulator="default.qubit (CPU)", bell_state="verified", resources=resources(),
                dependencies={package: importlib.metadata.version(package) for package in packages})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local quantum network intrusion detection")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Verify runtime, dependencies and Bell-state simulation")
    commands.add_parser("list", help="List processed datasets and saved models")
    commands.add_parser("coverage", help="Save the local attack registry in results/coverage.json")
    prep = commands.add_parser("prepare", help="Prepare labelled CSV paths or archive")
    prep.add_argument("source")
    prep.add_argument("--dataset", default="CICIDS2017")
    prep.add_argument("--seed", type=int)
    prep.add_argument("--per-class", type=int)
    run = commands.add_parser("train", help="Train and evaluate one quantum or baseline model")
    run.add_argument("dataset")
    run.add_argument("--algorithm", default="VQC")
    run.add_argument("--preset", default="Standard Training")
    run.add_argument("--mode", choices=("binary", "multiclass"), default="binary")
    run.add_argument("--method", choices=("selection", "PCA"), default="selection")
    run.add_argument("--categories", type=int, nargs="+")
    run.add_argument("--unbalanced", action="store_true")
    for option in ("qubits", "layers", "epochs", "batch", "workers", "train", "validation", "test", "seed", "patience"):
        run.add_argument(f"--{option}", type=int)
    run.add_argument("--lr", type=float)
    for command in ("evaluate", "resume"):
        sub = commands.add_parser(command)
        sub.add_argument("model")
    worker = commands.add_parser("worker")
    worker.add_argument("request")
    args = parser.parse_args(argv)

    from src.runtime import LOGS, logging_setup, read_json

    logging_setup()
    if args.command == "verify":
        return environment()
    if args.command == "prepare":
        from src.datasets import prepare

        return prepare(args.source, args.dataset, args.seed, args.per_class,
                       notify=lambda message: print(message, flush=True, file=sys.stderr))
    if args.command == "coverage":
        from src.coverage import coverage_registry
        from src.runtime import RESULTS, write_json

        records = coverage_registry()
        write_json(RESULTS / "coverage.json", records)
        return records
    if args.command == "list":
        from src.datasets import available
        from src.training import model_index

        return {"datasets": available(), "models": model_index()}
    from src.training import preset, reevaluate, train

    if args.command == "evaluate":
        return reevaluate(args.model)
    if args.command == "resume":
        return train(None, None, identifier=args.model, resume=True)
    if args.command == "worker":
        if not args.request.isalnum():
            raise ValueError("Invalid training request.")
        path = LOGS / f"request-{args.request}.json"
        request = read_json(path)
        try:
            return train(**request)
        finally:
            path.unlink(missing_ok=True)
    config = preset(args.preset, args.algorithm)
    config.update({key: value for key, value in vars(args).items() if key in config and value is not None})
    config["balanced"] = not args.unbalanced
    return train(args.dataset, config, identifier=uuid4().hex)


if __name__ == "__main__":
    try:
        result = main()
        print(json.dumps(result, ensure_ascii=True, indent=2))
    except Exception as error:
        import logging

        logging.exception("Command failed")
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)

