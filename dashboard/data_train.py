from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.common import circuit_details
from src.dashboard_ops import cleanup_model, cleanup_processed, job_running, launch
from src.datasets import CORRECTED, DATASET_LINKS, NAMES, PRIMARY, SCHEMAS, available, load_dataset, prepare
from src.runtime import RAW, read_json, settings
from src.training import ALGORITHMS, CANCEL, NEURAL, STATUS, checkpoint_index, preset


def pick_dataset(datasets):
    return st.selectbox("Prepared dataset", datasets,
                        format_func=lambda key: f"{datasets[key]['dataset']} · {key[-8:]}")


def datasets_view():
    st.header("Dataset Management")
    with st.expander("Import labelled data", expanded=not bool(available())):
        choices = sorted(path for path in RAW.iterdir() if not path.name.startswith(".")
                         and (path.is_dir() or path.suffix.lower() in {".csv", ".zip"}))
        source = st.selectbox("Source in data/raw", ["Custom local path", *choices],
                              index=1 if choices else 0, format_func=lambda p: p.name if isinstance(p, Path) else p)
        if isinstance(source, str):
            source = st.text_input("Local CSV, ZIP or directory", placeholder=str(RAW / "MachineLearningCSV.zip"))
        adapters = list(SCHEMAS)
        default = CORRECTED if "improved" in str(source).lower() else PRIMARY
        adapter = st.selectbox("Dataset format", adapters, index=adapters.index(default), key=f"adapter-{default}")
        cap = st.number_input("Retained flow cap per category", 20, 20000, settings()["per_class_rows"], step=100)
        st.link_button("Dataset source", DATASET_LINKS[adapter])
        if st.button("Prepare dataset", type="primary", disabled=not bool(source) or job_running()):
            with st.status("Preparing local CSV records…", expanded=True) as status:
                meta = prepare(source, adapter, per_class=int(cap), notify=st.write)
                status.update(label=f"Prepared {meta['raw_rows']:,} source rows", state="complete")
    datasets = {entry["id"]: entry for entry in available()}
    if not datasets:
        st.info("Place MachineLearningCSV.zip or a corrected release in data/raw, or enter its local path.")
        return
    identifier = pick_dataset(datasets)
    meta, frame = load_dataset(identifier)
    cols = st.columns(3)
    cols[0].metric("Source rows", f"{meta['raw_rows']:,}")
    cols[1].metric("Retained unique flows", f"{len(frame):,}")
    cols[2].metric("Candidate features", len(meta["features"]))
    st.caption(meta["split_method"])
    split_counts = pd.DataFrame(meta["split_counts"]).T.fillna(0).astype(int)
    split_counts.index = [NAMES[int(code)] for code in split_counts.index]
    st.bar_chart(split_counts)
    st.dataframe(split_counts, width="stretch")
    with st.expander("Columns, missing values and preprocessing"):
        st.write(meta["features"])
        st.dataframe(pd.Series(meta["invalid_numeric"], name="Invalid or missing cells"))
        st.json({"sampling_cap_per_category": meta["cap"], "seed": meta["seed"], "deduplication": meta["dedup"]})
        st.caption("Training-only median imputation, feature selection or PCA, then angle scaling.")
    with st.expander("Original and excluded labels"):
        labels = pd.Series(meta["original_labels"], name="Source rows").rename_axis("Original label").reset_index()
        labels["Excluded"] = labels["Original label"].isin(meta["excluded_labels"])
        st.dataframe(labels, hide_index=True)
    with st.expander("Preview retained flows"):
        st.dataframe(frame.head(30), hide_index=True, width="stretch")
    with st.expander("Processed cache maintenance"):
        confirm = st.checkbox("Remove the generated Parquet cache and its metadata")
        if st.button("Delete processed cache", disabled=not confirm):
            cleanup_processed(identifier)
            st.rerun()


@st.fragment(run_every=2)
def worker_status():
    running = job_running()
    status = read_json(STATUS) if STATUS.is_file() else {}
    if status:
        st.progress(float(status["progress"]), text=status["state"])
        st.caption(f"Elapsed {status['elapsed']:.1f} s · Worker RAM {status['resources']['process_mib']} MiB")
        if "epoch" in status:
            st.write(f"Epoch {status['epoch']} · training loss {status['train_loss']:.3f} · "
                     f"validation loss {status['validation_loss']:.3f}")
            st.caption(f"Training accuracy {status['train_accuracy']:.1%} · validation accuracy {status['validation_accuracy']:.1%}")
        if "completed" in status:
            st.caption(f"Processed {status['completed']:,} of {status['total']:,} rows in this stage")
        if "error" in status:
            st.warning(status["error"])
        if "accuracy" in status:
            st.success(f"Model saved. Held-out accuracy {status['accuracy']:.1%} on {status['test']} records.")
        if not running and not ("accuracy" in status or "error" in status):
            st.warning("The worker stopped before publishing a result. Review logs/worker.log or resume a checkpoint.")
    if running and st.button("Request safe cancellation"):
        CANCEL.touch()
        st.info("The worker will stop at the next safe step.")


def training_view():
    st.header("Quantum Model Training")
    worker_status()
    datasets = {entry["id"]: entry for entry in available()}
    running = job_running()
    if running:
        st.button("Refresh training controls")
    checkpoints = checkpoint_index()
    if checkpoints:
        with st.expander("Interrupted variational jobs"):
            identifier = st.selectbox("Recoverable checkpoint", checkpoints)
            if st.button("Resume checkpoint", disabled=running):
                launch(None, None, identifier)
                st.rerun()
            confirm = st.checkbox("Remove this interrupted checkpoint")
            if st.button("Delete checkpoint", disabled=running or not confirm):
                cleanup_model(identifier)
                st.rerun()
    if not datasets:
        st.info("Prepare a labelled dataset before training.")
        return
    dataset_id = pick_dataset(datasets)
    dataset = datasets[dataset_id]
    cols = st.columns(3)
    algorithm = cols[0].selectbox("Algorithm", ALGORITHMS, disabled=running)
    preset_name = cols[1].selectbox("Training preset", list(settings()["presets"]), index=1, disabled=running)
    mode = cols[2].selectbox("Classification mode", ["binary", "multiclass"], disabled=running)
    key = f"{algorithm}-{preset_name}"
    config = preset(preset_name, algorithm)
    options = dataset["classes"]
    default = [code for code in options if code < 8 or dataset["dataset"] == "CICIoT2023"]
    categories = st.multiselect("Training categories", options, default=default, format_func=lambda code: NAMES[code],
                                disabled=running, key=f"classes-{dataset_id}")
    dim = [4, 6, 8] if preset_name == "Extended Training" else [4, 6]
    cols = st.columns(3)
    n_dim = cols[0].selectbox("Qubits" if algorithm != "Random Forest" else "Feature dimension", dim,
                             index=dim.index(config["qubits"]), disabled=running, key=f"{key}-qubits")
    config.update(mode=mode, categories=categories, qubits=n_dim)
    config["train"] = cols[1].number_input("Training sample limit", 2, 1000 if algorithm == "QSVM" else 5000,
                                            config["train"], disabled=running, key=f"{key}-train")
    config["test"] = cols[2].number_input("Evaluation sample limit", 2, 1000, config["test"],
                                           disabled=running, key=f"{key}-test")
    with st.expander("Training settings"):
        cols = st.columns(3)
        config["method"] = cols[0].selectbox("Dimensionality reduction", ["selection", "PCA"], disabled=running)
        config["seed"] = cols[1].number_input("Random seed", 0, 2**32 - 1, config["seed"], disabled=running)
        config["workers"] = cols[2].number_input("CPU threads", 1, 8, config["workers"],
                                                  disabled=running, key=f"{key}-threads")
        config["balanced"] = st.checkbox("Balance the training sample by source category", value=True, disabled=running)
        if algorithm in NEURAL:
            cols = st.columns(3)
            config["layers"] = cols[0].number_input("Variational layers", 1, 3, config["layers"], disabled=running, key=f"{key}-layers")
            config["epochs"] = cols[1].number_input("Epochs", 1, 80, config["epochs"], disabled=running, key=f"{key}-epochs")
            config["lr"] = cols[2].number_input("Learning rate", .0001, .3, config["lr"], format="%.4f", disabled=running)
            cols = st.columns(3)
            config["batch"] = cols[0].number_input("Batch size", 1, 32, config["batch"], disabled=running, key=f"{key}-batch")
            config["validation"] = cols[1].number_input("Validation sample limit", 2, 1000, config["validation"],
                                                        disabled=running, key=f"{key}-validation")
            config["patience"] = cols[2].number_input("Early stopping patience", 1, 20, config["patience"], disabled=running)
    if algorithm != "Random Forest":
        with st.expander("Quantum circuit preview"):
            st.code(circuit_details(algorithm, n_dim, config["layers"], 0.)[0], language=None)
    if st.button("Start training", type="primary", disabled=running or 0 not in categories or len(categories) < 2):
        launch(dataset_id, config)
        st.rerun()

