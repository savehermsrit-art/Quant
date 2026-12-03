import math

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.common import artifact_for, choose_model, circuit_details, label_model
from src.dashboard_ops import cleanup_model, job_running
from src.coverage import coverage_registry
from src.datasets import NAMES, available
from src.training import ALGORITHMS, model_dir, model_index


def overview():
    st.header("Overview")
    models, datasets = model_index(), available()
    latest = next((model for model in models if model["config"]["algorithm"] in ALGORITHMS[:3]), None)
    active = next((m for m in models if m["id"] == st.session_state.get("active_model")), latest)
    cols = st.columns(4)
    cols[0].metric("Active model", active["config"]["algorithm"] if active else "Untrained")
    cols[1].metric("Saved models", len(models))
    cols[2].metric("Latest test accuracy", f"{latest['metrics']['accuracy']:.1%}" if latest else "—")
    cols[3].metric("Latest macro F1", f"{latest['metrics']['report']['macro avg']['f1-score']:.1%}" if latest else "—")
    if latest:
        st.caption(f"{label_model(latest)} · {latest['metrics']['evaluated']:,} fixed held-out records · {latest['dataset_name']}")
    counts = st.session_state.get("analysis_counts", {"Benign": 0, "Malicious": 0})
    cols = st.columns(3)
    cols[0].metric("Records analysed this session", sum(counts.values()))
    cols[1].metric("Benign predictions", counts["Benign"])
    cols[2].metric("Malicious predictions", counts["Malicious"])
    st.markdown("#### Local simulator")
    st.write("PennyLane · default.qubit · CPU")
    if active:
        st.write("Evaluated categories for the active model: " + ", ".join(NAMES[code] for code in active["classes"]))
        st.caption("Binary models score each traffic category as benign or malicious.")
    if datasets:
        st.markdown("#### Prepared datasets")
        st.dataframe([{"Dataset": d["dataset"], "Raw records": d["raw_rows"],
                       "Eligible categories": len(d["classes"]), "Prepared ID": d["id"]} for d in datasets],
                     hide_index=True, width="stretch")
    else:
        st.info("Import a CICIDS2017 CSV archive in Dataset Management to begin.")


def performance():
    st.header("Model Performance")
    meta = choose_model("performance-model")
    if meta is None:
        return
    cfg, metrics = meta["config"], meta["metrics"]
    macro = metrics["report"]["macro avg"]
    cols = st.columns(4)
    for slot, name, score in zip(cols, ("Accuracy", "Macro precision", "Macro recall", "Macro F1"),
                                 (metrics["accuracy"], macro["precision"], macro["recall"], macro["f1-score"])):
        slot.metric(name, f"{score:.1%}")
    st.caption(f"{cfg['mode'].title()} · {metrics['evaluated']:,} fixed held-out records · "
               f"{metrics['correct']} correct · {metrics['incorrect']} incorrect · "
               f"training {meta['training_seconds']:.2f} s · inference {metrics['latency_ms']:.2f} ms/record")
    st.caption(f"Benign-to-malicious rate {metrics['false_positive_rate']:.1%} · "
               f"malicious-to-benign rate {metrics['false_negative_rate']:.1%}")
    if metrics["roc_auc"] is not None:
        st.caption(f"{'Macro one-vs-rest ' if cfg['mode'] == 'multiclass' else ''}ROC-AUC {metrics['roc_auc']:.3f}")
    figure = px.imshow(metrics["confusion"], x=meta["labels"], y=meta["labels"], text_auto=True,
                       labels={"x": "Predicted label", "y": "Actual label", "color": "Flows"},
                       color_continuous_scale="Teal", aspect="auto")
    st.plotly_chart(figure, width="stretch")
    report = pd.DataFrame.from_dict({key: value for key, value in metrics["report"].items() if isinstance(value, dict)},
                                   orient="index")
    st.dataframe(report, width="stretch")
    if cfg["mode"] == "multiclass" and "per_class_rates" in metrics:
        with st.expander("Per-class error rates (one vs. rest)"):
            st.dataframe(pd.DataFrame.from_dict(metrics["per_class_rates"], orient="index"))
    st.bar_chart(report.loc[meta["labels"], ["precision", "recall", "f1-score"]])
    if meta["history"]:
        history = pd.DataFrame(meta["history"]).set_index("epoch")
        cols = st.columns(2)
        cols[0].line_chart(history[["train_accuracy", "validation_accuracy"]])
        cols[1].line_chart(history[["train_loss", "validation_loss"]])
        st.caption(f"Quantum parameter change (L2) · {meta['quantum_weight_change']:.4f}")
    events = pd.read_csv(model_dir(meta["id"]) / "predictions.csv", dtype={"id": str})
    st.markdown("#### Incorrect predictions")
    st.dataframe(events.loc[~events["correct"]], hide_index=True, width="stretch")
    st.download_button("Download test predictions", events.to_csv(index=False), "test-predictions.csv", "text/csv")
    with st.expander("Model artifact maintenance"):
        confirm = st.checkbox("Remove this saved model and its evaluation artifacts")
        if st.button("Delete saved model", disabled=not confirm or job_running()):
            cleanup_model(meta["id"])
            artifact_for.clear()
            st.rerun()


def comparison():
    st.header("Model Comparison")
    rows = []
    for model in model_index():
        m, c = model["metrics"], model["config"]
        macro = m["report"]["macro avg"]
        rows.append(dict(Model=label_model(model), Dataset=model["dataset_name"], Dataset_ID=model["dataset"],
                         Mode=c["mode"], Test_ID=model["test_identity"][:12], Accuracy=m["accuracy"],
                         Precision=macro["precision"], Recall=macro["recall"], F1=macro["f1-score"],
                         Training_seconds=model["training_seconds"], Latency_ms=m["latency_ms"],
                         Qubits=c["qubits"] if c["algorithm"] != "Random Forest" else None,
                         Training_rows=model["counts"]["train"], Test_rows=m["evaluated"], Reduction=c["method"],
                         Features=", ".join(model["components"])))
    if not rows:
        st.info("Train and evaluate a model to populate the comparison.")
        return
    frame = pd.DataFrame(rows)
    st.dataframe(frame, hide_index=True, width="stretch")
    st.caption("Match dataset ID, classification mode and test ID for a common held-out sample. "
               "Training size, feature reduction and selected features may differ.")
    groups = frame.groupby(["Dataset_ID", "Mode", "Test_ID"], sort=False)
    cohort = st.selectbox("Evaluation cohort", list(groups.groups), format_func=lambda item: f"{item[1]} · {item[2]} · {item[0]}")
    st.bar_chart(groups.get_group(cohort).set_index("Model")[["Accuracy", "F1"]])


def circuits():
    st.header("Quantum Circuit Explorer")
    st.caption("Execution mode: Local quantum simulation.")
    models = {label_model(m): m["config"] for m in model_index() if m["config"]["algorithm"] in ALGORITHMS[:3]}
    source = st.selectbox("Circuit source", ["Configure a circuit", *models])
    if source in models:
        algorithm, qubits, layers = (models[source][name] for name in ("algorithm", "qubits", "layers"))
    else:
        cols = st.columns(3)
        algorithm = cols[0].selectbox("Quantum model", ALGORITHMS[:3])
        qubits = cols[1].selectbox("Qubits", [4, 6, 8])
        layers = 1 if algorithm == "QSVM" else cols[2].selectbox("Layers", [1, 2, 3])
    feature = st.slider("Normalized example feature", -1., 1., .35)
    angle = feature * math.pi
    drawing, depth, gates, types = circuit_details(algorithm, qubits, layers, angle)
    st.markdown(f"The example feature **{feature:.2f}** is multiplied by π, giving an RY rotation of **{angle:.3f} radians**.")
    cols = st.columns(4)
    for slot, name, value in zip(cols, ("Qubits", "Depth", "Gates", "Trainable quantum parameters"),
                                 (qubits, depth, gates, 0 if algorithm == "QSVM" else 3 * qubits * layers)):
        slot.metric(name, value)
    st.code(drawing, language=None)
    st.write("Simulator: default.qubit")
    st.write("Readout: statevector fidelity overlaps." if algorithm == "QSVM" else "Readout: Pauli Z expectation on each qubit.")
    st.json(types)


def coverage():
    st.header("Attack Coverage")
    registry = coverage_registry()
    code = st.selectbox("Category details", range(len(NAMES)), format_func=lambda number: NAMES[number])
    rows = [{"Category": item["name"], "Dataset": " / ".join(item["datasets"]), "Status": item["status"],
             "Retained records": item["retained_records"], "Models": ", ".join(item["verified_models"])}
            for item in registry]
    st.dataframe(rows, hide_index=True, width="stretch")
    selected = registry[code]
    st.write(selected["description"])
    found = selected["observed_labels"]
    st.caption("Observed source labels · " + (", ".join(found) if found else "None imported"))
    if selected["known_labels"]:
        st.caption("Known adapter labels · " + ", ".join(selected["known_labels"]))
    st.caption(selected["limitation"])
    results = []
    for item in selected["evaluations"]:
        results.append({"Model": f"{item['algorithm']} · {item['model_id'][:8]}", "Dataset": item["dataset"],
                        "Mode": item["mode"], "Train": item["training_rows"], "Test": item["test_rows"],
                        "Correct": item["correct"], "Category recall": item["category_recall"],
                        "Class precision": item["class_precision"], "Class F1": item["class_f1"],
                        "Target measured": item["target_measured"], "Input schema": ", ".join(item["features"])})
    if results:
        st.dataframe(results, hide_index=True, width="stretch")
    st.caption("Binary category recall measures the expected benign or malicious group. Row-stratified results can share capture conditions across splits.")

