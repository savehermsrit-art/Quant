import streamlit as st

from src.quantum import inspect_circuit
from src.runtime import resources, settings
from src.training import load_model, model_index


@st.fragment(run_every=5)
def resource_bar():
    r = resources()
    cfg = settings()
    st.caption(f"CPU {r['cpu_pct']:.0f}% · RAM {r['ram_pct']:.0f}%")
    st.caption(f"{r['available_mib']:,} MiB RAM available · {r['free_gib']:.1f} GiB disk free")
    st.caption(f"Dashboard memory {r['process_mib']:,} MiB")
    if r["available_mib"] < cfg["memory_warning_mib"]:
        st.warning("Available RAM is low. Use a smaller job or free memory before training.")
    if r["process_mib"] > cfg["process_target_mib"]:
        st.warning("Dashboard memory exceeds the configured working-set target.")
    if r["free_gib"] < cfg["disk_reserve_gib"]:
        st.warning("Disk space is below the configured reserve.")


def label_model(model):
    cfg = model["config"]
    return f"{cfg['algorithm']} · {cfg['mode'].title()} · {model['id'][:8]}"


def choose_model(key):
    def preference(model):
        config = model["config"]
        return config["algorithm"] != "VQC", config["mode"] != "multiclass"

    models = {model["id"]: model for model in sorted(model_index(), key=preference)}
    if not models:
        st.info("No trained model yet. Import labelled CSVs and start a job in Quantum Model Training.")
        return None
    identifier = st.selectbox("Saved model", models, format_func=lambda name: label_model(models[name]), key=key)
    return models[identifier]


@st.cache_resource(max_entries=1, show_spinner="Loading saved model…")
def artifact_for(identifier):
    return load_model(identifier)


@st.cache_data(max_entries=32)
def circuit_details(algorithm, qubits, layers, angle):
    drawing, report = inspect_circuit(algorithm, qubits, layers, angle)
    return drawing, report.depth, report.num_gates, dict(report.gate_types)

