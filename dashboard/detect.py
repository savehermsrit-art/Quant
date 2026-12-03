import logging
import time
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd
import streamlit as st

from dashboard.common import artifact_for, choose_model
from src.dashboard_ops import batch_predict, record_events, replay_event
from src.datasets import NAMES
from src.training import heldout, predict


def count_predictions(result):
    counts = st.session_state.get("analysis_counts", {"Benign": 0, "Malicious": 0})
    for verdict, count in result["verdict"].value_counts().items():
        counts[verdict] += int(count)
    st.session_state.analysis_counts = counts


def detection():
    st.header("Intrusion Detection")
    meta = choose_model("detect-model")
    if meta is None:
        return
    st.session_state.active_model = meta["id"]
    mode = st.radio("Prediction mode", ["Single record", "Batch CSV", "Recorded replay"], horizontal=True)
    if mode == "Batch CSV":
        batch_view(meta)
        return
    frame = heldout(meta)
    if mode == "Recorded replay":
        replay(meta, frame)
    else:
        single(meta, frame)


def batch_view(meta):
    st.write("Required numeric columns: " + ", ".join(meta["features"]))
    content = st.file_uploader("Network flow CSV", type="csv")
    if content and st.button("Classify CSV", type="primary"):
        outputs = batch_predict(artifact_for(meta["id"]), content, content.size)
        count_predictions(outputs)
        st.session_state.batch_results = (meta["id"], content.file_id, outputs)
    saved = st.session_state.get("batch_results")
    if saved and content and saved[:2] == (meta["id"], content.file_id):
        outputs = saved[2]
        st.bar_chart(outputs["predicted"].value_counts(), color="#46dbbf")
        st.dataframe(outputs.head(250), hide_index=True, width="stretch")
        st.download_button("Download all predictions", outputs.to_csv(index=False), "predictions.csv", "text/csv")


def single(meta, frame):
    category = st.selectbox("Traffic category", sorted(frame["category"].unique()), format_func=lambda code: NAMES[code])
    group = frame.loc[frame["category"] == category].reset_index(drop=True)
    index = st.number_input("Held-out record", 1, len(group))
    row = group.iloc[int(index) - 1]
    st.dataframe(row[meta["features"]].rename("Input value").astype("float64"), width="stretch")
    st.caption(f"Actual dataset label · {row['original_label']}")
    if st.button("Predict this record", type="primary"):
        outputs = predict(artifact_for(meta["id"]), row.to_frame().T)
        count_predictions(outputs)
        event = dict(sequence=1, timestamp=datetime.now(timezone.utc).isoformat(), record=row["id"],
                     actual=row["original_label"], **outputs.iloc[0].to_dict())
        record_events([event], uuid4().hex, meta["id"], "single")
        st.session_state.single_results = (meta["id"], row["id"], outputs)
    saved = st.session_state.get("single_results")
    if saved and saved[:2] == (meta["id"], row["id"]):
        outputs = saved[2]
        result = outputs.iloc[0]
        columns = st.columns(4)
        columns[0].metric("Predicted class", result["predicted"])
        columns[1].metric("Verdict", result["verdict"])
        columns[2].metric("Model score", f"{result['model_score']:.3f}")
        columns[3].metric("Inference latency", f"{result['mean_batch_latency_ms']:.2f} ms")
        cfg = meta["config"]
        unit = "qubits" if cfg["algorithm"] != "Random Forest" else "inputs"
        st.caption(f"{cfg['algorithm']} · {cfg['qubits']} {unit} · Score may be uncalibrated")
        st.download_button("Download prediction", outputs.to_csv(index=False), "prediction.csv", "text/csv")


def replay(meta, frame):
    st.caption("Simulated network monitoring using recorded dataset records.")
    st.caption("Source: the selected model's fixed held-out traffic flows.")
    category = st.selectbox("Replay traffic category", [-1, *sorted(frame["category"].unique())],
                            format_func=lambda code: "All categories" if code == -1 else NAMES[code])
    speed = st.select_slider("Records per second", options=[1, 2, 4, 6, 8], value=2)
    source = frame if category == -1 else frame.loc[frame["category"] == category]
    scope = (meta["id"], category)
    state = st.session_state.get("replay")
    if not state or state["scope"] != scope:
        st.session_state.replay = dict(scope=scope, status="Ready", index=0, events=[], id=uuid4().hex)
    replay_tick(meta, source.reset_index(drop=True), speed)


@st.fragment(run_every=.5)
def replay_tick(meta, frame, speed):
    state = st.session_state.replay
    cols = st.columns(4)
    if cols[0].button("Start", disabled=state["status"] in ("Running", "Paused")):
        state.update(status="Running", index=0, events=[], id=uuid4().hex, previous=time.monotonic())
        st.rerun()
    if cols[1].button("Pause", disabled=state["status"] != "Running"):
        state["status"] = "Paused"
        st.rerun()
    if cols[2].button("Resume", disabled=state["status"] != "Paused"):
        state.update(status="Running", previous=time.monotonic())
        st.rerun()
    if cols[3].button("Stop", disabled=state["status"] not in ("Running", "Paused")):
        state["status"] = "Stopped"
        st.rerun()
    if state["status"] == "Running":
        steps = min(speed // 2 or 1, int((time.monotonic() - state["previous"]) * speed + .05))
        try:
            events = []
            limit = min(state["index"] + steps, len(frame))
            for i in range(state["index"], limit):
                events.append(replay_event(artifact_for(meta["id"]), frame.iloc[i], i + 1))
            if events:
                record_events(events, state["id"], meta["id"], "replay")
                count_predictions(pd.DataFrame(events))
                state["events"].extend(events)
                state["index"] = limit
                state["previous"] = time.monotonic()
            if limit >= len(frame):
                state["status"] = "Complete"
                st.rerun()
        except Exception as error:
            logging.exception("Replay failed")
            state["status"] = "Stopped"
            st.error(str(error))
    st.progress(state["index"] / len(frame), text=f"{state['status']} · {state['index']} / {len(frame)} flows")
    if state["events"]:
        events = pd.DataFrame(state["events"])
        last = events.iloc[-1]
        st.caption(f"Incoming flow {last['record']} · actual {last['actual']} · predicted {last['predicted']}")
        with st.expander("Latest incoming flow features"):
            row = frame.iloc[state["index"] - 1]
            st.dataframe(row[meta["features"]].rename("Input value").astype("float64"))
        st.dataframe(events.iloc[::-1].head(100), hide_index=True, width="stretch")
        st.download_button("Export replay events", events.to_csv(index=False), "replay.csv", "text/csv")

