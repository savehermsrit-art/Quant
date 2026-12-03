from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def render():
    return AppTest.from_file(str(APP), default_timeout=30).run()


def navigate(app, title):
    app.sidebar.radio[0].set_value(title).run()
    assert not app.exception
    assert not app.error


def test_empty_pages(workspace, monkeypatch):
    from dashboard import common, data_train

    monkeypatch.setattr(data_train, "RAW", workspace.RAW)
    monkeypatch.setattr(common, "settings", workspace.settings)
    monkeypatch.setattr(data_train, "settings", workspace.settings)
    app = render()
    for title in app.sidebar.radio[0].options:
        navigate(app, title)
    assert any("Status" in table.value and table.value["Status"].eq("Dataset unavailable").any()
               for table in app.dataframe)


def test_import_and_prediction(sample_csv, monkeypatch):
    from dashboard import common, data_train
    from src import runtime, training

    monkeypatch.setattr(data_train, "RAW", runtime.RAW)
    monkeypatch.setattr(common, "settings", runtime.settings)
    monkeypatch.setattr(data_train, "settings", runtime.settings)
    app = render()
    navigate(app, "Dataset Management")
    next(button for button in app.button if button.label == "Prepare dataset").click().run()
    assert not app.error
    from src.datasets import available

    assert len(available()) == 1
    cfg = training.preset("Quick Test", "VQC")
    cfg.update(epochs=1, train=24, validation=9, test=12)
    training.train(available()[0]["id"], cfg)
    for title in ("Overview", "Quantum Model Training", "Model Performance", "Model Comparison",
                  "Quantum Circuit Explorer", "Attack Coverage", "Intrusion Detection"):
        navigate(app, title)
    next(button for button in app.button if button.label == "Predict this record").click().run()
    assert not app.error
    assert any(metric.label == "Predicted class" for metric in app.metric)
    next(radio for radio in app.radio if radio.label == "Prediction mode").set_value("Recorded replay").run()
    for name in ("Start", "Pause", "Resume", "Stop"):
        next(button for button in app.button if button.label == name).click().run()
        assert not app.error

