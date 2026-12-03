from src.datasets import CORRECTED, DESCRIPTIONS, NAMES, ORIGINAL, PRIMARY, available
from src.runtime import MODELS, read_json


def coverage_registry():
    datasets = available()
    models = [read_json(path) for path in MODELS.glob("*/metadata.json")]
    registry = []
    for code, name in enumerate(NAMES):
        associated = {10: ["CICIoT2023"], 11: ["CIC-Bell-DNS-EXF-2021"],
                      12: ["CIC-Bell-DNS-EXF-2021"]}.get(code, [PRIMARY, CORRECTED])
        relevant = [item for item in datasets if item["dataset"] in associated or str(code) in item["split_counts"]]
        sources = sorted(set(associated) | {item["dataset"] for item in relevant if str(code) in item["split_counts"]})
        observed = sorted({label for item in relevant for label in item["original_by_category"].get(str(code), [])})
        available_rows = sum(sum(item["split_counts"].get(str(code), {}).values()) for item in relevant)
        eligible = any(code in item["classes"] for item in relevant)
        evaluated = []
        for model in models:
            if code not in model["classes"]:
                continue
            is_specific = model["config"]["mode"] == "multiclass"
            result = model["metrics"]["category_breakdown"][str(code)]
            label = name if is_specific else ("Benign" if code == 0 else "Malicious")
            report = model["metrics"]["report"][label]
            evaluated.append({
                "model_id": model["id"], "algorithm": model["config"]["algorithm"],
                "dataset": model["dataset_name"], "mode": model["config"]["mode"], "target_measured": label,
                "training_rows": model["split_counts"]["train"][str(code)], "test_rows": result["count"],
                "correct": result["correct"], "category_recall": result["recall"],
                "class_precision": report["precision"] if is_specific else None,
                "class_f1": report["f1-score"] if is_specific else None,
                "features": model["features"],
            })
        if any(result["mode"] == "multiclass" for result in evaluated):
            status = "Trained and evaluated"
        elif evaluated:
            status = "Evaluated in binary mode"
        elif code in (11, 12):
            status = "Not implemented"
        elif eligible:
            status = "Experimental"
        else:
            status = "Insufficient data" if relevant else "Dataset unavailable"
        limitation = ("Compatible DNS annotations and schema required. Results would cover DNS methods only."
                      if code in (11, 12) else "Capture conditions and small held-out class counts can limit generalization.")
        registry.append({
            "class_id": code, "name": name, "description": DESCRIPTIONS[code], "datasets": sources,
            "known_labels": ORIGINAL[code], "observed_labels": observed, "retained_records": available_rows,
            "candidate_schemas": {entry["id"]: entry["features"] for entry in relevant},
            "status": status, "implementation": "Planned" if code in (11, 12) else "Adapter available",
            "training_status": "Trained" if evaluated else "No evaluated training artifact",
            "evaluation_status": "Evaluated" if evaluated else "Pending",
            "verified_models": sorted({entry["algorithm"] for entry in evaluated}),
            "evaluations": evaluated, "limitation": limitation,
        })
    return registry

