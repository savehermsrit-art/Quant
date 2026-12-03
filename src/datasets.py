import re
import unicodedata
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from math import ceil
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.runtime import LOGS, PROCESSED, check_space, exclusive, guard, initialize, read_json, settings, write_json

NAMES = ["Benign", "DoS", "DDoS", "Port scanning", "SSH brute force", "FTP brute force",
         "Botnet", "HTTP/Web brute force", "SQL injection", "Cross-site scripting",
         "ARP spoofing", "DNS tunnelling", "Network data exfiltration"]
DESCRIPTIONS = [
    "Normal background network flows.", "Service disruption from one source.",
    "Distributed service disruption.", "Probing for network services.",
    "Repeated SSH login attempts.", "Repeated FTP login attempts.",
    "Traffic attributed to botnet activity.", "Repeated web application login attempts.",
    "Database queries injected through application input.", "Script injection into web content.",
    "Forged ARP mappings on a local network.", "Traffic carried through DNS queries.",
    "Transfer of data out of a monitored network.",
]
PRIMARY = "CICIDS2017"
CORRECTED = "CICIDS2017 corrected (Liu et al. 2022)"
DATASET_LINKS = {
    PRIMARY: "https://www.unb.ca/cic/datasets/ids-2017.html",
    CORRECTED: "https://intrusion-detection.distrinet-research.be/CNS2022/Dataset_Download.html",
    "UNSW-NB15": "https://research.unsw.edu.au/projects/unsw-nb15-dataset",
    "CICIoT2023": "https://www.unb.ca/cic/datasets/iotdataset-2023.html",
    "CIC-Bell-DNS-EXF-2021": "https://www.unb.ca/cic/datasets/dns-exf-2021.html",
}
ORIGINAL = [
    ["BENIGN"], ["DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest"],
    ["DDoS"], ["PortScan"], ["SSH-Patator"], ["FTP-Patator"], ["Bot", "Botnet"],
    ["Web Attack – Brute Force"], ["Web Attack – Sql Injection"], ["Web Attack – XSS"],
    ["MITM-ArpSpoofing"], [], [],
]
FEATURES = (
    "flow duration", "total fwd packets", "total backward packets",
    "total length of fwd packets", "total length of bwd packets",
    "fwd packet length max", "fwd packet length mean", "fwd packet length std",
    "bwd packet length max", "bwd packet length mean", "bwd packet length std",
    "flow bytes s", "flow packets s", "flow iat mean", "flow iat std",
    "fwd iat mean", "bwd iat mean", "packet length mean", "packet length variance",
    "average packet size", "down up ratio", "active mean", "idle mean",
    "syn flag count", "ack flag count",
)
CIC_IOT_FEATURES = (
    "flow duration", "rate", "srate", "drate", "syn flag number", "ack flag number",
    "tot sum", "min", "max", "avg", "std", "iat", "number", "variance",
)


def words(value):
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", str(value)).casefold()))


def label_key(value):
    # A broken dash can appear as "â€“" decoded through legacy encodings.
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    normalized = re.sub(r"â[^a-z0-9]*", " ", normalized)
    return words(normalized).replace(" ", "")


MAPPING = {label_key(label): code for code, labels in enumerate(ORIGINAL[:10]) for label in labels}
IOT_MAPPING = {"benigntraffic": 0, "mitmarpspoofing": 10}
UNSW_MAPPING = {"normal": 0, "dos": 1}
SCHEMAS = {
    PRIMARY: ("label", FEATURES, MAPPING, "latin-1"),
    CORRECTED: ("label", FEATURES, MAPPING, "utf-8-sig"),
    "CICIoT2023": ("label", CIC_IOT_FEATURES, IOT_MAPPING, "utf-8-sig"),
    "UNSW-NB15": ("attack cat", ("dur", "spkts", "dpkts", "sbytes", "dbytes", "rate",
                                "sload", "dload", "sinpkt", "dinpkt", "sjit", "djit",
                                "smean", "dmean"), UNSW_MAPPING, "utf-8-sig"),
}
ALIASES = {
    "total fwd packet": "total fwd packets",
    "total bwd packets": "total backward packets",
    "total length of fwd packet": "total length of fwd packets",
    "total length of bwd packet": "total length of bwd packets",
}


def column_name(name):
    normalized = words(name)
    return ALIASES.get(normalized, normalized)


@contextmanager
def csv_members(source):
    """Open archive members by stream without extracting or writing to member paths."""
    if source.is_file() and source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            members = sorted([item for item in archive.infolist()
                              if not item.is_dir() and item.filename.lower().endswith(".csv")
                              and not item.filename.startswith("__MACOSX/")], key=lambda item: item.filename)
            if sum(item.file_size for item in members) > 15 * 1024**3:
                raise ValueError("Archive CSV contents exceed 15 GiB. Select smaller labelled partitions.")
            yield [(item.filename, lambda item=item: archive.open(item)) for item in members]
    else:
        if source.is_dir():
            paths = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() == ".csv")
        else:
            paths = [source] if source.is_file() and source.suffix.lower() == ".csv" else []
        yield [(p.name, lambda p=p: p.open("rb")) for p in paths]


def numeric(frame):
    clean = frame.apply(pd.to_numeric, errors="coerce").astype("float32")
    return clean.replace([np.inf, -np.inf], np.nan)


def prepare(source, dataset=PRIMARY, seed=None, per_class=None, notify=lambda _: None):
    initialize()
    cfg = settings()
    source = Path(source).resolve()
    seed = cfg["seed"] if seed is None else seed
    per_class = cfg["per_class_rows"] if per_class is None else per_class
    if not 20 <= per_class <= 20000:
        raise ValueError("Rows per class must be between 20 and 20,000.")
    if dataset not in SCHEMAS:
        raise ValueError("Choose an available dataset adapter.")
    check_space(128 * 1024**2)
    with exclusive(LOGS / "prepare.lock"):
        return _prepare(source, dataset, seed, per_class, cfg, notify)


def _prepare(source, dataset, seed, per_class, cfg, notify):
    label_column, allowed, mapping, encoding = SCHEMAS[dataset]
    originals, excluded, missing = Counter(), Counter(), Counter()
    seen, cost = Counter(), Counter()
    pools = {}
    rng = np.random.default_rng(seed)
    with csv_members(source) as members:
        if not members:
            raise ValueError("No CSV files found. Choose a CSV, a CSV folder, or MachineLearningCSV.zip.")
        official_splits = {
            name: ("test" if "testing" in name.lower() else "train" if "training" in name.lower() else "")
            for name, _ in members
        }
        preserve_unsw = dataset == "UNSW-NB15" and set(official_splits.values()) == {"train", "test"}
        headers = []
        for name, op in members:
            with op() as handle:
                header = pd.read_csv(handle, nrows=0, encoding=encoding).columns
            columns = {column_name(column): column for column in header}
            if label_column not in columns:
                raise ValueError(f"{name} is missing the {label_column!r} column.")
            if dataset == CORRECTED and "attempted category" not in columns:
                raise ValueError(f"{name} lacks the corrected release's Attempted Category column.")
            headers.append(columns)
        features = [f for f in allowed if all(f in header for header in headers)]
        if len(features) < 8:
            raise ValueError(f"Only {len(features)} compatible numeric columns across files. At least eight are required.")
        for (name, op), columns in zip(members, headers):
            notify(f"Reading {name}")
            source_columns = [columns[c] for c in [*features, label_column]]
            if dataset == CORRECTED:
                source_columns.append(columns["attempted category"])
            rename = {v: k for k, v in columns.items()}
            with op() as handle:
                chunks = pd.read_csv(handle, usecols=source_columns, chunksize=cfg["csv_chunk_rows"],
                                     encoding=encoding, low_memory=False)
                for chunk in chunks:
                    guard()
                    chunk = chunk.rename(columns=rename)
                    labels = chunk[label_column].fillna("<missing>").astype(str).str.strip()
                    if dataset == CORRECTED:
                        attempted = pd.to_numeric(chunk["attempted category"], errors="coerce").ne(-1)
                        labels = labels.mask(attempted & ~labels.str.contains("attempted", case=False),
                                             labels + " - Attempted")
                    counts = labels.value_counts().to_dict()
                    originals.update(counts)
                    codes = labels.map({label: mapping.get(label_key(label), -1) for label in counts})
                    excluded.update({lab: num for lab, num in counts.items() if label_key(lab) not in mapping})
                    frame = numeric(chunk[features])
                    missing.update(frame.isna().sum().to_dict())
                    present = (codes >= 0) & frame.notna().any(axis=1)
                    cost["all_missing_supported"] += int(((codes >= 0) & ~present).sum())
                    frame = frame.loc[present].copy()
                    # Canonicalize signed zero and missing values before hashing.
                    frame = frame + np.float32(0)
                    frame["id"] = pd.util.hash_pandas_object(frame, index=False)
                    frame["category"] = codes.loc[present].astype("int8")
                    frame["original_label"] = labels.loc[present]
                    frame["priority"] = rng.random(len(frame))
                    capture_split = official_splits[name] if preserve_unsw else ""
                    frame["capture_split"] = capture_split
                    for code, group in frame.groupby("category", sort=False):
                        seen[int(code)] += len(group)
                        pool_key = (code, capture_split)
                        if pool_key in pools:
                            group = pd.concat([pools[pool_key], group], ignore_index=True)
                        group = group.sort_values("priority")
                        unique = group.drop_duplicates("id")
                        cost["duplicates_observed"] += len(group) - len(unique)
                        pools[pool_key] = unique.head(per_class).copy()
    if not pools:
        raise ValueError("No supported, usable labeled records were found. Check the dataset selection and labels.")
    sampled = pd.concat(pools.values(), ignore_index=True)
    conflict = sampled["id"].duplicated(keep=False)
    cost["conflicting_retained"] = int(conflict.sum())
    sampled = sampled.loc[~conflict].drop(columns="priority").sort_values("id").reset_index(drop=True)
    sampled["id"] = sampled["id"].map(lambda value: f"{value:016x}")
    counts = sampled["category"].value_counts().to_dict()
    eligible = sorted(code for code, count in counts.items() if count >= cfg["minimum_class_rows"])
    if preserve_unsw:
        eligible = [code for code in eligible if
                    min(sampled.loc[sampled["category"] == code, "capture_split"].value_counts()
                        .reindex(["train", "test"], fill_value=0)) >= 6]
    if 0 not in eligible or len(eligible) < 2:
        raise ValueError(f"Need benign and an attack with at least {cfg['minimum_class_rows']} unique usable records. Found {counts}.")
    sampled["split"] = "insufficient"
    split_method = "Reproducible per-category row stratification (~70/15/15). Capture sessions may cross splits."
    for code in eligible:
        indices = sampled.index[sampled["category"] == code]
        shuffle = np.random.default_rng(seed + code)
        if preserve_unsw:
            official_train = indices[sampled.loc[indices, "capture_split"].eq("train")]
            test = indices[sampled.loc[indices, "capture_split"].eq("test")]
            independent = shuffle.permutation(official_train)
            train, val = np.split(independent, [len(independent) - ceil(len(independent) * .18)])
            split_method = ("Publisher's prepared train/test files kept separate. "
                            "Validation drawn from training. Cross-partition duplicates removed.")
        else:
            randomized = shuffle.permutation(indices)
            holdout = ceil(len(indices) * .30)
            train, val, test = np.split(randomized, [len(indices) - holdout, len(indices) - ceil(holdout / 2)])
        sampled.loc[train, "split"] = "train"
        sampled.loc[val, "split"] = "validation"
        sampled.loc[test, "split"] = "test"
    sampled = sampled.drop(columns="capture_split")
    split_id = sha256(pd.util.hash_pandas_object(sampled, index=False).values.tobytes()).hexdigest()[:20]
    data_id = f"{words(dataset).replace(' ', '-')}-{split_id}"
    split_counts = {str(code): {str(k): int(v) for k, v in part["split"].value_counts().items()}
                    for code, part in sampled.groupby("category")}
    meta = {
        "id": data_id, "dataset": dataset, "source": str(source), "files": [name for name, _ in members],
        "seed": seed, "cap": per_class, "raw_rows": sum(originals.values()),
        "original_labels": dict(originals), "excluded_labels": dict(excluded),
        "original_by_category": {str(code): sorted(label for label in originals
                                 if mapping.get(label_key(label)) == code) for code in set(mapping.values())},
        "invalid_numeric": dict(missing), "usable_before_dedup": dict(seen), "dedup": dict(cost),
        "split_method": split_method,
        "features": features, "classes": eligible, "split_counts": split_counts,
    }
    PROCESSED.mkdir(exist_ok=True, parents=True)
    target = PROCESSED / f"{data_id}.parquet"
    tmp = target.with_name(f".{uuid4().hex}.tmp")
    try:
        sampled.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(target)
        write_json(PROCESSED / f"{data_id}.json", meta)
    finally:
        tmp.unlink(missing_ok=True)
    return meta


def available():
    return [read_json(path) for path in sorted(PROCESSED.glob("*.json"))]


def load_dataset(identifier, split=None):
    if not re.fullmatch(r"[a-z0-9-]+", identifier):
        raise ValueError("Invalid dataset identifier.")
    path = PROCESSED / f"{identifier}.json"
    if not path.is_file():
        raise FileNotFoundError("Processed dataset missing. Import the archive in Dataset Management.")
    meta = read_json(path)
    filters = [("split", "==", split)] if split else None
    return meta, pd.read_parquet(path.with_suffix(".parquet"), filters=filters)

