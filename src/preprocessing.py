import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, StandardScaler

from src.datasets import column_name, numeric


def feature_frame(frame, features):
    names = [column_name(name) for name in frame.columns]
    repeated = {name for name in features if names.count(name) > 1}
    if repeated:
        raise ValueError(f"Ambiguous duplicate feature columns: {', '.join(sorted(repeated))}.")
    missing = set(features) - set(names)
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(sorted(missing))}.")
    data = frame.set_axis(names, axis=1)[features]
    cleaned = numeric(data)
    invalid = data.notna() & cleaned.isna()
    # Infinite values are recognized as missing by the fitted imputer.
    infinite = data.astype(str).apply(lambda col: col.str.strip().str.lower().isin(
        {"inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"}))
    if (invalid & ~infinite).any(axis=None):
        raise ValueError("Feature columns contain nonnumeric text. Supply numeric or empty cells.")
    if cleaned.isna().all(axis=1).any():
        raise ValueError("At least one record has no usable values for the model features.")
    return cleaned


def fit_pipeline(frame, columns, y, qubits, method, seed):
    data = frame[columns]
    columns = [column for column in columns if data[column].nunique(dropna=True) > 1]
    if len(columns) < qubits:
        raise ValueError(f"Only {len(columns)} varying training features for {qubits} qubits. Lower the qubit count or use more records.")
    stages = [("impute", SimpleImputer(strategy="median"))]
    if method == "PCA":
        stages += [("standardize", StandardScaler()), ("reduce", PCA(qubits, random_state=seed))]
    else:
        stages += [("reduce", SelectKBest(f_classif, k=qubits))]
    scaling = [("rank", QuantileTransformer(n_quantiles=min(256, len(frame)), random_state=seed)),
               ("angle", MinMaxScaler(feature_range=(-np.pi, np.pi), clip=True))]
    stages += scaling
    pipeline = Pipeline(stages).fit(data[columns], y)
    if method == "selection":
        selected = [col for col, keep in zip(columns, pipeline["reduce"].get_support()) if keep]
        # Refit the imputer and scaler on the selected columns only for a minimal upload schema.
        pipeline = Pipeline([stages[0], *scaling]).fit(data[selected])
        return pipeline, selected, selected
    return pipeline, columns, [f"PC{i + 1}" for i in range(qubits)]

