import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd


def _ensure_path(path):
    return Path(path)


def _json_default(obj):
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def save_pickle(obj: Any, path: str):
    path = _ensure_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str) -> Any:
    path = _ensure_path(path)
    with open(path, "rb") as f:
        return pickle.load(f)


def save_csv(df: pd.DataFrame, path: str, index: bool = False):
    path = _ensure_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)


def load_csv(path: str) -> pd.DataFrame:
    path = _ensure_path(path)
    return pd.read_csv(path)


def save_json(obj: Any, path: str, indent: int = 2):
    path = _ensure_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False, default=_json_default)


def load_json(path: str) -> Any:
    path = _ensure_path(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
