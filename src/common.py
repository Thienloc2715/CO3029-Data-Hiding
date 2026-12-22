"""Shared helpers: data loading (incl. RTF-wrapped Test.csv) and the official metric."""
import io
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SUBS = os.path.join(ROOT, "submissions")
GAINS = np.arange(5) / 4


def _decode_rtf(raw: str) -> str:
    """Test.csv was saved by macOS TextEdit as RTF; recover the plain CSV text."""
    body = raw[raw.index("id,title,venue"):].rstrip()
    if body.endswith("}"):
        body = body[:-1]
    body = re.sub(r"\\uc\d ?", "", body)
    body = re.sub(r"\\u(-?\d+) ?", lambda m: chr(int(m.group(1)) % 65536), body)
    body = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes([int(m.group(1), 16)]).decode("cp1252"), body)
    return body.replace("\\\n", "\n").replace("\\{", "{").replace("\\}", "}").replace("\\\\", "\\")


def load_test() -> pd.DataFrame:
    clean = os.path.join(DATA, "test_clean.csv")
    if not os.path.exists(clean):
        raw = open(os.path.join(DATA, "Test_raw_rtf.csv"), encoding="latin-1").read()
        text = _decode_rtf(raw) if raw.lstrip().startswith("{\\rtf") else raw
        pd.read_csv(io.StringIO(text)).to_csv(clean, index=False)
    te = pd.read_csv(clean)
    assert len(te) == 596 and te.id.is_unique
    return te


def load_train() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA, "train.csv"))


def score_split(ids, pri, yt):
    """Official metric: harmonic mean of position-weighted relevance Q and recall R."""
    ids, pri, yt = np.asarray(ids), np.asarray(pri, float), np.asarray(yt)
    m = pri > 0
    npos = (yt > 1).sum()
    if m.sum() == 0 or npos == 0:
        return 0.0, 0.0, 0.0
    order = np.lexsort((ids[m].astype(str), -pri[m]))
    ys = yt[m][order]
    w = 1 / np.log2(np.arange(2, len(ys) + 2))
    q = (w * (ys - 1) / 4).sum() / w.sum()
    r = (ys > 1).sum() / npos
    return (0.0 if q == 0 or r == 0 else 2 * q * r / (q + r)), q, r


def check_submission(sub: pd.DataFrame, te: pd.DataFrame) -> None:
    assert list(sub.columns) == ["id", "priority"]
    assert len(sub) == 596 and sub.id.is_unique and set(sub.id) == set(te.id)
    assert np.isfinite(sub.priority).all() and (sub.priority >= 0).all()
    pos = sub.priority[sub.priority > 0]
    assert pos.is_unique, "tied positive priorities would be broken by text ID"
