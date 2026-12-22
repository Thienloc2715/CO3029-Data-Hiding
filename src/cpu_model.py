"""CPU classification model: multinomial logistic regression on TF-IDF + metadata."""
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

C = 2.0
ICLP_WEIGHT = 0.35  # test has no ICLP papers


def build(tr: pd.DataFrame, te: pd.DataFrame):
    tr, te = tr.copy(), te.copy()
    for d in (tr, te):
        d["title"] = d.title.fillna("").str.replace("&apos;", "'")
        d["authors"] = d.authors.fillna("")
    all_ = pd.concat([tr.drop(columns="Label"), te], ignore_index=True)
    # Vocabulary/IDF fitted on visible train+test metadata (transductive, no test labels).
    xw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english").fit_transform(all_.title)
    xc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                         max_features=60000).fit_transform(all_.title)
    xa = TfidfVectorizer(tokenizer=lambda s: [a.strip() for a in s.split(",") if a.strip()], lowercase=False,
                         min_df=2, token_pattern=None).fit_transform(all_.authors)
    meta = np.c_[pd.get_dummies(all_.venue).values, pd.get_dummies(all_.year.clip(2016, 2025)).values,
                 all_.authors.eq("").values, all_.doi.str.contains("semanticscholar").values,
                 all_.title.str.len().values / 100]
    x = sp.hstack([xw, 0.7 * xc, 0.5 * xa, sp.csr_matrix(meta.astype(float))]).tocsr()
    groups = pd.factorize(tr.title.map(lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()))[0]
    sw = np.where(tr.venue.values == "iclp", ICLP_WEIGHT, 1.0)
    return x[: len(tr)], x[len(tr):], tr.Label.values, sw, groups


def fit_predict(x_tr, y, sw, x_te):
    return LogisticRegression(C=C, max_iter=3000).fit(x_tr, y, sample_weight=sw).predict_proba(x_te)
