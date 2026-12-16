"""Подготовка исходных CSV: текст, история и контекст выдачи, без обучения."""
import hashlib
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["search_id", "item_id"]
TEXT_COLUMNS = ["q_words", "q_chars", "q_digits", "title_words", "query_coverage",
                "prefix_coverage", "jaccard", "query_in_title", "number_coverage", "number_mismatch"]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=150000)
def tokenize(text):
    text = str(text).lower().replace("ё", "е").replace("[скрыто]", " ")
    tokens = frozenset(re.findall(r"[a-zа-я0-9]+", text))
    numbers = frozenset(re.findall(r"[a-zа-я]*\d+[a-zа-я0-9]*", text))
    return tokens, numbers, frozenset(t[:5] for t in tokens), " ".join(re.findall(r"[a-zа-я0-9]+", text))


def text_row(query, title):
    q, qnum, qp, qnorm = tokenize(query)
    t, tnum, tp, tnorm = tokenize(title)
    return [len(q), len(qnorm), len(qnum), len(t), len(q & t) / max(1, len(q)),
            len(qp & tp) / max(1, len(qp)), len(q & t) / max(1, len(q | t)),
            float(bool(qnorm) and qnorm in tnorm), len(qnum & tnum) / max(1, len(qnum)),
            len(qnum - tnum)]


def load_features(path, cache_dir=None):
    path = Path(path)
    digest = sha256_file(path)
    version = sha256_file(Path(__file__))[:12]
    cached = Path(cache_dir) / f"{path.name}-{digest[:16]}-{version}.pkl" if cache_dir else None
    if cached and cached.exists():
        print(f"Готовые признаки: {path.name}", flush=True)
        return pd.read_pickle(cached), digest
    columns = pd.read_csv(path, nrows=0).columns
    required = {*KEYS, "query", "title", "day", "category", "pctr", "price", "item_age_days",
                "user_item_views_7d", "user_views_7d", "user_item_hours_since_view",
                "user_history_present", "user_logcat_view_share_7d", "price_vs_user_logcat_median_7d"}
    if not required.issubset(columns):
        raise ValueError(f"Не хватает колонок: {sorted(required-set(columns))}")
    types = {c: ("string" if c in {*KEYS, "query", "title"} else "float32") for c in columns}
    frames = []
    count = 0
    for frame in pd.read_csv(path, dtype=types, chunksize=200000):
        extra = pd.DataFrame([text_row(q, t) for q, t in zip(frame["query"].fillna(""), frame.title.fillna(""))],
                             columns=TEXT_COLUMNS, index=frame.index, dtype="float32")
        frames.append(pd.concat([frame.drop(columns=["query", "title"]), extra], axis=1))
        count += len(frame)
        print(f"{path.name}: подготовлено {count:,} показов", flush=True)
    f = pd.concat(frames, ignore_index=True)
    tokenize.cache_clear()
    if f.empty or f[KEYS].isna().any().any() or f[KEYS].eq("").any().any() or f.duplicated(KEYS).any():
        raise ValueError("Пустые данные, пропущенные ID или повторяющиеся пары")
    if not np.isfinite(f.pctr).all() or not f.pctr.between(0, 1).all():
        raise ValueError("pctr должен быть конечным и находиться в [0,1]")
    grouped = f.groupby("search_id", sort=False)
    if grouped.day.nunique().gt(1).any():
        raise ValueError("Одна выдача относится к разным дням")
    f["search_size"] = grouped.pctr.transform("size").astype("float32")
    f["price_rank"] = grouped.price.rank(pct=True)
    f["seen_item"] = f.user_item_views_7d.gt(0).astype("float32")
    f["price_history_distance"] = f.price_vs_user_logcat_median_7d.abs()
    p = f.pctr.clip(1e-6, 1 - 1e-6)
    f["pctr_logit"] = np.log(p / (1 - p))
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        f.to_pickle(cached)
    return f, digest
