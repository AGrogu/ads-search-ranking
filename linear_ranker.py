"""Linear predictions, fitting, and alignment to the submission template."""
import warnings

import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from linear_data import KEYS
from linear_features import design


def previous_rule(frame):
    return (frame.pctr_logit + 2 * frame.seen_item + frame.query_coverage
            - .25 * frame.price_history_distance.fillna(0)).to_numpy()


def fit_model(frame, seed=42, negative_limit=350000):
    if negative_limit<1:
        raise ValueError("Лимит отрицательных примеров должен быть положительным")
    if not frame.target.isin([0, 1, 3]).all():
        raise ValueError("Метки должны быть 0, 1, 3")
    positive = np.flatnonzero(frame.target.gt(0).to_numpy())
    negative = np.flatnonzero(frame.target.eq(0).to_numpy())
    if not len(positive) or not frame.target.eq(3).any() or not len(negative):
        raise ValueError("Для обучения нужны контакты, положительные и отрицательные исходы")
    rng = np.random.default_rng(seed)
    picked = rng.choice(negative, min(negative_limit, len(negative)), replace=False)
    idx = np.r_[positive, picked]
    rng.shuffle(idx)
    sample = frame.iloc[idx]
    weights = np.where(sample.target.eq(0), len(negative) / len(picked), 1.)
    categories = sorted(frame.category.dropna().unique())
    x, names = design(sample, categories)
    bundle = dict(format_version=1, algorithm="two_logistic_regressions", categories=[float(c) for c in categories],
                  feature_names=names, heads={}, score_formula="P(target>0) + 2*P(target=3)",
                  fit=dict(seed=seed, all_train_rows=len(frame), sample_rows=len(sample),
                           kept_all_action_rows=len(positive), sampled_zero_rows=len(picked),
                           zero_inclusion_probability=len(picked)/len(negative), C=.3,
                           max_iter=220, tol=2e-5, sklearn_version=sklearn.__version__))
    for head in ["any_action", "contact"]:
        y = sample.target.gt(0) if head == "any_action" else sample.target.eq(3)
        print("Обучаем формулу:", "любое действие" if head == "any_action" else "контакт", flush=True)
        model = LogisticRegression(C=.3, solver="lbfgs", max_iter=220, tol=2e-5)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, message="'C' was deprecated.*")
            model.fit(x, y, sample_weight=weights)
        if model.n_iter_[0] >= 220:
            raise RuntimeError(f"Формула {head} не сошлась за 220 итераций; результат не сохраняем")
        bundle["heads"][head] = dict(coefficients=model.coef_[0].tolist(),
                                      intercept=float(model.intercept_[0]), iterations=int(model.n_iter_[0]))
    return bundle


def validate_bundle(bundle):
    if bundle.get("format_version") != 1 or bundle.get("algorithm") != "two_logistic_regressions":
        raise ValueError("Неизвестный формат модели")
    if set(bundle.get("heads",{}))!={"any_action","contact"}:
        raise ValueError("Нужны ровно две формулы: действие и контакт")
    for head in ["any_action", "contact"]:
        values=bundle["heads"][head]
        if len(values["coefficients"]) != len(bundle["feature_names"]):
            raise ValueError("Число коэффициентов не соответствует признакам")
        if not np.isfinite(values["coefficients"]).all() or not np.isfinite(values["intercept"]):
            raise ValueError("Неконечные коэффициенты")


def predict_probabilities(bundle, frame):
    validate_bundle(bundle)
    x, names = design(frame, bundle["categories"])
    if names != bundle["feature_names"]:
        raise ValueError("Порядок признаков отличается от сохранённой модели")
    p = {head: expit(np.asarray(x @ np.asarray(values["coefficients"])).ravel() + values["intercept"])
         for head, values in bundle["heads"].items()}
    return p


def predict_score(bundle, frame):
    p = predict_probabilities(bundle, frame)
    return p["any_action"] + 2*p["contact"]


def align_submission(test, sample_path, score):
    score=np.asarray(score,dtype=float)
    if len(score)!=len(test) or not np.isfinite(score).all():
        raise ValueError("Для каждой тестовой пары нужен один конечный score")
    sample=pd.read_csv(sample_path,usecols=KEYS,dtype="string",keep_default_na=False)
    if len(sample)!=len(test) or sample[KEYS].isna().any().any() or sample[KEYS].eq("").any().any() or sample.duplicated(KEYS).any():
        raise ValueError("Некорректные пары в шаблоне")
    result=sample.merge(test[KEYS].assign(score=score),on=KEYS,how="left",sort=False,validate="one_to_one")
    if result.score.isna().any():
        raise ValueError("В шаблоне есть пары, отсутствующие в test")
    return result
