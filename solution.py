"""Train or run the two-model ad ranking solution."""
import argparse
import base64
import json
import zlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from boost_features import fit_corpus, corpus_features, model_features, prepare_local
from boost_ranker import group_sizes, linear_batch, params, training_spec
from linear_data import KEYS, sha256_file
from linear_ranker import align_submission, fit_model
from verify_linear_submission import canonical_keys, decode, fingerprint, top_indices

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
DATA = ROOT / 'data'
OUTPUT = ROOT / 'generated'
SPEC = {'soft31': ('cross_entropy', 247), 'xe31': ('rank_xendcg', 161)}


def source_hashes():
    return {f'{part}_sha256': sha256_file(DATA / f'{part}.csv.gz') for part in ('train', 'test')}


def matrix(frame, corpus, linear, schema=None):
    features = model_features(frame, corpus_features(frame, corpus)).copy()
    features['linear_log_gain'] = np.log(np.clip(linear_batch(linear, frame), 1e-8, None)).astype('float32')
    categories = schema['categories'] if schema else sorted(frame.category.unique())
    if schema:
        features = features[schema['feature_columns']]
    features['category'] = pd.Categorical(features.category, categories=categories)
    return features


def train_models(train, corpus, directory, hashes):
    directory.mkdir(parents=True, exist_ok=True)
    linear = fit_model(train, negative_limit=len(train))
    x = matrix(train, corpus, linear)
    schema = dict(feature_columns=list(x.columns), categories=[float(c) for c in x.category.cat.categories], **hashes)
    for name, (objective, rounds) in SPEC.items():
        config = dict(objective=objective)
        mask, target, weights = training_spec(config, train)
        subset = train.loc[mask]
        runs = subset.search_id.ne(subset.search_id.shift()).fillna(True).sum()
        if runs != subset.search_id.nunique():
            raise ValueError('Training rows must be grouped by search_id')
        p = params(config)
        p.update(num_leaves=31, lambda_l2=20., min_data_in_leaf=150)
        if objective == 'rank_xendcg':
            p['label_gain'] = [0, 1, 3]
        dataset = lgb.Dataset(x.loc[mask], label=target, weight=weights, group=group_sizes(subset))
        lgb.train(p, dataset, num_boost_round=rounds).save_model(str(directory / f'{name}.txt'))
    (directory / 'linear.json').write_text(json.dumps(linear, indent=2))
    (directory / 'schema.json').write_text(json.dumps(schema, indent=2))


def normalized_scores(frame, scores):
    scores = pd.Series(scores)
    groups = scores.groupby(frame.search_id.reset_index(drop=True), sort=False)
    low = groups.transform('min')
    span = groups.transform('max') - low
    return ((scores - low) / span.replace(0, np.nan)).fillna(0).to_numpy()


def pack(scores, destination):
    canonical, sizes = canonical_keys(scores[KEYS])
    fp = fingerprint(canonical)
    index_type = 'u1' if sizes.max() <= 256 else '<u2' if sizes.max() <= 65536 else '<u4'
    indices = top_indices(canonical, scores).astype(index_type)
    encoded = base64.b64encode(zlib.compress(indices.tobytes(), level=9)).decode('ascii')
    destination.write_text(f'BOOTCAMP-TOP10-1\n{fp}\n{encoded}\n', encoding='ascii')
    readback, _ = decode(destination, fp, sizes)
    if not np.array_equal(readback, indices):
        raise ValueError('Packed output failed round-trip verification')


def predict(test, corpus, model_dir, output_dir):
    schema = json.loads((model_dir / 'schema.json').read_text())
    linear = json.loads((model_dir / 'linear.json').read_text())
    x = matrix(test, corpus, linear, schema)
    predictions = []
    for name in SPEC:
        model = lgb.Booster(model_file=str(model_dir / f'{name}.txt'))
        raw = model.predict(x, num_threads=6)
        if not np.isfinite(raw).all():
            raise ValueError(f'Nonfinite predictions: {name}')
        predictions.append(normalized_scores(test, raw))
    score = .5 * predictions[0] + .5 * predictions[1]
    submission = align_submission(test, DATA / 'sample_submission.csv', score)
    output_dir.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_dir / 'submission.csv', index=False)
    csv = pd.read_csv(output_dir / 'submission.csv', dtype={key:'string' for key in KEYS}, float_precision='round_trip')
    pack(csv, output_dir / 'submission-top10.txt')
    return len(csv), sha256_file(output_dir / 'submission-top10.txt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', help='Retrain both models into generated/models first.')
    args = parser.parse_args()
    hashes = source_hashes()
    if not args.train:
        schema = json.loads((MODELS / 'schema.json').read_text())
        if any(schema[key] != value for key, value in hashes.items()):
            parser.error('Input data differ from the dataset used by the published model. Use --train.')
    train = prepare_local('train')
    corpus = fit_corpus(train)
    models = OUTPUT / 'models' if args.train else MODELS
    if args.train:
        train_models(train, corpus, models, hashes)
    del train
    count, digest = predict(prepare_local('test'), corpus, models, OUTPUT)
    print(f'Checked {count:,} pairs; {OUTPUT / "submission-top10.txt"}\nSHA-256: {digest}')


if __name__ == '__main__':
    main()
