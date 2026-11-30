r"""FishCBIR: compare two equal-family-weight configurations on existing judged pools.

Place next to step3_tuning.py and step3_tuning_evaluate.py in fish_step3.
Run: ..\.venv\Scripts\python.exe .\step3_compare_671_vs_883.py

This is exploratory evaluation, not a full-gallery or external-query test.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np

from step3_tuning import ALL, FAMILIES
from step3_tuning_evaluate import (
    load_judgments, read_queries_manifest, prepare_context,
    score_blended, query_metrics, summary,
)

BASELINE = {
    'glcm': 'glcm_L32_d12',
    'lbp': 'lbp_P8_R1',
    'geometry': 'geometry_default',
    'contour': 'contour_N64',
    'fourier': 'fourier_K16',
    'hsv': 'hsv_12x4x4',
    'moments': 'moments_default',
    'spatial': 'spatial_3x2_8x3x2',
}
CANDIDATE = {
    'glcm': 'glcm_L32_d123',
    'lbp': 'lbp_P8_R1',
    'geometry': 'geometry_default',
    'contour': 'contour_N64',
    'fourier': 'fourier_K16',
    'hsv': 'hsv_12x6x4',
    'moments': 'moments_default',
    'spatial': 'spatial_4x2_8x3x2',
}


def dimension(selected):
    assert set(selected) == set(FAMILIES)
    assert all(ALL[name].family == fam for fam, name in selected.items())
    return sum(ALL[name].dim for name in selected.values())


def compare(args):
    ratings, pairwise = load_judgments(args.ratings, args.pairwise)
    manifest = read_queries_manifest(args.manifest)
    context = prepare_context(args.db, args.study_db, ratings, pairwise, manifest)
    weights = {fam: 1.0 / len(FAMILIES) for fam in FAMILIES}
    rows = []
    for key, item in sorted(context.items()):
        m0 = query_metrics(item, score_blended(item, BASELINE, weights))
        m1 = query_metrics(item, score_blended(item, CANDIDATE, weights))
        row = {
            'query_key': key,
            'judged_candidates': m0['rated_candidates'],
            'ndcg_671': m0['ndcg'], 'ndcg_883': m1['ndcg'],
            'delta_ndcg': None if m0['ndcg'] is None or m1['ndcg'] is None else m1['ndcg'] - m0['ndcg'],
            'precision_671': m0['p5'], 'precision_883': m1['p5'],
            'human_mean_671': m0['mean5'], 'human_mean_883': m1['mean5'],
            'pairwise_671': m0['pairwise'], 'pairwise_883': m1['pairwise'],
            'decisive_pairs': m0['decisive_pairs'],
        }
        rows.append(row)
    if not rows:
        raise RuntimeError('No judged queries were found.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print('=== BASELINE 671 vs CANDIDATE 883 ===')
    print(f'Queries: {len(rows)} | gallery queries: {sum(r["query_key"].startswith("gallery:") for r in rows)}'
          f' | external queries: {sum(r["query_key"].startswith("external:") for r in rows)}')
    print(f'Judged candidate pairs: {sum(r["judged_candidates"] for r in rows)}')
    print('Distance aggregation: 8 calibrated feature-group distances with equal weights (1/8).')
    for name, selected in [('Baseline', BASELINE), ('Candidate', CANDIDATE)]:
        print(f'{name}: {dimension(selected)} dimensions | ' + ', '.join(selected.values()))

    for label, suffix in [('Baseline 671','671'), ('Candidate 883','883')]:
        def avg(prefix):
            values = [r[f'{prefix}_{suffix}'] for r in rows if r[f'{prefix}_{suffix}'] is not None]
            return f'{np.mean(values):.6f}' if values else 'N/A'
        print(f'{label}: NDCG@5_pool={avg("ndcg")} | Precision@5_pool={avg("precision")}'
              f' | HumanMean@5_pool={avg("human_mean")} | Pairwise={avg("pairwise")}')

    delta = [float(r['delta_ndcg']) for r in rows if r['delta_ndcg'] is not None]
    if delta:
        d = np.asarray(delta)
        print(f'Candidate - Baseline NDCG mean: {np.mean(d):+.6f}')
        print(f'Per-query results: improved={np.sum(d > 1e-9)}, unchanged={np.sum(np.abs(d) <= 1e-9)}, worsened={np.sum(d < -1e-9)}')
        if len(d) >= 3:
            rng = np.random.default_rng(2026)
            boots = np.mean(rng.choice(d, size=(5000, len(d)), replace=True), axis=1)
            lo, hi = np.quantile(boots, [0.025,0.975])
            print(f'Exploratory query-bootstrap 95% CI for mean delta: [{lo:+.6f}, {hi:+.6f}]')
    print('Saved:', args.output)
    print('CAUTION: judged-pool only; with gallery-as-query, results are NOT an independent external-query evaluation.')
    print('The pairwise votes may cover only one query. Do not select a final model from this test alone.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', type=Path, default=Path('data/fish.db'))
    p.add_argument('--study-db', type=Path, default=Path('outputs/step3_tuning/tuning_features.db'))
    p.add_argument('--ratings', type=Path, default=Path('outputs/human_ratings.csv'))
    p.add_argument('--pairwise', type=Path, default=Path('outputs/pairwise_preferences.csv'))
    p.add_argument('--manifest', type=Path, default=Path('outputs/external_queries.csv'))
    p.add_argument('--output', type=Path, default=Path('outputs/step3_tuning/compare_671_vs_883.csv'))
    compare(p.parse_args())


if __name__ == '__main__':
    main()
