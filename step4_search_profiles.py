"""FishCBIR: compare the audited 587, 671 and optional 259-dimensional profiles.

Uses the ORIGINAL baseline step-3 fish.db descriptors and step4_baseline.py's
identical distance functions and gallery-median calibration. Does NOT modify DBs.

Run from D:\\FISHCBIR\\fish_step3:
    ..\\.venv\\Scripts\\python.exe .\\step4_search_profiles.py --query-id 0334 --zip ..\\images.zip
    ..\\.venv\\Scripts\\python.exe .\\step4_search_profiles.py --query-image ..\\query_images\\fish01.png --zip ..\\images.zip --modes all
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np

from fishcbir.features import FeatureParameters
from step4_baseline import (FAMILIES, calibration, distances, load_gallery,
                            make_collage, prepare_query_image)

# All three selected models consist of ORIGINAL step-3 feature variants.
# Different feature variants from step3_tuning require a separate query extractor.
DEFAULT_VARIANTS = {
    'glcm': 'glcm_L32_d12',
    'lbp': 'lbp_P8_R1',
    'geometry': 'geometry_default',
    'contour': 'contour_N64',
    'fourier': 'fourier_K16',
    'hsv': 'hsv_12x4x4',
    'moments': 'moments_default',
    'spatial': 'spatial_3x2_8x3x2',
}
MODE_CHOICES = ('both', 'all', 'visual_587', 'indices_671', 'robust_259')


def read_profiles(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Profile file missing: {path}')
    obj = json.loads(path.read_text(encoding='utf-8'))
    profiles = obj['profiles']
    expected = {'visual_587': 587, 'indices_671': 671, 'robust_259': 259}
    if set(profiles) != set(expected):
        raise ValueError(f'Expected profiles {sorted(expected)}, got {sorted(profiles)}')
    dims_by_family = FeatureParameters().dimensions()
    for name, p in profiles.items():
        variants = p['variants']; weights = p['weights']
        if not variants or set(variants) != set(weights):
            raise ValueError(f'{name}: variants/weights keys are inconsistent')
        if not set(variants).issubset(FAMILIES):
            raise ValueError(f'{name}: unknown feature family')
        for family, variant in variants.items():
            if variant != DEFAULT_VARIANTS[family]:
                raise ValueError(f'{name}: {family} uses {variant}; this loader only supports the original step-3 variants')
        if any(not np.isfinite(float(x)) or float(x) <= 0 for x in weights.values()):
            raise ValueError(f'{name}: weights must be positive and finite')
        if abs(sum(float(x) for x in weights.values()) - 1.0) > 1e-6:
            raise ValueError(f'{name}: weights must sum to 1')
        dim = sum(dims_by_family[f] for f in variants)
        if int(p['dimensions']) != dim or expected[name] != dim:
            raise ValueError(f'{name}: dimension mismatch: declared {p["dimensions"]}, calculated {dim}')
    return profiles


def fetch_query(query_id, query_image, ids, members, sha_to_ids, matrices, archive):
    idx_map = {image_id: k for k, image_id in enumerate(ids)}
    if query_id is not None:
        if query_id not in idx_map:
            raise ValueError(f'Query ID {query_id!r} not in gallery')
        k = idx_map[query_id]
        query = {f: X[k] for f, X in matrices.items()}
        with zipfile.ZipFile(archive) as z:
            b = z.read(members[query_id])
        bgr = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f'Unable to decode indexed query {query_id}')
        return query, bgr, {query_id}, f'gallery:{query_id}', query_id
    query, bgr, sha = prepare_query_image(query_image)
    # Only byte-identical gallery images are auto-excluded. Transformed copies
    # need manual checking, and are not independent external queries.
    excluded = set(sha_to_ids.get(sha, ()))
    suffix = re.sub(r'[^a-zA-Z0-9_-]+', '_', query_image.stem)[:60] or 'external'
    return query, bgr, excluded, str(query_image.resolve()), suffix


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        if not rows:
            return
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def combine_panels(paths, labels, output: Path):
    """Stack existing 3x2 montages with a text header for each profile."""
    tiles = []
    for path, label in zip(paths, labels):
        panel = cv2.imread(str(path))
        if panel is None:
            raise RuntimeError(f'Could not open saved panel: {path}')
        title_bar = np.full((48, panel.shape[1], 3), 235, dtype=np.uint8)
        cv2.putText(title_bar, label, (18, 33), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (20, 20, 20), 2, cv2.LINE_AA)
        tiles.extend([title_bar, panel])
    combined = np.vstack(tiles)
    if not cv2.imwrite(str(output), combined):
        raise OSError(f'Cannot save combined panel: {output}')


def run(args):
    profiles = read_profiles(args.profiles)
    mode_names = (['visual_587', 'indices_671'] if args.modes == 'both' else
                  list(profiles) if args.modes == 'all' else [args.modes])
    if not args.zip.is_file():
        raise FileNotFoundError(f'Original image ZIP not found: {args.zip}')
    ids, members, sha_to_ids, matrices = load_gallery(args.db)
    query, query_bgr, excluded, origin, suffix = fetch_query(
        args.query_id, args.query_image, ids, members, sha_to_ids, matrices, args.zip)
    if args.query_id:
        print('NOTE: Gallery-as-query smoke test; query image excluded, not independent evaluation.')
    elif excluded:
        print(f'WARNING: Exact duplicate query inside gallery, excluding {sorted(excluded)}')
    print('Calibrating gallery distances (same gallery median protocol as step4_baseline.py)...', flush=True)
    stds, scales = calibration(matrices)
    normalized = {f: distances(query[f], matrices[f], f, stds[f])/scales[f] for f in FAMILIES}
    id_to_ix = {v: k for k, v in enumerate(ids)}
    all_rows = []
    per_mode = {}
    collages = []
    args.out.mkdir(parents=True, exist_ok=True)

    for name in mode_names:
        model = profiles[name]
        weights = model['weights']
        total = np.zeros(len(ids), dtype=np.float64)
        for family, w in weights.items():
            total += float(w) * normalized[family]
        for image_id in excluded:
            total[id_to_ix[image_id]] = np.inf
        order = np.argsort(total, kind='stable')[:args.top]
        records = []
        for rank, k in enumerate(order, 1):
            if not np.isfinite(total[k]):
                raise RuntimeError(f'{name}: not enough valid results')
            item = {'profile': name, 'dimensions': model['dimensions'],
                    'rank': rank, 'image_id': ids[k], 'distance_total': float(total[k])}
            item.update({f'distance_{fam}': float(normalized[fam][k]) for fam in FAMILIES})
            records.append(item)
            all_rows.append(item)
        per_mode[name] = records
        write_csv(args.out/f'{suffix}_{name}_top{args.top}.csv', records)
        if args.top == 5:
            png = args.out/f'{suffix}_{name}_top5.png'
            # Existing baseline montage supports exactly 5 results.
            make_collage(query_bgr, records, args.zip, members, png, name)
            collages.append(png)
        print(f'\n[{name}] {model["dimensions"]} dimensions | weights={weights}')
        for rec in records:
            print(f' {rec["rank"]}. {rec["image_id"]}  D={rec["distance_total"]:.5f}')
    write_csv(args.out/f'{suffix}_profiles_top{args.top}_combined.csv', all_rows)
    if len(collages) > 1:
        combined_png = args.out/f'{suffix}_profiles_side_by_side.png'
        combine_panels(collages, mode_names, combined_png)
        print(f'\nSide-by-side image: {combined_png}')

    ids_by_mode = {mode: [r['image_id'] for r in rows] for mode, rows in per_mode.items()}
    overlap = {}
    for i, mode_a in enumerate(mode_names):
        for mode_b in mode_names[i+1:]:
            overlap[f'{mode_a}__{mode_b}'] = len(set(ids_by_mode[mode_a]) & set(ids_by_mode[mode_b]))
    report = {
        'query_source': origin,
        'exclusions': sorted(excluded),
        'profiles': {n: {'variants': profiles[n]['variants'], 'weights': profiles[n]['weights'],
                         'dimensions': profiles[n]['dimensions'], 'top_ids': ids_by_mode[n]}
                     for n in mode_names},
        'top_k': args.top,
        'top_k_overlap_counts': overlap,
        'calibration_scales': scales,
        'notes': [
            'Distances are gallery-calibrated weighted sums. Lower is closer WITHIN a mode.',
            'Distances from DIFFERENT profiles are not directly comparable.',
            'The 587-dim mode is exploratory and based on one human annotator.',
            'The 671-dim mode is a proxy-index baseline; not an objective truth of visual similarity.',
            'The 259-dim mode evaluates transformed-image robustness, not different-fish resemblance.',
        ],
    }
    json_path = args.out/f'{suffix}_profile_comparison.json'
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nSaved CSV: {args.out/f"{suffix}_profiles_top{args.top}_combined.csv"}')
    print(f'Saved JSON: {json_path}')


def main():
    p = argparse.ArgumentParser(description='Compare selected FishCBIR retrieval profiles')
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument('--query-id', help='Gallery image ID, e.g. 0334 (self excluded)')
    q.add_argument('--query-image', type=Path, help='Path to a new fish image')
    p.add_argument('--modes', choices=MODE_CHOICES, default='both')
    p.add_argument('--top', type=int, default=5, help='Results per profile (default: 5)')
    p.add_argument('--db', type=Path, default=Path('data/fish.db'))
    p.add_argument('--zip', type=Path, default=Path('../images.zip'))
    p.add_argument('--profiles', type=Path, default=Path(__file__).resolve().parent/'profiles_step4.json')
    p.add_argument('--out', type=Path, default=Path('outputs/step4_profiles'))
    args = p.parse_args()
    if not 1 <= args.top <= 20:
        p.error('--top must be between 1 and 20')
    try:
        run(args)
    except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
        p.exit(2, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
