"""Check local Windows FishCBIR directories before optimization; read-only."""
from __future__ import annotations
import csv
import importlib.util
from pathlib import Path
import sqlite3


def main():
    root=Path.cwd()
    print('Working directory:',root)
    required={
        'Feature source':root/'fishcbir/features.py',
        'Original gallery database':root/'data/fish.db',
        '25-variant SQLite database':root/'outputs/step3_tuning/tuning_features.db',
        'Step 3 parameter definitions':root/'step3_tuning.py',
        'Step 3 evaluation module':root/'step3_tuning_evaluate.py',
        'Original images ZIP':root/'../images.zip',
    }
    success=True
    for label,p in required.items():
        good=p.is_file();success=success and good
        print(f'{"OK" if good else "MISSING":<8} {label}: {p}')
    a=root/'outputs/human_ratings.csv'
    if a.is_file():
        with a.open(encoding='utf-8-sig',newline='') as f:ratings=list(csv.DictReader(f))
        queries={r.get('query_key') for r in ratings if r.get('query_key')}
        print(f'OK       Human score records: {len(ratings)} across {len(queries)} queries')
    else:
        print('OPTIONAL/MISSING Human scores: outputs/human_ratings.csv (required for HUMAN arm only)')
    if required['25-variant SQLite database'].is_file():
        try:
            with sqlite3.connect(f'file:{(root/"outputs/step3_tuning/tuning_features.db").resolve()}?mode=ro',uri=True) as c:
                n=c.execute('SELECT COUNT(*) FROM vectors').fetchone()[0]
                variants=c.execute('SELECT COUNT(*) FROM variants').fetchone()[0]
            print(f'Experimental vectors: {n}; variant definitions: {variants}')
            if n<25000 or variants!=25:
                print('WARNING: Expected 25 variants and 25,000 vectors; run step3_tuning.py status')
        except Exception as exc:
            success=False;print('Database read ERROR:',exc)
    print('Optuna installed:',bool(importlib.util.find_spec('optuna')),
          '(use --trials 0 without Optuna)')
    print('Overall required paths:', 'OK' if success else 'NOT READY')
    if not success:raise SystemExit(1)

if __name__=='__main__':main()
