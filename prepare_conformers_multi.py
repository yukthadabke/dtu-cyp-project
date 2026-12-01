#!/usr/bin/env python3
"""K conformers per molecule into new folder by reusing existing splits"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import numpy as np
from atom_jepa.conformers import smiles_to_samples

def conformers(job):
    key, smiles, folder, seed, k = job
    path = Path(folder) / f'{key}.npz'
    if path.exists():
        return key, -1, ''
    try:
        samples = smiles_to_samples(smiles, num_conformers=k, seed=seed, mmff_max_iters=500)
        pos = np.stack([s['node_coordinates'].numpy() for s in samples])
        np.savez_compressed(path, z=samples[0]['atomic_numbers'].numpy(), pos=pos) 
        return key, len(samples), '' 
    except Exception as exc:
        return key, 0, str(exc)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--folder', default='conformers10')
    p.add_argument('--num-conformers', type=int, default=10)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, help='Smoke test: only first N molecules')
    args = p.parse_args()
    
    frames = [pd.read_csv(args.data / task / f'{split}.csv')
            for task in ('regression', 'classification')
            for split in ('train', 'val', 'test')]
    frame = pd.concat(frames)[['key', 'SMILES']].drop_duplicates('key')
    if args.limit:
        frame = frame.head(args.limit)
    print(f'{len(frame)} molecules to do', flush=True)

    folder = args.data / args.folder
    folder.mkdir(parents=True, exist_ok=True)
    work = [(r.key, r.SMILES, str(folder), args.seed, args.num_conformers)
            for r in frame.itertuples()]
    
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(conformers, work), 1):
            results.append(result)
            if i % 100 == 0:
                print(f'{i}/{len(work)}', flush=True)

    report = pd.DataFrame(results, columns=['key', 'n_conformers', 'error'])
    report.to_csv(args.data / f'{args.folder}_report.csv', index=False)
    print('\n conformers per molecule:')
    print(report.n_conformers.value_counts().sort_index())
    bad = report[report.error != '']
    print(f'\n{len(bad)} failures')
    if len(bad):
        print(bad.error.value_counts().head())

if __name__ == '__main__':
    main()
