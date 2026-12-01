#!/usr/bin/env python3
"""Per-enzyme test results for every Atom-JEPA run of one task."""
import json
import glob
import sys

task = sys.argv[1] if len(sys.argv) > 1 else 'regression'
cols = (['CYP1A2', 'CYP2C9', 'CYP2D6', 'CYP3A4'] if task == 'regression'
        else ['CYP2D6', 'CYP3A4'])
key = 'ST-RAE' if task == 'regression' else 'MCC'
macro = 'macro_' + key

print(f"{'run':12s} {'seed':>5s} {'ep':>3s} {macro:>9s} " + ' '.join(f'{c:>9s}' for c in cols))

for d in sorted(glob.glob(f'runs/{task}/atom_jepa/*/')):
    try:
        cfg = json.load(open(d + 'config.json'))
        met = json.load(open(d + 'test_metrics.json'))
    except (FileNotFoundError, json.JSONDecodeError):
        continue
    model = cfg.get('model', {})
    label = f"{model.get('conformer_sampling', '?')}/{model.get('eval_conformers', '?')}"
    epochs = str(cfg.get('train', {}).get('epochs', '?'))
    seed = str(cfg.get('seed', '?'))
    per = {k.split('_')[0]: v for k, v in met.items() if isinstance(v, dict)}
    cells = [f"{per[c][key]:9.4f}" if isinstance(per.get(c, {}).get(key), float)
             else f"{'-':>9s}" for c in cols]
    m = met.get(macro)
    m = f"{m:9.4f}" if isinstance(m, float) else f"{'-':>9s}"
    print(f"{label:12s} {seed:>5s} {epochs:>3s} {m} " + ' '.join(cells))
    