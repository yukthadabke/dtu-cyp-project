#!/usr/bin/env python3
"""Validation (default) or test results for every run of one task, any model.

Usage: python3 show_all.py [regression|classification] [--test]
"""
import json
import glob
import sys

task, which = 'regression', 'validation'
for a in sys.argv[1:]:
    if a == '--test':
        which = 'test'
    elif not a.startswith('-'):
        task = a

cols = (['CYP1A2', 'CYP2C9', 'CYP2D6', 'CYP3A4'] if task == 'regression'
        else ['CYP2D6', 'CYP3A4'])
key = 'ST-RAE' if task == 'regression' else 'MCC'
macro = 'macro_' + key

LABEL = {
    'atom_jepa': lambda m: f"{m.get('conformer_sampling', '?')}/{m.get('eval_conformers', '?')}",
    'chemberta': lambda m: (m.get('checkpoint','?').split('-')[-1] + '/' + ('frozen' if m.get('freeze_encoder') else 'ft'))
                           + f"/{m.get('pooling', '?')}/lr{m.get('encoder_lr', '?')}",
}

print(f"[{which}] {task}")
print(f"{'model':11s} {'config':24s} {'seed':>5s} {'ep':>3s} {macro:>9s} "
      + ' '.join(f'{c:>9s}' for c in cols))

for d in sorted(glob.glob(f'runs/{task}/*/*/')):
    try:
        cfg = json.load(open(d + 'config.json'))
        met = json.load(open(d + f'{which}_metrics.json'))
    except (FileNotFoundError, json.JSONDecodeError):
        continue
    mcfg = cfg.get('model', {})
    name = mcfg.get('name') or d.split('/')[2]
    label = LABEL.get(name, lambda m: '-')(mcfg)
    seed = str(cfg.get('seed', '?'))
    epochs = str(cfg.get('train', {}).get('epochs', '?'))
    per = {k.split('_')[0]: v for k, v in met.items() if isinstance(v, dict)}
    cells = [f"{per[c][key]:9.4f}" if isinstance(per.get(c, {}).get(key), float)
             else f"{'-':>9s}" for c in cols]
    m = met.get(macro)
    m = f"{m:9.4f}" if isinstance(m, float) else f"{'-':>9s}"
    print(f"{name:11s} {label:24s} {seed:>5s} {epochs:>3s} {m} " + ' '.join(cells))
