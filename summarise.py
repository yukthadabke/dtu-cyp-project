#!/usr/bin/env python3
"""Mean +/- std of the macro metric across seeds, grouped by model and config.

Usage: python3 summarise.py [regression|classification] [--test]
"""
import json
import glob
import statistics
import sys

task, which = 'regression', 'validation'
for a in sys.argv[1:]:
    if a == '--test':
        which = 'test'
    elif not a.startswith('-'):
        task = a

macro = 'macro_' + ('ST-RAE' if task == 'regression' else 'MCC')

LABEL = {
    'atom_jepa': lambda m: f"{m.get('conformer_sampling', '?')}/{m.get('eval_conformers', '?')}",
    'chemberta': lambda m: (m.get('checkpoint', '?').split('-')[-1]
                            + ('/frozen' if m.get('freeze_encoder') else '/ft')
                            + f"/{m.get('pooling', '?')}"
                            + f"/e{m.get('encoder_lr', '?')}r{m.get('readout_lr', '?')}"),
}

groups = {}
for d in sorted(glob.glob(f'runs/{task}/*/*/')):
    try:
        cfg = json.load(open(d + 'config.json'))
        met = json.load(open(d + f'{which}_metrics.json'))
    except (FileNotFoundError, json.JSONDecodeError):
        continue
    if cfg.get('train', {}).get('epochs') != 20:
        continue
    mcfg = cfg.get('model', {})
    name = mcfg.get('name') or d.split('/')[2]
    value = met.get(macro)
    if isinstance(value, float):
        groups.setdefault((name, LABEL.get(name, lambda m: '-')(mcfg)), []).append(value)

best = min if task == 'regression' else max
print(f"[{which}] {task} — {macro}, mean over seeds")
print(f"{'model':11s} {'config':34s} {'n':>2s} {'mean':>8s} {'std':>7s} {'best':>8s}")
for (name, label), vals in sorted(groups.items(), key=lambda kv: best(kv[1]), reverse=(task != "regression")):
    sd = statistics.stdev(vals) if len(vals) > 1 else float('nan')
    print(f"{name:11s} {label:34s} {len(vals):>2d} "
          f"{statistics.mean(vals):8.4f} {sd:7.4f} {best(vals):8.4f}")
