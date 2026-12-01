#!/usr/bin/env python3
"""Per-config seeds, values, means and split hashes, for validation and test."""
import json, glob, hashlib, statistics, collections

def label(mc, name):
    if name == 'atom_jepa':
        return f"{mc.get('conformer_sampling','?')}/{mc.get('eval_conformers','?')}"
    if name == 'chemberta':
        return (mc.get('checkpoint', '?').split('-')[-1] + '/'
                + ('frozen' if mc.get('freeze_encoder') else 'ft') + '/'
                + str(mc.get('pooling')) + '/e' + str(mc.get('encoder_lr')))
    return '-'

for task, key in [('regression', 'macro_ST-RAE'), ('classification', 'macro_MCC')]:
    groups, hashes = collections.defaultdict(list), set()
    for d in sorted(glob.glob(f'runs/{task}/*/*/')):
        try:
            c = json.load(open(d + 'config.json'))
        except Exception:
            continue
        if c.get('train', {}).get('epochs') != 20:
            continue
        name = c.get('model', {}).get('name') or d.split('/')[2]
        row = {'dir': d, 'seed': c.get('seed')}
        for which in ('validation', 'test'):
            try:
                row[which] = json.load(open(d + f'{which}_metrics.json')).get(key)
            except Exception:
                row[which] = None
        try:
            hashes.add(hashlib.md5(open(d + 'split.csv', 'rb').read()).hexdigest())
        except Exception:
            pass
        groups[(name, label(c.get('model', {}), name))].append(row)

    print(f"\n===== {task} ({key}) =====")
    for (name, lab), rows in sorted(groups.items()):
        rows.sort(key=lambda r: (r['seed'] is None, r['seed']))
        print(f"\n{name}  {lab}   n={len(rows)}  seeds={[r['seed'] for r in rows]}")
        for r in rows:
            v = f"{r['validation']:.4f}" if isinstance(r['validation'], float) else '-'
            t = f"{r['test']:.4f}" if isinstance(r['test'], float) else '-'
            print(f"    seed {str(r['seed']):>3}   val {v}   test {t}   {r['dir']}")
        for which in ('validation', 'test'):
            vals = [r[which] for r in rows if isinstance(r[which], float)]
            if len(vals) > 1:
                print(f"    {which:10s} mean {statistics.mean(vals):.4f}  sd {statistics.stdev(vals):.4f}")
    print(f"\n  distinct split.csv hashes in {task}: {len(hashes)}")
