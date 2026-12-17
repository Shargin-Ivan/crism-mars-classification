"""Recompute the Holden tables from the archived predictions without PyTorch."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rows(filename):
    with (HERE / filename).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def scores(row, **values):
    for name, actual in values.items():
        expected = float(row[name])
        check(np.isclose(expected, actual, atol=1e-10, rtol=0),
              f"{name}: table={expected}, recomputed={actual} ({row})")


def f1(labels, output, mineral):
    positives = labels == mineral
    predicted = output == mineral
    return 2 * (positives & predicted).sum() / (positives.sum() + predicted.sum())


def transitions(labels, before, after, mask):
    a = (labels == before)[mask]
    b = (labels == after)[mask]
    return dict(n=a.size, correct_before=a.sum(), correct_after=b.sum(),
                both_correct=(a & b).sum(), both_wrong=(~a & ~b).sum(),
                fixed=(~a & b).sum(), spoiled=(a & ~b).sum(), net=b.sum() - a.sum())


def verify():
    for line in (HERE / 'SHA256SUMS').read_text('utf8').splitlines():
        digest, name = line.split('  ', 1)
        check(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    axis = rows('spectral_axis.csv')
    keep = [i for i, record in enumerate(axis) if record['detector'] == 'L'
            and 3600 <= float(record['wavelength_nm']) < 3900]
    check(len(axis) == 440 and len(keep) == 41 and
          keep == [int(r['channel_index']) for r in axis if int(r['preserve'])], 'band mask')
    runs = json.loads((HERE / 'provenance.json').read_text('utf8'))
    reference = None
    for epoch in ('25', '50'):
        def table(name, count):
            result = [r for r in rows(name + '.csv') if r['epochs_per_stage'] == epoch]
            check(len(result) == count, name)
            return result

        with np.load(HERE / f'epochs{epoch}.npz', allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        mask, gt = a['gt_evaluation_mask'], a['gt_labels']
        check(mask.shape == gt.shape == (418, 595) and mask.dtype == bool and
              mask.sum() == 20090 and a['valid_pixels'][mask].all(), 'evaluation mask')
        if reference is not None:
            check(np.array_equal(gt, reference[0]) and np.array_equal(mask, reference[1]), 'GT changed')
        reference = gt, mask
        labels = gt[mask]
        ids = np.unique(labels)
        check(len(ids) == 6 and runs[epoch]['lwnet_border_policy'] == 'reflect', 'classes or border')
        values = {}
        for r in table('metrics', 6):
            key = r['branch'].split('_')[0] + '_' + r['policy']
            predicted = a[key + '_class_map']
            valid = a[key + '_prediction_valid_mask']
            check(predicted.shape == gt.shape and np.array_equal(predicted >= 0, valid)
                  and np.array_equal(a[key + '_rejection_reason'] == 0, valid), key)
            output = predicted[mask]
            values[key] = output
            scores(r, n=labels.size, correct=(labels == output).sum(), rejected=(output < 0).sum(),
                   coverage=(output >= 0).mean(), oa=(labels == output).mean(),
                   macro_f1=np.mean([f1(labels, output, k) for k in ids]))
            print(epoch, key, int((labels == output).sum()), f'{(labels == output).mean():.2%}')
        for r in table('raw_transitions', 28):
            model = r['classifier']
            part = np.ones_like(labels, bool) if r['class_id'] == 'all' else labels == int(r['class_id'])
            policy = 'unmodified' if r['input_after'] == 'N2N4M' else 'preserve_41'
            scores(r, **transitions(labels, values[model + '_original'], values[model + '_' + policy], part))
        for r in table('by_class', 12) + table('paired', 2):
            name = r['branch'].split('_')[0]
            base, restored = name + '_unmodified', name + '_preserve_41'
            x, y = values[base], values[restored]
            part = labels == int(r['class_id']) if 'class_id' in r else np.ones_like(labels, bool)
            delta = transitions(labels, x, y, part)
            scores(r, **{k: v for k, v in delta.items() if k in r})
            if 'class_id' in r:
                k = int(r['class_id'])
                scores(r, recall_before=(x[part] == k).mean(), recall_after=(y[part] == k).mean(),
                       f1_before=f1(labels, x, k), f1_after=f1(labels, y, k))
            else:
                scores(r, changed_class_or_rejection=(x != y).sum(),
                       changed_full_scene=(a[base + '_class_map'] != a[restored + '_class_map']).sum(),
                       oa_delta_pp=100 * delta['net'] / labels.size,
                       macro_f1_delta_pp=100 * np.mean([f1(labels, y, k) - f1(labels, x, k) for k in ids]))
    print('SHA-256, band mask, 12 maps, class scores and paired changes OK')


if __name__ == '__main__':
    verify()
