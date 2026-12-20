"""Generate test rows and an sklearn oracle, separately from native generation."""
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import rattle_ml as ml


def example(name):
    if name == 'iris':
        x, y = load_iris(return_X_y=True)
        train, held, labels, _ = train_test_split(x, y, test_size=0.25, random_state=42)
        depth = 3
    elif name == 'tie':
        train = np.array([[40.], [40.], [60.], [60.]])
        labels = ['accept', 'review', 'review', 'review']
        held = np.array([[49.], [50.], [50.000001], [51.]])
        depth = 1
    elif name == 'seeded':
        rng = np.random.default_rng(19)
        train, held = rng.normal(size=(40, 3)), rng.normal(size=(64, 3))
        labels = np.where(train[:, 0] < -0.5, -7, np.where(train[:, 0] < 0.75, 11, 90))
        depth = 3
    elif name == 'constant':
        train, labels, held, depth = np.array([[1.], [2.]]), [-7, -7], np.array([[0.]]), 1
    elif name == 'negative':
        train = np.array([[-5., 1.], [-4., 1.], [-2., 1.], [0., 1.]])
        labels, held, depth = [10, 10, 20, 20], np.array([[-3.0, 0.], [-2.99999999, 1.], [1., 1.]]), 2
    else:
        raise ValueError('unknown example')
    return DecisionTreeClassifier(random_state=42, max_depth=depth).fit(train, labels), train, held


def probes(model, train):
    t = model.tree_
    paths = model.decision_path(train).toarray()
    result = set()
    for i, feature in enumerate(t.feature):
        if feature < 0:
            continue
        threshold = t.threshold[i]
        for v in (np.nextafter(threshold, -np.inf), threshold, np.nextafter(threshold, np.inf),
                  threshold - 1e-8, threshold + 1e-8):
            for row in train[paths[:, i] != 0]:
                copy = row.copy()
                copy[feature] = v
                result.add(tuple(copy))
    return sorted(result)


def cases(name, directory):
    model, train, held = example(name)
    tree = ml.export(model)
    directory.mkdir(parents=True, exist_ok=True)
    spec = directory / 'tree.json'
    ml.save(tree, spec)
    restored = ml.load(spec)
    ml.audit(model, restored)
    n = tree['features']
    seen, rows = set(), []

    def add(raw, expected, group):
        if raw not in seen:
            seen.add(raw)
            rows.append({'input': raw.hex(), 'index': expected, 'group': group})

    for group, values in [('boundary', probes(model, train)), ('held' if name in {'iris', 'seeded'} else 'examples', held),
                          ('extended', [[v]*n for v in (-0., 0., -1.e-46, 1.e-45, 1.e-40,
                                                       float(np.finfo(np.float32).max),
                                                       -float(np.finfo(np.float32).max))])]:
        if not len(values):
            continue
        for row, label in zip(values, model.predict(np.array(values)), strict=True):
            expected = np.asarray(model.classes_).tolist().index(label)
            if ml.reference(restored, row) != expected:
                raise AssertionError(f'export drift: {name} {row}')
            add(struct.pack('<'+'d'*n, *row), expected, group)
    if name == 'tie':
        mid = 50.0 + float(np.spacing(np.float32(50))) / 2
        limit = float(np.finfo(np.float32).max) + 2.0**103
        for group, center in [('halfway', mid), ('overflow edge', limit)]:
            for x in (np.nextafter(center, 0), center, np.nextafter(center, np.inf)):
                with np.errstate(over='ignore'):
                    if np.isfinite(np.float32(x)):
                        label = model.predict(np.array([[x]]))[0]
                        expected = np.asarray(model.classes_).tolist().index(label)
                        if ml.reference(restored, [x]) != expected:
                            raise AssertionError('edge behavior drift')
                    else:
                        expected = None
                        try:
                            ml.reference(restored, [x])
                        except ValueError:
                            pass
                        else:
                            raise AssertionError('overflow accepted')
                add(struct.pack('<d', x), expected, group)
    for pos in range(n):
        for bits in [0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000000000,
                     0x7ff0000000000001, 0x7fefffffffffffff, 0xffefffffffffffff]:
            raw = bytearray(n*8)
            struct.pack_into('<Q', raw, pos*8, bits)
            add(bytes(raw), None, 'nonfinite or overflow')
    for size in [0, 1, n*8-1, n*8+1, n*16]:
        add(bytes(size), None, 'length')
    print(name, 'distinct wires:', len(rows), dict(Counter(row['group'] for row in rows)))
    (directory/'cases.json').write_text(json.dumps(rows, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    cases(sys.argv[1], Path(sys.argv[2]))
