"""Turn a fitted decision tree into a deterministic, inspectable model."""
import json
import math
import struct
from pathlib import Path


def save(tree, path):
    validate(tree)
    payload = json.dumps(tree, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False) + '\n'
    if len(payload) > 2**20:
        raise ValueError('snapshot larger than 1 MiB')
    Path(path).write_text(payload, encoding='ascii')


def load(path):
    def unique(pairs):
        out = dict(pairs)
        if len(out) != len(pairs):
            raise ValueError('duplicate model key')
        return out
    with Path(path).open('rb') as stream:
        payload = stream.read(2**20 + 1)
    if len(payload) > 2**20:
        raise ValueError('snapshot larger than 1 MiB')
    try:
        tree = json.loads(payload.decode('utf-8'), object_pairs_hook=unique)
    except RecursionError as exc:
        raise ValueError('excessive nesting') from exc
    validate(tree)
    return tree


def _float(bits):
    return struct.unpack('>d', bytes.fromhex(bits))[0]


def _integer(n, lo, hi):
    return type(n) is int and lo <= n <= hi


def _number(s):
    if type(s) is not str or len(s) != 16 or any(c not in '0123456789abcdef' for c in s):
        raise ValueError('expected 16 lowercase hex digits')
    x = _float(s)
    if not math.isfinite(x):
        raise ValueError('nonfinite model number')
    return x


def validate(tree):
    if type(tree) is not dict or set(tree) != {'format', 'features', 'classes', 'nodes'}:
        raise ValueError('unexpected model fields')
    if tree['format'] != 'rattle-ml/1' or not _integer(tree['features'], 1, 16):
        raise ValueError('expected rattle-ml/1 with 1..16 features')
    labels, nodes = tree['classes'], tree['nodes']
    if type(labels) is not list or not 1 <= len(labels) <= 16:
        raise ValueError('expected 1..16 classes')
    if not (all(type(x) is str and len(x) <= 4096 for x in labels) or
            all(_integer(x, -(1 << 63), (1 << 63) - 1) for x in labels)):
        raise ValueError('use text or signed integer labels')
    for label in labels:
        if type(label) is str and any(0xD800 <= ord(ch) <= 0xDFFF for ch in label):
            raise ValueError('class labels must not contain surrogate code points')
    if len(set(labels)) != len(labels):
        raise ValueError('duplicate class label')
    if type(nodes) is not list or not 1 <= len(nodes) <= 63:
        raise ValueError('expected 1..63 nodes')
    reached = set()
    todo = [(0, 0)]
    while todo:
        i, depth = todo.pop()
        if i in reached or depth > 6:
            raise ValueError('repeated node or depth above 6')
        reached.add(i)
        n = nodes[i]
        if type(n) is not dict:
            raise ValueError('invalid node')
        if set(n) == {'scores', 'winner'}:
            if type(n['scores']) is not list or len(n['scores']) != len(labels):
                raise ValueError('score vector length')
            scores = [_number(x) for x in n['scores']]
            if min(scores) < 0:
                raise ValueError('negative leaf score')
            if not _integer(n['winner'], 0, len(labels)-1) or n['winner'] != scores.index(max(scores)):
                raise ValueError('invalid first-max decision')
        elif set(n) == {'feature', 'threshold', 'left', 'right'}:
            if not _integer(n['feature'], 0, tree['features']-1):
                raise ValueError('bad feature')
            _number(n['threshold'])
            for child in (n['left'], n['right']):
                if not _integer(child, i + 1, len(nodes) - 1):
                    raise ValueError('bad child index')
                todo.append((child, depth+1))
        else:
            raise ValueError('unexpected node fields')
    if len(reached) != len(nodes):
        raise ValueError('unreachable nodes')


def _eligible(model):
    import sklearn
    from sklearn.tree import DecisionTreeClassifier
    if (sklearn.__version__ != '1.7.2' or type(model) is not DecisionTreeClassifier
            or not hasattr(model, 'tree_') or model.n_outputs_ != 1):
        raise ValueError('expected fitted single-output sklearn 1.7.2 DecisionTreeClassifier')
    tree = model.tree_
    if tree.node_count > 63 or tree.max_depth > 6 or tree.n_features > 16 or len(model.classes_) > 16:
        raise ValueError('tree outside supported limits')


def export(model):
    """Take a snapshot of a trusted, fitted classifier (not a pickle)."""
    import numpy as np
    _eligible(model)
    tree = model.tree_
    nodes = []
    for i in range(tree.node_count):
        if tree.children_left[i] == -1:
            scores = tree.value[i, 0].tolist()
            nodes.append({'scores': [struct.pack('>d', x).hex() for x in scores],
                          'winner': max(range(len(scores)), key=scores.__getitem__)})
        else:
            nodes.append({'feature': int(tree.feature[i]),
                          'threshold': struct.pack('>d', tree.threshold[i]).hex(),
                          'left': int(tree.children_left[i]), 'right': int(tree.children_right[i])})
    output = {'format': 'rattle-ml/1', 'features': int(model.n_features_in_),
              'classes': np.asarray(model.classes_).tolist(), 'nodes': nodes}
    audit(model, output)
    return output


def audit(model, tree):
    """Independently check all exported decisions against sklearn's low-level state."""
    import numpy as np
    _eligible(model)
    validate(tree)
    state = model.tree_.__getstate__()
    labels = np.asarray(model.classes_).tolist()
    if (tree['features'] != model.tree_.n_features or len(tree['classes']) != len(labels)
            or any(type(a) is not type(b) or a != b for a, b in zip(tree['classes'], labels, strict=True))):
        raise ValueError('feature count or classes differ')
    if len(tree['nodes']) != state['node_count']:
        raise ValueError('node count differs')
    for i, rec in enumerate(state['nodes']):
        if rec['right_child'] < 0:
            scores = state['values'][i, 0]
            expected = {'winner': int(np.argmax(scores)),
                        'scores': [np.asarray(v, dtype='>f8').tobytes().hex() for v in scores]}
        else:
            expected = {'feature': int(rec['feature']), 'left': int(rec['left_child']),
                        'right': int(rec['right_child']),
                        'threshold': np.asarray(rec['threshold'], dtype='>f8').tobytes().hex()}
        if tree['nodes'][i] != expected:
            raise ValueError(f'node {i} differs')


def _row(tree, row):
    from numbers import Real
    validate(tree)
    if len(row) != tree['features'] or any(isinstance(x, bool) or not isinstance(x, Real) for x in row):
        raise ValueError('expected a dense numeric row of the exact width')
    try:
        values = [struct.unpack('<f', struct.pack('<f', float(x)))[0] for x in row]
    except (OverflowError, struct.error) as exc:
        raise ValueError('input overflow') from exc
    if not all(map(math.isfinite, values)):
        raise ValueError('nonfinite input')
    return values


def reference(tree, row):
    """Python test oracle, never the native inference path. Output is a class index."""
    values = _row(tree, row)
    i = 0
    while 'feature' in tree['nodes'][i]:
        n = tree['nodes'][i]
        i = n['left'] if values[n['feature']] <= _float(n['threshold']) else n['right']
    return tree['nodes'][i]['winner']


def audit_source(tree, path):
    """Parse the exact proof input with a closed grammar, independently of the renderer."""
    import re
    validate(tree)
    text = Path(path).read_bytes().decode('utf-8')
    header = ("-- SPDX-License-Identifier: Apache-2.0\n"
              "-- Generated model data. Do not edit.\n\n"
              "from Prim.Native.Nat use ℕ\n"
              "from Rattle.predict.specs.Semantics use Tree, leaf, split\n"
              "from std.List use [], ◌∷◌\n\n")
    if not text.startswith(header) or not text.endswith('\n'):
        raise ValueError('unexpected model header or terminator')
    fields = text[len(header):-1].split('\n\n')
    if len(fields) != 2 + len(tree['nodes']):
        raise ValueError('unexpected model declarations')
    for key, count, block in zip(('feature_count', 'class_count'),
                                 (tree['features'], len(tree['classes'])), fields[:2], strict=True):
        if block != f'abbrev pub {key} : ℕ\n{key} = {count}':
            raise ValueError(f'wrong {key}')
    for i, block in enumerate(reversed(fields[2:])):
        prefix = f'unfoldable pub tree_{i} : Tree\ntree_{i} = '
        if not block.startswith(prefix):
            raise ValueError('missing or out-of-order declaration')
        expr = block[len(prefix):]
        num = r'(0|[1-9][0-9]{0,19})'
        word = r'0x[0-9a-f]{16}'
        split = re.fullmatch(rf'split {num} {num} tree_{num} tree_{num}', expr)
        leaf = re.fullmatch(rf'leaf ({word}) \[(?: ({word}(?:, {word})*) )?\]', expr)
        if split:
            j, bits, left, right = map(int, split.groups())
            item = {'feature': j, 'threshold': f'{bits:016x}', 'left': left, 'right': right}
        elif leaf:
            first, rest = leaf.groups()
            words = [first] + (rest.split(', ') if rest else [])
            scores = [struct.unpack('>d', int(w, 16).to_bytes(8, 'big'))[0] for w in words]
            best = 0
            for j in range(1, len(scores)):
                if scores[j] > scores[best]:
                    best = j
            item = {'scores': [w[2:] for w in words], 'winner': best}
        else:
            raise ValueError('unknown model expression')
        if item != tree['nodes'][i]:
            raise ValueError(f'proof input differs at node {i}')


def prepare_snapshot(tree, project):
    """Write an inspectable, model-specific Bazel workspace, not a build result."""
    import shutil

    from generate import generate
    validate(tree)
    project = Path(project)
    project.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    for file in ('.bazelrc', '.bazelversion', 'MODULE.bazel'):
        shutil.copyfile(root / file, project / file)
    crate = project / 'predict'
    for file in ('BUILD.bazel', 'src/main.rt', 'src/features.rt', 'specs/Lib.antt',
                 'specs/Semantics.antt', 'proofs/Lib.antt', 'proofs/Guarantee.antt',
                 'proofs/Features.antt'):
        (crate / file).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(root / 'predict' / file, crate / file)
    save(tree, project / 'tree.json')
    generate(tree, crate)
    audit_source(load(project / 'tree.json'), crate / 'specs/Model.antt')
    return project


def prepare(model, project):
    """Export and cross-check a trusted fitted estimator and its generated model source."""
    project = prepare_snapshot(export(model), project)
    audit(model, load(project / 'tree.json'))
    return project


def deployment(directory):
    """Detect accidental label/executable mixups. The local manifest must be trusted."""
    import hashlib
    directory = Path(directory)
    manifest = json.loads((directory / 'build.json').read_bytes())
    if type(manifest) is not dict:
        raise ValueError('invalid deployment manifest')
    for key, file in [('model', 'tree.json'), ('executable', 'predict')]:
        if hashlib.sha256((directory / file).read_bytes()).hexdigest() != manifest.get(key):
            raise ValueError(f'{file} does not match the build manifest')
    return load(directory / 'tree.json')


def main():
    import argparse
    import sys
    cli = argparse.ArgumentParser(description='Encode a row or decode a class ID for a Rattle tree.')
    sub = cli.add_subparsers(dest='op', required=True)
    pack = sub.add_parser('pack', help='write a little-endian binary64 row to stdout')
    pack.add_argument('model', type=Path)
    pack.add_argument('values', nargs=argparse.REMAINDER)
    label = sub.add_parser('label', help='read one predicted byte, print the JSON class label')
    label.add_argument('model', type=Path)
    args = cli.parse_args()
    try:
        tree = deployment(args.model) if args.model.is_dir() else load(args.model)
        if args.op == 'pack':
            row = list(map(float, args.values))
            _row(tree, row)
            sys.stdout.buffer.write(struct.pack(f'<{len(row)}d', *row))
        else:
            raw = sys.stdin.buffer.read(2)
            if len(raw) != 1 or raw[0] >= len(tree['classes']):
                raise ValueError('expected exactly one valid class index')
            print(json.dumps(tree['classes'][raw[0]]))
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
