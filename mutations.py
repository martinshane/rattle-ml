"""Proof controls for the tied tree. Only edit a fresh throwaway project copy."""
import argparse
import json
import re
import shutil
import struct
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import build_tree as bt
import fixtures
import rattle_ml as ml
import verify

FEATURES = 'src/features.rt'
NODES = 'src/nodes.rt'
THRESHOLD = (NODES, '0x4049000000000000u64', '0x4048ffffffffffffu64')
EDITS = {
    'raw': ('features-go_left-returns', [(FEATURES, 'w <= threshold', 'x <= threshold')]),
    'strict': ('features-go_left-returns', [(FEATURES, 'w <= threshold', 'w < threshold')]),
    'overflow': ('features-admitted-returns', [(FEATURES, 'raw & small', 'raw | small')]),
    'threshold': ('nodes-node_0-returns', [THRESHOLD]),
    'winner': ('nodes-node_1-returns', [(NODES, '\n    0\n}', '\n    1\n}')]),
    'paired': (None, [THRESHOLD, ('specs/Model.antt', '4632233691727265792', '4632233691727265791')]),
}


@contextmanager
def edited(project, key):
    saved = {}
    try:
        for file, old, new in EDITS[key][1]:
            path = project / 'predict' / file
            saved.setdefault(path, path.read_bytes())
            src = path.read_text()
            if src.count(old) != 1 or old == new:
                raise ValueError(f'{key}: expected one unique change')
            path.write_text(src.replace(old, new))
        yield
    finally:
        for file, data in saved.items():
            file.write_bytes(data)


def detected(log, goal):
    # Fail closed on a different first error, renamed obligation or moved proof.
    # These spans are calibrated for the generated tie project, not other trees.
    where = {
        'features-go_left-returns': ('Features.antt:64:5', 'features-go_left-ensures-as-written'),
        'features-admitted-returns': ('Features.antt:54:5', 'features-admitted-ensures-as-written'),
        'nodes-node_1-returns': ('Nodes.antt:45:27', 'nodes-node_1-ensures-value'),
        'nodes-node_0-returns': ('Nodes.antt:51:19', 'nodes-node_0-ensures-value'),
    }
    blocks = re.split(r'(?m)^error:', log, maxsplit=2)
    if len(blocks) < 2 or goal not in where:
        return False
    first = blocks[1].split('(to paste this', 1)[0].split('\nfound ', 1)[0]
    location, contract = where[goal]
    if f'--> predict/proofs/{location}\n' not in first:
        return False
    if goal == 'nodes-node_0-returns':
        return ('`grind_qf` finds no proof' in first and f'asks for `{contract} ' in first)
    return (f'expected type `{contract} ' in first and
            ('the two types differ' in first or 'but this has type' in first))


def build(box, project, log):
    bt.transfer(box, project)
    args = ['docker', 'exec', box, 'bazel', 'build', '--config=recheck', '--define=checked=off',
            '--jobs=4', '--remote_download_outputs=all', bt.TARGET]
    with log.open('wb') as out:
        res = subprocess.run(args, stdout=out, stderr=subprocess.STDOUT, check=False)
    return res.returncode


def coordinated(box, project, tree, log):
    # The spec and implementation now describe the SAME changed model.
    try:
        ml.audit_source(tree, project / 'predict/specs/Model.antt')
    except ValueError as exc:
        if 'proof input differs at node 0' not in str(exc):
            raise
    else:
        raise AssertionError('audit missed changed model')
    if build(box, project, log) != 0:
        raise RuntimeError(f'paired model did not verify: {log}')
    subprocess.run(['docker', 'exec', box, 'bash', '-ec',
                    'test -s "$1.verdict"; test ! -e "$1.verdict.axioms"; cmp "$1" "$1.verdict"',
                    'check', bt.EXE], check=True)
    model = fixtures.example('tie')[0]
    if model.predict([[50.000001]])[0] != 'accept':
        raise AssertionError('witness no longer reaches the tie')
    proc = subprocess.run(['docker', 'exec', '-i', box, bt.EXE], input=struct.pack('<d', 50.000001),
                          capture_output=True, check=True, timeout=20)
    if proc.stdout != b'\x01' or proc.stderr:
        raise AssertionError('expected a changed decision')
    return 'changed model verified; audit refused; original 0 vs altered 1'


def run(box, out):
    baseline = verify.suite(box, out, ('tie',))['tie']
    source = out / 'tie/project'
    tree = ml.load(source / 'tree.json')
    findings = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        copy = Path(tmp) / 'copy'
        shutil.copytree(source, copy, ignore=shutil.ignore_patterns('dist'))
        try:
            for key, (goal, _) in EDITS.items():
                log = out / f'{key}.log'
                with edited(copy, key):
                    if key == 'paired':
                        findings[key] = coordinated(box, copy, tree, log)
                    else:
                        rc = build(box, copy, log)
                        text = log.read_text(errors='replace')
                        if rc != 1 or not detected(text, goal):
                            raise RuntimeError(f'{key}: inspect {log}; no confirmed rejection')
                        findings[key] = goal
                print(key, findings[key], flush=True)
        finally:
            for f in source.rglob('*'):
                relative = f.relative_to(source)
                if f.is_file() and 'dist' not in relative.parts and f.read_bytes() != (copy / relative).read_bytes():
                    raise AssertionError(f'failed to restore {f}')
            bt.compile_project(box, copy)
            restored = verify.replay(box, copy, json.loads((out / 'tie/cases.json').read_text()))
            if restored != baseline:
                raise AssertionError('restored binary or cases differ')
            print('Restored and replayed', restored, flush=True)
    (out / 'findings.json').write_text(json.dumps(findings, indent=2) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('output already exists')
    with bt.builder() as fresh:
        run(fresh, args.output)
