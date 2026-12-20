"""Build, inspect and replay the model suite. Only run in a trusted checkout."""
import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import build_tree as bt
import fixtures
import rattle_ml as ml

MODELS = ('tie', 'iris', 'constant', 'negative', 'seeded')


def replay(box, project, rows):
    wire = {bytes.fromhex(x['input']) for x in rows}
    if len(wire) != len(rows) or not rows:
        raise ValueError('duplicate or empty native test set')
    exe = project / 'dist/predict'
    bt.check_verdict(exe)
    binary = exe.read_bytes()
    if binary != bt.output('docker', 'exec', box, 'cat', bt.EXE):
        raise ValueError('builder binary differs from staged predictor')
    # Exercise the exact exported artifact after copying it back to a clean path.
    for name, content in [('check_native.py', (bt.ROOT / 'tests/test_native.py').read_bytes()),
                          ('cases.json', json.dumps(rows).encode()), ('verified-predict', binary)]:
        subprocess.run(['docker', 'exec', '-i', box, 'bash', '-ec', 'cat > "$1"', 'install', name],
                       input=content, check=True)
        got = bt.output('docker', 'exec', box, 'sha256sum', name).decode().split()[0]
        if got != hashlib.sha256(content).hexdigest():
            raise ValueError(f'changed replay input: {name}')
    subprocess.run(['docker', 'exec', box, 'chmod', '755', 'verified-predict'], check=True)
    subprocess.run(['docker', 'exec', box, 'python3', '-IB', 'check_native.py',
                    './verified-predict', 'cases.json'], check=True)
    groups = dict(Counter(v['group'] for v in rows))
    return {'cases': len(rows), 'rejected': sum(r['index'] is None for r in rows), 'groups': groups,
            'sha256': hashlib.sha256(binary).hexdigest()}


def suite(box, out, names=MODELS):
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for name in names:
        dest = out / name
        fixtures.cases(name, dest)
        rows = json.loads((dest / 'cases.json').read_text())
        model = fixtures.example(name)[0]
        project = ml.prepare(model, dest / 'project')
        if (project / 'tree.json').read_bytes() != (dest / 'tree.json').read_bytes():
            raise ValueError('source and oracle models differ')
        bt.compile_project(box, project)
        ml.audit(model, ml.load(project / 'tree.json'))
        summary[name] = replay(box, project, rows)
        print(name, summary[name], flush=True)
    (out / 'results.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Total model/input pairs:', sum(v['cases'] for v in summary.values()), flush=True)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path, help='new directory')
    args = cli.parse_args()
    if args.output.exists():
        cli.error('output already exists')
    subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                   check=True, cwd=bt.ROOT)
    with bt.builder() as box:
        suite(box, args.output)


if __name__ == '__main__':
    main()
