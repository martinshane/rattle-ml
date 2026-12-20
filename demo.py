"""Replay the two rounding witnesses. The host never evaluates the tree."""
import argparse
import struct
import subprocess
import tempfile
from pathlib import Path

import rattle_ml as ml

LABELS = {'iris': ('setosa', 'versicolor', 'virginica'), 'tie': ('accept', 'review')}
CASES = (
    ('tie', [50.0], 'accept'),
    ('tie', [50.000001], 'accept'),
    ('tie', [51.0], 'review'),
    ('iris', [5.6, 2.8, 4.9, 1.75000001], 'versicolor'),
    ('iris', [5.6, 2.8, 4.9, 1.7500001192092896], 'virginica'),
)


def expected(name, raw):
    if len(raw) != 1 or raw[0] >= len(LABELS[name]):
        raise ValueError('invalid result byte')
    return LABELS[name][raw[0]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path, nargs='?', default=Path(__file__).resolve().parent / 'examples')
    cli.add_argument('--native', action='store_true', help='run directly on x86-64-v3 Linux')
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name, labels in LABELS.items():
            dist = args.root / name / 'project/dist'
            model = ml.deployment(dist)
            target = list(range(len(labels))) if name == 'iris' else list(labels)
            if model['classes'] != target:
                raise ValueError(f'unexpected {name} labels')
            native = (dist / 'predict').read_bytes()
            if native != (dist / 'predict.verdict').read_bytes():
                raise ValueError('verdict mismatch')
            (work / name).write_bytes(native)
            (work / name).chmod(0o755)
        image = ''
        if not args.native:
            recipe = b'FROM scratch\nCOPY iris /iris\nCOPY tie /tie\nUSER 65534:65534\n'
            result = subprocess.run(['docker', 'build', '--quiet', '--network=none', '--platform=linux/amd64',
                                     '-f', '-', str(work)], input=recipe, stdout=subprocess.PIPE, check=True)
            image = result.stdout.decode().strip().splitlines()[-1]
            if not image.startswith('sha256:'):
                raise ValueError('expected local image identifier')
        for name, row, want in CASES:
            cmd = ([str(work / name)] if args.native else
                   ['docker', 'run', '--rm', '--pull=never', '-i', '--read-only', '--network=none',
                    '--cap-drop=ALL', '--security-opt=no-new-privileges', '--platform=linux/amd64',
                    image, '/' + name])
            packet = struct.pack(f'<{len(row)}d', *row)
            response = subprocess.run(cmd, input=packet, capture_output=True, timeout=30, check=True)
            label = expected(name, response.stdout)
            if label != want or response.stderr:
                raise AssertionError((name, row, response.stdout, response.stderr))
            print(f'{name:4}  {row} -> {label}  (index {response.stdout[0]})')


if __name__ == '__main__':
    main()
