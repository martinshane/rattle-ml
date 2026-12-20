"""Run the complete native check in one new builder, on a trusted checkout."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import build_tree as bt
import mutations
import verify

EXPECTED = {
    'tie': (32, 13), 'iris': (1379, 29), 'constant': (18, 11),
    'negative': (31, 17), 'seeded': (424, 23),
}
CONTROLS = {
    'raw': 'features-go_left-returns', 'strict': 'features-go_left-returns',
    'overflow': 'features-admitted-returns', 'threshold': 'nodes-node_0-returns',
    'winner': 'nodes-node_1-returns',
    'paired': 'changed model verified; audit refused; original 0 vs altered 1',
}
WITNESSES = [
    'tie   [50.0] -> accept  (index 0)',
    'tie   [50.000001] -> accept  (index 0)',
    'tie   [51.0] -> review  (index 1)',
    'iris  [5.6, 2.8, 4.9, 1.75000001] -> versicolor  (index 1)',
    'iris  [5.6, 2.8, 4.9, 1.7500001192092896] -> virginica  (index 2)',
]


def check_counts(summary):
    observed = {name: (s['cases'], s['rejected']) for name, s in summary.items()}
    if observed != EXPECTED:
        raise ValueError(f'unexpected replay coverage: {observed}')


def check_controls(tie, baseline, findings):
    if baseline != {'tie': tie} or findings != CONTROLS:
        raise ValueError('mutation baseline or control outcomes changed')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path, help='new directory for replays and controls')
    root = cli.parse_args().output.resolve()
    if root.exists():
        cli.error('output already exists; choose a new directory')
    root.mkdir(parents=True)
    replay, controls = root / 'replay', root / 'controls'
    with bt.builder() as box:
        summary = verify.suite(box, replay)
        check_counts(summary)
        mutations.run(box, controls)
        check_controls(summary['tie'], json.loads((controls / 'results.json').read_bytes()),
                       json.loads((controls / 'findings.json').read_bytes()))
    demo = subprocess.check_output([sys.executable, '-BS', str(bt.ROOT / 'demo.py'), str(replay)],
                                   text=True, timeout=300)
    if demo.splitlines() != WITNESSES:
        raise ValueError(f'unexpected demo predictions: {demo!r}')
    print(demo, end='')
    print('Passed native checks: five models, six controls and Docker demo.')


if __name__ == '__main__':
    main()
