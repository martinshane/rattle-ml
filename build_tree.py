"""Compile one exported model in a disposable toolchain container."""
import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

import rattle_ml as ml

IMAGE = 'ghcr.io/martinshane/rattle-toolchain@sha256:31c9d8ccd5b2340cdeeaab08a767a8aa426a063632bd0c123c2c7d358234e137'
REV = '3237c1496bb7566637d2bacf51c67d8c984d4e56'
COMPILER = 'f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0'
TARGET = '//predict:predict'
EXE = 'bazel-bin/predict/predict'
ROOT = Path(__file__).resolve().parent


def check_verdict(exe):
    native = exe.read_bytes()
    verdict = exe.with_suffix('.verdict')
    if not native.startswith(b'\x7fELF') or not verdict.is_file() or verdict.read_bytes() != native:
        raise ValueError('bad ELF or missing matching verdict')
    if exe.with_suffix('.verdict.axioms').exists():
        raise ValueError('conditional verdict')


def output(*args):
    return subprocess.check_output(args)


@contextmanager
def builder():
    box = output('docker', 'create', '--init', '--platform', 'linux/amd64', '--cpus=4',
                 '--memory=16g', IMAGE, 'sleep', '43200').decode().strip()
    if not re.fullmatch('[a-f0-9]{64}', box):
        raise ValueError('unexpected container ID')
    try:
        output('docker', 'start', box)
        yield box
    finally:
        subprocess.run(['docker', 'rm', '-f', box], check=True, stdout=subprocess.DEVNULL)


def transfer(box, project):
    # Transfer only generated inputs; never share a host directory or the training environment.
    files = [project / s for s in ('.bazelrc', '.bazelversion', 'MODULE.bazel')]
    files += sorted(f for f in (project / 'predict').rglob('*') if f.is_file())
    payload, checks = io.BytesIO(), []
    with tarfile.open(fileobj=payload, mode='w') as archive:
        for path in files:
            name = path.relative_to(project).as_posix()
            if path.is_symlink() or not re.fullmatch(r'[A-Za-z0-9_./-]+', name):
                raise ValueError('unexpected input path')
            contents = path.read_bytes()
            header = tarfile.TarInfo(name)
            header.size = len(contents)
            archive.addfile(header, io.BytesIO(contents))
            checks.append(hashlib.sha256(contents).hexdigest() + '  ' + name + '\n')
    subprocess.run(['docker', 'exec', '-i', box, 'tar', 'xf', '-'], input=payload.getvalue(), check=True)
    subprocess.run(['docker', 'exec', '-i', box, 'sha256sum', '-c', '--quiet', '-'],
                   check=True, input=''.join(checks).encode())
    return ''.join(checks)


def compile_project(box, project):
    """Use only our own, idle, isolated toolchain workspace. Never accept a container ID via CLI."""
    tree = ml.load(project / 'tree.json')
    ml.audit_source(tree, project / 'predict/specs/Model.antt')
    run = ['docker', 'exec', box]
    if output(*run, 'pwd').strip() != b'/opt/site' or output(*run, 'cat', '/opt/rattle-revision').decode().strip() != REV:
        raise ValueError('unexpected builder')
    if output(*run, 'sha256sum', '/opt/rattle/rattle/build/rattle').decode().split()[0] != COMPILER:
        raise ValueError('compiler mismatch')
    if output(*run, 'bazel', '--version').strip() != b'bazel 9.3.1':
        raise ValueError('Bazel mismatch')
    checks = transfer(box, project)
    args = ['--config=recheck', '--define=checked=off', '--jobs=4', '--remote_download_outputs=all', TARGET]
    subprocess.run([*run, 'bazel', 'build', *args], check=True)
    actions = output(*run, 'bazel', 'aquery', *args)
    for action in (b'RattleVerdict', b'RattlePublish'):
        if action not in actions:
            raise ValueError(f'missing action {action!r}')
    subprocess.run([*run, 'bash', '-ec', 'test -s "$1.verdict"; test ! -e "$1.verdict.axioms"; cmp "$1" "$1.verdict"',
                    'verify', EXE], check=True)
    if output(*run, 'cat', 'predict/specs/Model.antt') != (project / 'predict/specs/Model.antt').read_bytes():
        raise ValueError('compiled model source drift')
    if ml.load(project / 'tree.json') != tree:
        raise ValueError('snapshot changed')
    ml.audit_source(tree, project / 'predict/specs/Model.antt')
    with tempfile.TemporaryDirectory(dir=project) as directory:
        stage = Path(directory)
        exe = stage / 'predict'
        exe.write_bytes(output(*run, 'cat', EXE))
        exe.with_suffix('.verdict').write_bytes(output(*run, 'cat', EXE + '.verdict'))
        check_verdict(exe)
        exe.chmod(0o755)
        (stage / 'inputs.sha256').write_text(checks)
        (stage / 'build.json').write_text(json.dumps({
            'image': IMAGE, 'compiler': COMPILER, 'revision': REV,
            'target': TARGET, 'flags': args[:-1],
            'model': hashlib.sha256((project / 'tree.json').read_bytes()).hexdigest(),
            'executable': hashlib.sha256(exe.read_bytes()).hexdigest(),
        }, sort_keys=True, indent=2) + '\n')
        (stage / 'tree.json').write_bytes((project / 'tree.json').read_bytes())
        if ml.deployment(stage) != tree:
            raise ValueError('deployment no longer matches model')
        stage.rename(project / 'dist')
    print('Checked:', project / 'dist/predict', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('snapshot', type=Path)
    cli.add_argument('project', type=Path, help='new directory for source and checked executable')
    args = cli.parse_args()
    try:
        if args.project.exists():
            raise ValueError('output already exists; choose a fresh directory')
        ml.prepare_snapshot(ml.load(args.snapshot), args.project)
        with builder() as box:
            compile_project(box, args.project)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
