"""Black-box tests run inside the disposable Linux build box, without Python ML packages."""
import json
import subprocess
import sys
from pathlib import Path


def replay(binary, inputs):
    if not binary.is_file():
        raise AssertionError('no checked predictor available for this model')
    total = 0
    for case in inputs:
        raw = bytes.fromhex(case['input'])
        out = subprocess.run([str(binary.resolve())], input=raw, capture_output=True, timeout=10, check=False)
        actual = out.returncode, out.stdout, out.stderr
        target = (2, b'', b'') if case['index'] is None else (0, bytes([case['index']]), b'')
        if actual != target:
            raise AssertionError(f'{case["group"]} #{total}: {raw.hex()} {actual!r} != {target!r}')
        total += 1
    if total == 0:
        raise AssertionError('empty test set')
    print(f'PASS linked artifact: {total} process invocations')


if __name__ == '__main__':
    replay(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()))
