# Rattle ML

Train a small decision tree with scikit-learn. Export a snapshot, then build a Linux executable specialized to that tree. The executable reads **one row**, not a model file. No Python interpreter, NumPy or scikit-learn is needed for inference.

**What is proved?** Each checked executable follows the decision rules in its exported tree, under the [documented assumptions](TRUST.md). The training procedure, Python exporter and class names are outside that proof. Test those separately against the fitted estimator. Generated source alone is not a verified executable.

### Run the packaged demo

From a source checkout, install the dependencies below, run `python verify.py build/replay`, then `python3 demo.py build/replay`. With a prebuilt bundle containing `examples/`, run `python3 demo.py` with Docker running and Linux amd64 support, or `python3 demo.py --native` on x86-64-v3 Linux. No Python packages or training step are required for the prebuilt demo. The host encodes rows and prints labels. The default mode builds a local scratch image containing only the two predictors, then runs each without networking or host mounts. The image may remain in Docker's local cache. No Python runs inside it.

### Why input precision matters

A stump splits at 50. A direct comparison sends `50.000001` right. The same value converted to binary32 becomes exactly 50, sending it left. If the class scores at that leaf tie, the first class wins. Both details matter: the demonstration below should predict `accept`, class index 0. The Iris example also has an exact tie after rounding.

### Build one model

Use Python 3.12 in this checkout, Docker with Linux amd64 support, and room for a full Rattle dependency recheck (the helper sets a 16 GiB memory limit and four CPUs). Start with a trusted checkout. Docker can fetch the pinned toolchain and Bazel can fetch its dependencies. The Python optional encoder and decoder use only the standard library.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fixtures.py tie build/tie
python build_tree.py build/tie/tree.json build/compiled
```

Use a **new** output directory. Keep the whole `dist` directory together: the optional `pack` and `label` helpers check the hashes of the model and executable when given this directory instead of a bare snapshot. Find the generated project under `build/compiled/predict/`, the reviewed snapshot under `build/compiled/tree.json`, and the artifact under `build/compiled/dist/predict`. `dist/build.json` records build identity, `dist/inputs.sha256` fingerprints the source, and `dist/predict.verdict` is the output of the Rattle verification step. This verdict is a copy of verified machine code, **not** a standalone proof certificate. Re-run the build to check the proof sources.

On a supported x86-64-v3 Linux machine, from the project root:

```bash
set -o pipefail
python -m rattle_ml pack build/compiled/dist 50.000001 \
  | build/compiled/dist/predict \
  | python -m rattle_ml label build/compiled/dist
```

Without Python at inference time, a shell can feed the same 8 bytes and print the numeric index. A zero byte is a valid prediction, not an empty response:

```bash
printf '\320\173\143\010\000\000\111\100' | build/compiled/dist/predict | od -An -tu1
```

### Use your own fitted tree

```python
from sklearn.tree import DecisionTreeClassifier
import rattle_ml as ml

model = DecisionTreeClassifier(max_depth=1, random_state=42).fit(
    [[40.0], [40.0], [60.0], [60.0]], ['accept', 'review', 'review', 'review'])
ml.save(ml.export(model), 'snapshot.json')
ml.audit(model, ml.load('snapshot.json'))
```

Run `python build_tree.py snapshot.json build/mine` and retain the ordered labels with your executable. Never load an untrusted pickle. The Python library also exposes `ml.prepare(model, new_directory)` to generate and audit the source without launching Docker.

### Input and output

- Fitted single-output `DecisionTreeClassifier` from scikit-learn 1.7.2. The generator accepts 1–16 features, 1–16 distinct labels (all strings or all signed 64-bit integers), at most 63 nodes, and depth at most 6. String labels may contain up to 4,096 Unicode scalar values each. Supplementary characters are supported, but raw surrogate code points are rejected before serialization. These are validation limits, not a guarantee that every such model fits the prover's time or memory budget. Thresholds and leaf scores must be finite; scores must be nonnegative.
- Supply exactly one dense row of little-endian IEEE binary64 values in training-column order, then EOF. No header, separators or newline. Use a trusted host to cap stdin before delivery: the upstream reader buffers until EOF. Never expose this CLI as an unbounded network service.
- Reject wrong width, NaN, infinity and values that overflow to infinity after binary32 rounding, even in unused columns. Missing values are deliberately outside this interface. No preprocessing pipeline, sparse inputs, probabilities or training at runtime.
- Success: exit 0, one unsigned byte containing the zero-based **class index**. Map through `tree.json` → `classes`. Invalid row: exit 2 and no output. System call failure: exit 1; discard any partial output. Treat any other termination or unexpected output as failure.

### Checks

```bash
python -B -m unittest discover -s tests -v
python verify.py build/replay
python mutations.py build/controls
```

`verify.py` builds five models in a single fresh builder. It compares the exact staged executables to scikit-learn labels on valid rows and to the wire protocol on invalid ones, checking stdout, stderr and exit status. The 38 held-out Iris rows are separate from the 1,305 boundary probes constructed from training rows. Those probes are **not** an estimate of production error. `mutations.py` challenges a tied stump, then restores, rebuilds and replays it in the same workspace.

### Continuous integration

The [workflow](.github/workflows/check.yml) runs the Python tests and regenerates five audited fixture projects on branch pushes, pull requests and manual runs. This job does **not** verify native code.

Run `python -Bu ci.py build/check` from a trusted checkout to rebuild all five predictors in one new builder, check 1,884 native cases, run the six controls and exercise the two-model Docker demo. Use a new output directory. Check `build/check/replay/results.json` and `build/check/controls/findings.json` only after the whole command exits successfully. The hosted native job runs only on manual dispatch from a public repository's `main` branch; a skipped job is not evidence of a proof. See the [local verification record](REPLAY.md) for measured results.

See [TRUST.md](TRUST.md) for the proof boundary and [MUTATIONS.md](MUTATIONS.md) for how to interpret controls.
