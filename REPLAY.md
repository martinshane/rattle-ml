# Local verification record — December 20, 2026

These are local build results, not an independent reproduction. Python 3.12.14, scikit-learn 1.7.2 and NumPy 1.26.4 trained and exported the fixtures. The Linux amd64 proof builder rechecked the upstream dependencies and then reused that workspace for the model-specific targets. `checked=off` was set. Neither the compiler nor the Python training environment is included.

## Replays

Five separate specialized executables. Counts deduplicate the exact input bytes **within each model**. Replays before and after proof challenges, and the demo, do not add to these totals.

- Iris: 1,379 cases. All 38 held-out and 1,305 constructed boundary rows agreed with scikit-learn, as did 7 numerical edge cases. Rejected 29 invalid packets.
- Stump with a tied leaf: 32 cases, including rounding halfway and overflow-edge probes. 19 predictions and 13 rejections.
- Single-leaf model: 18 cases, 7 predictions and 11 rejections.
- Negative threshold with an unused feature: 31 cases, 14 predictions and 17 rejections.
- Seeded tree: 424 cases, including 64 held-out and 330 constructed boundary rows. 401 predictions and 23 rejections.

Total: **1,791 predictions and 93 required rejections, 1,884 model/input pairs**. Each invocation checked exit code, stdout and stderr. Iris and the tied stump also ran in a networkless, read-only scratch container holding just the two executables. There was no Python runtime inside it.

## What to inspect in a prebuilt bundle

The source repository does not include binaries. With a source checkout, follow the [README](README.md) and use `build/replay/` in place of `examples/` after `verify.py` succeeds. The remaining bundle-only files are not required to run the checks.

- `examples/results.json`: generated replay counts and native SHA-256 values.
- `examples/<name>/cases.json`: hex-encoded rows, expected byte as a number or `null` for invalid inputs, plus source group. These cases are tests, not proofs.
- `examples/<name>/project/predict/`: generated Rattle source and AnTT model, semantics, proofs and main claim. Compare with `examples/<name>/tree.json`.
- `examples/<name>/project/dist/`: executable, matching verdict bytes, audited snapshot, source hashes and build metadata. No conditional verdict inventory was present in the builder. Hashes detect accidental drift but cannot establish who made the bundle.
- `evidence/`: first proof diagnostics for each deliberate error and the coordinated-change report. `MUTATIONS.md` explains the distinction.
- `upstream-notices/`: the compiler image's notice collection, including the Rattle libraries. This is intentionally broader than the dependencies used by the predictors.

To replay a model on supported Linux, give the executable permission if your unzip tool discarded it, then use the standard-library test harness. To actually recheck its proof, use the build procedure in the README with the original snapshot and a new directory.

```bash
chmod +x examples/iris/project/dist/predict
python3 tests/test_native.py examples/iris/project/dist/predict examples/iris/cases.json
python3 build_tree.py examples/iris/tree.json build/iris-rebuilt
cmp examples/iris/project/dist/inputs.sha256 build/iris-rebuilt/dist/inputs.sha256
cmp examples/iris/project/dist/predict build/iris-rebuilt/dist/predict
```

The Python exporter, class mapping and training remain outside the theorem. See `TRUST.md` before interpreting the proof scope.
