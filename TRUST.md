# What is checked

The statement for each tree is about **the model in that generated project**. A proof of one tree is not a proof of the generator, other trees, the training procedure or prediction accuracy. A model which always returns a clinically or financially bad decision can implement its rules perfectly.

## Review in this order

1. `predict/specs/Semantics.antt` defines the little-endian decoder, admissibility of every column, binary32 rounding and binary64 widening, inclusive comparison against the unrounded threshold, recursive traversal and first maximum. `scan` replaces a winner only on strict improvement. The AnTT score vectors contain the original binary64 bit patterns, **not** the exporter's winner literals.
2. The generated `predict/specs/Model.antt` names each subtree. Thresholds are unsigned **decimal integers representing binary64 bits**, not rounded decimal threshold values. Scores are hex words. The fixed `predict/specs/Lib.antt` binds width, validity, root and output framing. The public shape obligation also checks feature bounds and leaf arity.
3. `predict/src/features.rt` and `predict/proofs/Features.antt` connect explicit native `FloatCast::cast` operations to IEEE semantics. Generated `predict/src/nodes.rt` and `predict/proofs/Nodes.antt` implement and check validation prefixes and model-specific decisions. The root reads the same immutable input throughout. Native thresholds are hex bit patterns; the implementation returns constant class IDs at leaves.
4. `predict/src/main.rt` connects the total response function to the upstream zlib CLI helpers. `predict/proofs/Guarantee.antt` pins the generated main claim, including the exact returned byte, rejection, and system-call failure convention. For I/O, the claim is about the calls made, not physical delivery. The program can block or exhaust resources. Only finite, host-capped streams should be used.
5. `build_tree.py` requires `//predict:predict` with `proved = True`, a pinned compiler, `checked=off`, both verdict and publish actions, matching executable and verdict, and no extra axiom inventory. The build uses no project FFI. A file named `predict` alone provides no evidence. Use the proof sources and re-run the checker in a trusted workspace. Comparing hashes is an integrity check, not proof verification.

## Still trusted

- A trusted, unmodified fitted estimator, the Python runtime, scikit-learn and NumPy, model extraction and the host. `export` checks the result against low-level fitted state. `audit_source` reads the exact generated model grammar separately, compares all nodes and score words and derives the leaf index again. These checks can catch drift, not prove that the original training program was correct. Build from an audited snapshot and retain its identity. `build_tree.py` alone cannot know which estimator it came from.
- Feature order, any upstream preprocessing, label meaning, byte transport, Docker, Bazel, toolchain distribution, host filesystem and the machine executing the binary. Never edit an output directory during a build. Snapshot labels are external to the theorem. Substituting another valid mapping can silently change the meaning of the answer.
- Upstream Rattle and AnTT assumptions, including the front end, checker, system-call and machine models. See the pinned [threat model](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md). No timing, liveness, memory bound, robustness to malicious build inputs or absence of side channels is claimed.

## Inspect the original numerical discrepancy

At the Iris boundary row `[5.6, 2.8, 4.9, 1.75000001]` the last input rounds to 1.75. With the fixture's trained tree the branch is inclusive; the selected scores are `[0, 0.5, 0.5]` and class index 1 wins. Comparing the incoming double directly instead would route to class 2. This is a conversion-semantics issue, not a limitation of any particular implementation language. The regression is pinned in `tests/test_fixtures.py`.
