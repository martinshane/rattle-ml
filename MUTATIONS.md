# Challenge the predictor

Run `python mutations.py build/controls` from a trusted checkout. All deliberately wrong variants live in a temporary copy of the generated `tie` project and a disposable builder. The clean tree splits at 50. The left leaf has equal scores; the class at index 0 must win. Class index 1 wins on the right.

## Tested changes

- `raw`: Use the incoming double instead of the binary32-rounded value. The split proof should reject the change. `50.000001` is a witness.
- `strict`: Change `<=` to `<`. Exact equality at `50.0` must still route left.
- `overflow`: Replace the conjunction of finiteness checks with a disjunction. A finite double that narrows to infinity should be rejected.
- `threshold`: Move only the native threshold down one binary64 step. The checked split should no longer agree with the model.
- `winner`: Return 1 at the tied leaf. The independent score scan should still select 0.
- `paired`: Move the threshold one step down in both the model specification and native code. The altered tree **should** verify. The source audit against the original snapshot must reject it; the original scikit-learn and changed executable predictions at `50.000001` must differ. This is not a proof rejection.

A compiler crash, unrelated error, misspelled symbol or timeout is not a proof rejection. Preserve the diagnostic and obligation for each control. Require successful restored verification, identical artifact hash and full native replay before counting any of them.

## Local evidence, December 20, 2026

Rechecked `//predict:predict` with `checked=off` against upstream `3237c1496bb7566637d2bacf51c67d8c984d4e56`. The baseline and restored binaries both passed 32 native replays and matched their respective verdicts. Their shared SHA-256 was `1022527a08345ba0cb3a2e7d5edb11c64b32f95055656963a5bcd81bc2bec145`.

Five changes failed at the intended proof. The matcher checks the first compiler error, exact proof location and named obligation:

- `raw` and `strict`: `Features.antt:64:5`, `features-go_left-ensures-as-written`. The expected and supplied types differed at the observed input and comparison respectively.
- `overflow`: `Features.antt:54:5`, `features-admitted-ensures-as-written`. The two conditions differed at OR versus AND.
- `threshold`: `Nodes.antt:51:19`, `nodes-node_0-ensures-value`. The branch proof could not establish the altered threshold. A proof search failure is not itself a mathematical counterexample.
- `winner`: `Nodes.antt:45:27`, `nodes-node_1-ensures-value`. The tie required 0, not 1.

In `paired` the wrong model **passed** the linked check for its own modified specification. The independent source audit refused node 0; the altered executable returned index 1 for `50.000001` while the original estimator and restored executable returned index 0. This is why the separate audit matters.
