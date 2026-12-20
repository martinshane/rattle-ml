"""Generate a specialized Rattle predictor and its independent AnTT model.

The caller supplies a validated rattle-ml/1 snapshot and the predict/
directory containing the handwritten files.

Only three generated files are written.
"""

from pathlib import Path


def _word(bits: str) -> str:
    """Preserve the original binary64 word, including the sign of zero."""
    if type(bits) is not str or len(bits) != 16:
        raise ValueError("expected a binary64 word")
    value = int(bits, 16)
    if bits != f"{value:016x}" or value < 0 or value >= 2**64:
        raise ValueError("expected canonical lowercase uint64 hex")
    if ((value >> 52) & 0x7ff) == 0x7ff:
        raise ValueError("nonfinite model word")
    return "0x" + bits


def _limits(tree: dict) -> None:
    """Generation limits in addition to the caller's snapshot validation."""
    if tree["format"] != "rattle-ml/1":
        raise ValueError("unsupported model format")

    d = tree["features"]
    k = len(tree["classes"])
    nodes = tree["nodes"]

    if not (1 <= d <= 16 and 1 <= k <= 16 and 1 <= len(nodes) <= 63):
        raise ValueError("model outside generation limits")

    heights = [0] * len(nodes)
    for i in reversed(range(len(nodes))):
        node = nodes[i]
        if "scores" in node:
            if len(node["scores"]) != k or not 0 <= node["winner"] < k:
                raise ValueError("invalid leaf")
            continue

        left, right = node["left"], node["right"]
        if not (i < left < len(nodes) and i < right < len(nodes)):
            raise ValueError("expected forward child references")
        if not 0 <= node["feature"] < d:
            raise ValueError("invalid feature")

        heights[i] = 1 + max(heights[left], heights[right])
        if heights[i] > 6:
            raise ValueError("tree depth exceeds six")


def _model(tree: dict) -> str:
    """Emit model data without using winner or native implementation text."""
    nodes = tree["nodes"]
    blocks = [
        """-- SPDX-License-Identifier: Apache-2.0
-- Generated model data. Do not edit.

from Prim.Native.Nat use ℕ
from Rattle.predict.specs.Semantics use Tree, leaf, split
from std.List use [], ◌∷◌""",
        f"abbrev pub feature_count : ℕ\nfeature_count = {tree['features']:d}",
        f"abbrev pub class_count : ℕ\nclass_count = {len(tree['classes']):d}",
    ]

    for i in reversed(range(len(nodes))):
        node = nodes[i]
        if "scores" in node:
            words = [_word(s) for s in node["scores"]]
            tail = "[ " + ", ".join(words[1:]) + " ]" if len(words) > 1 else "[]"
            expression = f"leaf {words[0]} {tail}"
        else:
            expression = (
                f"split {node['feature']:d} {int(_word(node['threshold']), 16)} "
                f"tree_{node['left']:d} tree_{node['right']:d}"
            )
        blocks.append(
            f"unfoldable pub tree_{i} : Tree\n"
            f"tree_{i} = {expression}"
        )

    return "\n\n".join(blocks) + "\n"


def _function(name: str, result: str, post: str, body: list[str],
              *, public: bool = False, bounded: bool = False) -> str:
    visibility = "pub(crate) " if public else ""
    lines = [
        "#[total]",
        f"{visibility}fn {name}(input: &[u8]) -> {result}",
        "    requires { length input.now ≡ specs.width }",
        f"    ensures {{ result ≡ {post} }}",
    ]
    if bounded:
        lines.append("    ensures bounded { result < specs.class_count }")
    lines.append("{")
    lines.extend("    " + line for line in body)
    lines.append("}")
    return "\n".join(lines)


def _source(tree: dict) -> str:
    """Specialize validation and traversal to constant byte offsets."""
    d = tree["features"]
    nodes = tree["nodes"]

    blocks = [
        """// SPDX-License-Identifier: Apache-2.0
// Generated specialized inference code. Do not edit.

use crate::features::{admitted, decode, go_left};""",
        f"pub(crate) const WIDTH: usize = {8 * d};",
        _function(
            "prefix_0", "bool", "specs.valid_prefix 0 input.now",
            ["true"],
        ),
    ]

    # Each function proves one additional feature is admitted.
    # Eager boolean conjunction avoids a branch join at every column.
    for j in range(d):
        blocks.append(_function(
            f"prefix_{j + 1}", "bool",
            f"specs.valid_prefix {j + 1} input.now",
            [f"admitted(decode(input, {8 * j})) & prefix_{j}(input)"],
        ))

    blocks.append(_function(
        "valid", "bool",
        "specs.valid_prefix specs.feature_count input.now",
        [f"prefix_{d}(input)"],
        public=True,
    ))

    # Every child has a larger snapshot index, so emit children first.
    for i in reversed(range(len(nodes))):
        node = nodes[i]

        if "scores" in node:
            body = [f"{node['winner']:d}"]
        else:
            offset = 8 * node["feature"]
            threshold = _word(node["threshold"])
            left, right = node["left"], node["right"]
            body = [
                f"let x = decode(input, {offset});",
                f"let hit = go_left(x, {threshold}u64);",
                (f"if hit {{ node_{left:d}(input) }} "
                f"else {{ node_{right:d}(input) }}"),
            ]

        blocks.append(_function(
            f"node_{i}", "u8",
            f"specs.evaluate specs.tree_{i} input.now",
            body,
            public=(i == 0),
            bounded=True,
        ))

    return "\n\n".join(blocks) + "\n"


def _proofs(tree: dict) -> str:
    """Give each node its own checked functional proof obligation."""
    nodes = tree["nodes"]
    names = [f"tree_{i}" for i in range(len(nodes))]
    imports = ", ".join(["feature_count", "class_count", *names])

    blocks = [
        f"""-- SPDX-License-Identifier: Apache-2.0
-- Generated proof answers. Do not edit.

from RattleGenerated.Prelude use ThisTarget
mod Nodes {{𝓁}} ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use suc, ℕ, ◌*◌
use Rattle.predict.crate.needs {{𝓁}} as needs
from Rattle.predict.specs.Semantics use
    admitted, decode, evaluate, shaped, valid_prefix
from Rattle.predict.specs.Model use
    {imports}
from std.Bool use true, ◌&&◌
from std.List use List
from std.Logic use inl, inr
from std.Path use refl, ◌≡◌""",

        # Check feature indices and score-vector arities independently
        # of the generated executable's node contracts.
        f"""pub model_shape : shaped feature_count class_count tree_0 ≡ true
unfolding {' '.join(names)}
model_shape = refl""",

        """-- ---- One column of validation

prefix_step : (j : ℕ) (input : List ℕ)
    → valid_prefix (suc j) input
      ≡ (admitted (decode input (8 * j)) && valid_prefix j input)
unfolding valid_prefix
prefix_step j input = refl""",

        """pub nodes-prefix_0-returns : needs.nodes-prefix_0-returns-goal
unfolding valid_prefix
nodes-prefix_0-returns it = refl""",
    ]

    for j in range(tree["features"]):
        goal = f"nodes-prefix_{j + 1}-returns"
        blocks.append(
            f"pub {goal} : needs.{goal}-goal\n"
            f"{goal} it = grind_qf (prefix_step {j} it.args.input.now)"
        )

    blocks.append("-- ---- Structural evaluation of each subtree")

    for i in reversed(range(len(nodes))):
        node = nodes[i]
        goal = f"nodes-node_{i}-returns"

        if "scores" in node:
            # The literal returned by the native body must reduce to
            # first_max on the independent score vector.
            blocks.append(
                f"pub {goal} : needs.{goal}-goal\n"
                f"unfolding evaluate tree_{i}\n"
                f"{goal} it = refl"
            )
        else:
            # Only this node opens. The children remain opaque and
            # their equations are supplied by their call contracts.
            blocks.append(
                f"pub {goal} : needs.{goal}-goal\n"
                f"unfolding evaluate tree_{i}\n"
                f"{goal} it =\n"
                "    elim it.if-hit.branch [\n"
                "      | inl way ↦ grind_qf\n"
                "      | inr way ↦ grind_qf\n"
                "    ]"
            )

            bound = goal + "-clause-bounded"
            blocks.append(
                f"pub {bound} : needs.{bound}-goal\n"
                f"{bound} it =\n"
                "    elim it.if-hit.branch [\n"
                "      | inl way ↦ grind_qf\n"
                "      | inr way ↦ grind_qf\n"
                "    ]"
            )

    return "\n\n".join(blocks) + "\n"


def generate(tree: dict, target: Path) -> None:
    """Write exactly the three generated files into an existing crate."""
    _limits(tree)
    target = Path(target)

    # Finish rendering before changing any generated file.
    outputs = (
        ("src/nodes.rt", _source(tree)),
        ("specs/Model.antt", _model(tree)),
        ("proofs/Nodes.antt", _proofs(tree)),
    )

    for relative, _ in outputs:
        if not (target / relative).parent.is_dir():
            raise FileNotFoundError((target / relative).parent)

    for relative, contents in outputs:
        (target / relative).write_text(
            contents, encoding="utf-8", newline="\n"
        )
