"""Learning must work on an EMPTY store, not just on a populated one.

"It works on my data" is not "it works". Every earlier taxonomy result was measured
against a store that already held the edges, so the pipeline could have been broken
for a first run and nobody would have seen it — and it was, three times over:

  * LearnedProps' RAVANA_DATA_DIR branch called a method that does not exist
    (`_load`), so constructing the store raised AttributeError inside a bare except;
  * `extract_sentence` was never imported in web_learning, so the targeted
    hypernym path raised NameError inside a bare except;
  * a fetch that taught nothing consumed the turn's budget.

This test runs the whole loop in a SUBPROCESS with RAVANA_DATA_DIR pointed at a temp
directory, so the store really is empty and no in-process state can leak in.
"""
import os
import subprocess
import sys
import textwrap
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_SCRIPT = textwrap.dedent("""
    import os, sys, tempfile
    root = tempfile.mkdtemp(prefix="ravana_fresh_test_")
    os.environ["RAVANA_DATA_DIR"] = root
    os.chdir(root)
    P = {root!r}
    for d in ("ravana-v2/src", "ravana/src", "ravana_ml/src"):
        sys.path.insert(0, os.path.join(P, d))
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="_t")
    eng.process_turn("hello")
    eng.process_turn("i have an axolotl named bloop")
    lp = eng._learned_props
    print("ISA_AXOLOTL", lp.targets_for("axolotl", "is_a"))
    print("ISA_SALAMANDER", lp.targets_for("salamander", "is_a"))
    print("ASK_AMPHIBIAN", eng.process_turn("what is my amphibian called?")[:90])
""").format(root=_ROOT)


def _run():
    out = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True,
                         text=True, timeout=600, cwd=_ROOT)
    return out.stdout + out.stderr


@pytest.mark.skipif(
    os.environ.get("RAVANA_OFFLINE") == "1",
    reason="Requires live web learning on an empty store (RAVANA_OFFLINE=1)",
)
def test_a_fresh_store_learns_and_recalls_two_hops():
    text = _run()
    assert "ISA_AXOLOTL" in text, text[-1500:]
    # one hop: the named entity teaches what kind of thing it is
    assert "species of mole salamander" in text, text[-1500:]
    # two hops: the recursion taught the parent's parent
    assert "group of amphibians" in text, text[-1500:]
    # and the recall that needs two hops works
    assert "bloop" in text.split("ASK_AMPHIBIAN")[-1], text[-800:]
