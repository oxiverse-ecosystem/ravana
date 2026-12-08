"""Task 4a falsifier: per-occurrence frequent frames vs the static lexicon.

Preregistered in `docs/investigations/POS_INDUCTION_TRIAL.md` § "Task 4a
preregistration" before this script was run or the gold labels were read
by the inducer (it never sees them):

- Inducer: `ravana.language.frequent_frames.FrequentFrameInducer` with
  module defaults, observing every tracked `docs/**/*.md` +
  `ravana/src/**/*.py` sequence, unlabeled.
- Hand-checked set: `scripts/frequent_frame_handchecked.json` — stride-
  sampled occurrences of form/run/change/split in docs prose, labelled
  noun/verb/other by reading each context (single annotator, blind to
  inducer output). `other` is excluded from the primary metric.
- Split: within each word × gold cell, occurrences alternate
  calibration/eval in corpus order.
- Mapping: category → majority gold on calibration only; ties and
  categories unseen in calibration are unassigned.
- Baseline: `classify_word_pos` seed logic (`ravana/chat/constants.py`),
  the logic `_build_concept_pos` implements. No engine is booted.
- Primary: pooled eval accuracy over the four words must exceed the
  static baseline, with unassigned counting as incorrect.

No threshold tuning: defaults are the module defaults, fixed by the
preregistration.
"""
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "ravana", "src"))

from ravana.language.frequent_frames import FrequentFrameInducer, split_sequences  # noqa: E402
from ravana.chat.constants import classify_word_pos  # noqa: E402

WORDS = ["form", "run", "change", "split"]


def tracked_corpus_files():
    out = subprocess.run(
        ["git", "-C", REPO, "ls-files", "-z", "docs", "ravana/src"],
        capture_output=True, text=True, check=True,
    ).stdout
    return sorted(
        f for f in out.split("\0")
        if f.endswith(".md") or f.endswith(".py")
    )


def main():
    data = json.load(
        open(os.path.join(REPO, "scripts", "frequent_frame_handchecked.json"),
             encoding="utf-8")
    )
    for rec in data:
        assert rec["tokens"][rec["token_index"]] == rec["word"], rec["id"]

    files = tracked_corpus_files()
    inducer = FrequentFrameInducer()  # preregistered defaults
    for rel in files:
        text = open(os.path.join(REPO, rel), encoding="utf-8",
                    errors="replace").read()
        for seq in split_sequences(text):
            inducer.observe_tokens(seq)
    print("corpus: %d tracked files, %d tokens, %d sequences"
          % (len(files), inducer.tokens_seen, inducer.sequences_seen))
    print("frequent frames: %d (min_frame_count=%d, min_frame_members=%d)"
          % (len(inducer.frequent_frames()),
             inducer.min_frame_count, inducer.min_frame_members))

    # Calibration/eval split: alternate within each word x gold cell,
    # preserving corpus order (JSON order is corpus order per word).
    cells = defaultdict(list)
    for rec in data:
        if rec["gold"] in ("noun", "verb"):
            cells[(rec["word"], rec["gold"])].append(rec)
    calib, evall = [], []
    for cell in sorted(cells):
        for i, rec in enumerate(cells[cell]):
            (calib if i % 2 == 0 else evall).append(rec)
    excluded = [r for r in data if r["gold"] == "other"]
    print("hand-checked: %d labelled, %d other (excluded), "
          "%d calibration, %d eval"
          % (len(calib) + len(evall), len(excluded), len(calib), len(evall)))

    def category_of(rec):
        return inducer.category_for_occurrence(
            rec["tokens"], rec["token_index"])

    # Category -> gold mapping fitted on calibration only.
    votes = defaultdict(Counter)
    for rec in calib:
        cat = category_of(rec)
        if cat is not None:
            votes[cat][rec["gold"]] += 1
    mapping = {}
    tied = 0
    for cat, counts in votes.items():
        top = counts.most_common()
        if len(top) > 1 and top[0][1] == top[1][1]:
            tied += 1
        else:
            mapping[cat] = top[0][0]
    print("calibration categories seen: %d (mapped %d, tied/unassigned %d)"
          % (len(votes), len(mapping), tied))

    def predict(rec):
        cat = category_of(rec)
        if cat is None:
            return None, None
        return mapping.get(cat), cat

    # Primary metric: pooled eval accuracy; unassigned = incorrect.
    rows = []
    for rec in evall:
        pred, cat = predict(rec)
        baseline = classify_word_pos(rec["word"])
        rows.append({
            "word": rec["word"], "gold": rec["gold"], "pred": pred,
            "baseline": baseline, "cat": cat,
            "ok": pred == rec["gold"],
            "base_ok": baseline == rec["gold"],
        })

    def acc(subset, key):
        return (sum(r[key] for r in subset) / len(subset)) if subset else 0.0

    print("\n%-8s %5s %9s %9s %9s %14s" % ("word", "n", "induced", "static",
                                         "coverage", "assigned-acc"))
    for w in WORDS:
        sub = [r for r in rows if r["word"] == w]
        assigned = [r for r in sub if r["pred"] is not None]
        print("%-8s %5d %9.4f %9.4f %9.4f %14.4f" % (
            w, len(sub), acc(sub, "ok"), acc(sub, "base_ok"),
            len(assigned) / len(sub) if sub else 0.0,
            acc(assigned, "ok")))
    assigned_all = [r for r in rows if r["pred"] is not None]
    frame_assigned = [r for r in rows if r["cat"] is not None]
    print("%-8s %5d %9.4f %9.4f %9.4f %14.4f" % (
        "POOLED", len(rows), acc(rows, "ok"), acc(rows, "base_ok"),
        len(assigned_all) / len(rows) if rows else 0.0,
        acc(assigned_all, "ok")))
    print("frame-assigned (before mapping): %d/%d = %.4f"
          % (len(frame_assigned), len(rows),
             len(frame_assigned) / len(rows) if rows else 0.0))
    print("per-class eval counts: %s"
          % dict(sorted(Counter(r["gold"] for r in rows).items())))

    passed = acc(rows, "ok") > acc(rows, "base_ok")
    print("\nVERDICT: %s (induced %.4f vs static %.4f, n=%d)"
          % ("PASS" if passed else "FAIL", acc(rows, "ok"),
             acc(rows, "base_ok"), len(rows)))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
