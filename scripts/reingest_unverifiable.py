"""Repair unverifiable rows from the local corpora (dry-run by default).

An unverifiable row is one whose stored evidence does not name its subject, so
no read-time gate can ever confirm it. For each such row, find a corpus line
that DOES name the subject, re-extract from that line, and -- only when the
extractor produces a row for the same subject -- tombstone the old row and
append the corrected one.

Facts are never deleted, only withdrawn: the tombstone keeps the history, which
is the store's whole point.

    uv run python scripts/reingest_unverifiable.py            # report
    uv run python scripts/reingest_unverifiable.py --apply
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, "ravana/src")
from ravana.language.learned_props import (  # noqa: E402
    _norm_surface, evidence_names_subject, extract, extract_sentence,
    plausible_hypernym)
from ravana.language.proposition_composer import (  # noqa: E402
    _subject_supported, _target_supported)

FILES = ["data/props.jsonl", "data/props_learned.jsonl", "data/props_dep.jsonl"]
CORPORA = glob.glob("data/corpora/*.txt")


def build_index():
    """rare-token -> (path, raw line). Token keyed, so lookup is O(lines with
    that token) instead of a scan of the whole corpus per row."""
    idx = defaultdict(list)
    seen = set()
    for path in CORPORA:
        try:
            with open(path, encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not (20 <= len(ln) <= 600) or (path, ln) in seen:
                        continue
                    seen.add((path, ln))
                    for tok in set(_norm_surface(ln).split()):
                        idx[tok].append((path, ln))
        except OSError:
            continue
    return idx


def _forms(subject: str):
    """Plural/singular variants. Measured: "risks" never matched the corpus line
    "Risk is ..." and 90% of repairable rows were missed for that reason alone."""
    out = []
    for w in _norm_surface(subject).split():
        out.append(w)
    if out:
        last = out[-1]
        if last.endswith("ies") and len(last) > 4:
            out.append(" ".join(out[:-1] + [last[:-3] + "y"]))
        elif last.endswith("s") and len(last) > 3:
            out.append(" ".join(out[:-1] + [last[:-1]]))
    return out


#: Closed-class words that became graph nodes. Repairing them would store facts
#: about "cannot" and "which"; they are not concepts.
_FUNC_SUBJECTS = frozenset({
    "cannot", "could", "would", "should", "which", "there", "these", "those",
    "this", "that", "what", "when", "where", "while", "about", "being",
})


def _opens_with(form: str, raw: str, window: int = 4) -> bool:
    """Is the subject the GRAMMATICAL subject of the line?

    Corpus lines are "term\tSentence", so the sentence subject sits at index 0
    or 1 of the normalised tokens. A window of four was too loose: "policies"
    matched "the policy implications of this statement" (index 2) and the repair
    stored "policies is_a policy implications" -- a falsehood created while
    fixing an unverifiable row.
    """
    toks = _norm_surface(raw).split()
    f = _norm_surface(form).split()
    if not f or not toks:
        return False
    n = len(f)
    head = " ".join(toks[:2 + n])
    return head.startswith(" ".join(f)) or (
        n <= 2 and " ".join(toks[1:1 + n]) == " ".join(f))


def find_line(idx, subject: str):
    forms = _forms(subject)
    if not forms:
        return None
    # Probe with the rarest (longest) content token: fewest candidates.
    toks = sorted({t for f in forms for t in f.split()}, key=len, reverse=True)
    for tok in toks:
        for path, raw in idx.get(tok, [])[:400]:
            for f in forms:
                # The line must be ABOUT the subject, not merely mention it:
                # measured, "languages" matched a line about writing and the
                # repair would have stored "languages is_a structured system"
                # extracted from the writing sentence -- a new falsehood in the
                # name of fixing one.
                # STRICT for a rewrite: the subject must OPEN the line (within
                # its first four tokens). A mention anywhere in the opening
                # windows was not enough -- measured, "languages" was rewritten
                # from a line about writing, which would have added a new
                # falsehood while fixing one.
                if _opens_with(f, raw) and _subject_supported(f, raw):
                    return path, raw
    return None


def _retract_bad_rewrites(apply: bool) -> None:
    bad = 0
    plan = []
    for path in FILES:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("retracted") or "+reingest" not in (e.get("source") or ""):
                    continue
                tgt = e.get("target") or ""
                ev = e.get("evidence") or ""
                _subj_ok = any(evidence_names_subject(f, ev)
                               for f in _forms(e.get("subject") or ""))
                if (not _subj_ok) or (e.get("relation") == "is_a" and not (
                        plausible_hypernym(tgt) and _target_supported(tgt, ev))):
                    plan.append((path, e))
                else:
                    continue
                bad += 1
    print(f"bad rewrites={bad} apply={apply}")
    for path, e in plan[:6]:
        print(f"  {e.get('subject','')[:18]:20} -> {(e.get('target') or '')[:24]}")
    if not apply or not plan:
        return
    by_file = defaultdict(list)
    for path, e in plan:
        by_file[path].append(e)
    for path, items in by_file.items():
        with open(path, "a", encoding="utf-8") as fh:
            for e in items:
                tomb = dict(e)
                tomb["retracted"] = True
                tomb["retraction_reason"] = "reingest target unsupported"
                fh.write(json.dumps(tomb) + "\n")
    print(f"retracted {len(plan)} bad rewrites")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify-created", action="store_true",
                    help="retract rows this script previously wrote that fail "
                         "the target-support check")
    args = ap.parse_args()

    if args.verify_created:
        _retract_bad_rewrites(args.apply)
        return

    idx = build_index()
    print(f"corpus lines indexed={len(idx)}")

    plan = []
    for path in FILES:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("retracted"):
                    continue
                subj = (e.get("subject") or "").strip().lower()
                ev = (e.get("evidence") or "").strip()
                if not subj or evidence_names_subject(subj, ev):
                    continue
                if subj in _FUNC_SUBJECTS:
                    continue
                hit = find_line(idx, subj)
                if not hit:
                    continue
                src_path, raw = hit
                fixed = []
                _ok_forms = {_norm_surface(f) for f in _forms(subj)} | {
                    _norm_surface(subj)}
                # `extract` (definition frames) is much more productive than
                # `extract_sentence` on corpus lines: measured on a sample, the
                # general extractor recovered a row for the right subject in
                # 36 of 708 findable rows, because it requires a known verb and
                # a well-formed NP. Definition frames handle "X is a Y", which is
                # what these corpus lines are.
                # Use the form of the subject that the corpus line actually
                # spells ("system", not the stored plural "systems"), or the
                # corrected row is itself unverifiable and will be gated again
                # on every read.
                _line_form = next(
                    (f for f in _forms(subj) if evidence_names_subject(f, raw)),
                    subj)
                for r2, t2 in extract(_line_form, raw):
                    if r2 == "is_a" and not plausible_hypernym(t2):
                        continue
                    # Identity needs the target supported too, or the rewrite
                    # trades an unverifiable row for a false one: measured,
                    # "policies is_a policy implications" came from a line whose
                    # opening merely contained the word "policy".
                    if r2 == "is_a" and not _target_supported(t2, raw):
                        continue
                    fixed.append((_line_form, r2, t2))
                for s2, r2, t2 in extract_sentence(raw):
                    if _norm_surface(s2) not in _ok_forms:
                        continue
                    if r2 == "is_a" and not plausible_hypernym(t2):
                        continue
                    if (_line_form, r2, t2) not in fixed:
                        fixed.append((s2, r2, t2))
                if fixed:
                    plan.append((path, e, raw, fixed))
                if args.limit and len(plan) >= args.limit:
                    break
            if args.limit and len(plan) >= args.limit:
                break   # global cap: without this the next file re-fills the plan

    print(f"repairable rows={len(plan)} apply={args.apply}")
    for path, e, raw, fixed in plan[:10]:
        print(f"  {e.get('subject','')[:20]:22} {e.get('relation','')[:10]:11} "
              f"{(e.get('target') or '')[:20]:22} <- {raw[:54]}")

    if not args.apply or not plan:
        return
    import datetime
    import shutil
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    bdir = os.path.join("data", f"backup_{stamp}")
    os.makedirs(bdir, exist_ok=True)
    for path in FILES:
        if os.path.exists(path):
            shutil.copy2(path, os.path.join(bdir, os.path.basename(path)))
    print(f"backup -> {bdir}")
    by_file = defaultdict(list)
    for path, e, raw, fixed in plan:
        by_file[path].append((e, raw, fixed))
    written = 0
    for path, items in by_file.items():
        with open(path, "a", encoding="utf-8") as fh:
            for e, raw, fixed in items:
                tomb = dict(e)
                tomb["retracted"] = True
                tomb["retraction_reason"] = "evidence did not name subject; re-ingested"
                fh.write(json.dumps(tomb) + "\n")
                for s2, r2, t2 in fixed:
                    fh.write(json.dumps({
                        "subject": s2, "relation": r2, "target": t2,
                        "evidence": raw[:300],
                        "source": (e.get("source") or "corpus") + "+reingest",
                    }) + "\n")
                written += 1
    print(f"applied: {written} rows retracted and rewritten")


main()
