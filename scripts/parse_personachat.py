"""Convert PersonaChat into the corpus JSONL format used by the induction scripts.

Why PersonaChat: S3 measured a REGISTER mismatch -- frames learned from an encyclopedia
gave `paint -> employment 0.56` and `have -> location 0.43`, because those texts talk
*about* things. A conversation uses the same predicate to DISCLOSE something about a
speaker (`I've been painting sunrises`, `I have two kids`). PersonaChat is built from
exactly that speech act, so it is the natural test of whether the mismatch is the cause.

Two record kinds are emitted, both with provenance:

  {"kind": "utterance", "speaker": "...", "text": "...", ...}
  {"kind": "persona",   "speaker": "...", "text": "...", ...}

Persona sentences are first-person self-descriptions; they are the closest available
supervision for the (owner, attribute, value) slots the memory layer needs.

Usage:
    uv run python scripts/parse_personachat.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(
        ROOT, "data", "corpora", "dialogue", "personachat_self_original.json"))
    ap.add_argument("--out", default=os.path.join(
        ROOT, "data", "corpora", "dialogue", "personachat.jsonl"))
    args = ap.parse_args()

    if not os.path.exists(args.src):
        print(f"missing {args.src}")
        return 2
    data = json.load(open(args.src, encoding="utf-8"))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    n_utt = n_pers = tokens = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for split, dialogues in data.items():
            for di, dlg in enumerate(dialogues):
                personas = dlg.get("personality") or []
                for pi, p in enumerate(personas):
                    t = (p or "").strip()
                    if not t:
                        continue
                    out.write(json.dumps({
                        "kind": "persona", "split": split, "dialogue": di,
                        "speaker": "persona", "text": t,
                        "source": "personachat", "url": "https://parl.ai/projects/personachat/",
                        "fetched_at": now, "sha1": hashlib.sha1(t.encode()).hexdigest(),
                        "tokens": len(t.split())}, ensure_ascii=False) + "\n")
                    n_pers += 1
                    tokens += len(t.split())
                for u in dlg.get("utterances") or []:
                    cands = u.get("candidates") or [""]
                    t = (cands[-1] or "").strip()      # last candidate = the true reply
                    if not t:
                        continue
                    out.write(json.dumps({
                        "kind": "utterance", "split": split, "dialogue": di,
                        "speaker": "persona", "text": t,
                        "source": "personachat", "url": "https://parl.ai/projects/personachat/",
                        "fetched_at": now, "sha1": hashlib.sha1(t.encode()).hexdigest(),
                        "tokens": len(t.split())}, ensure_ascii=False) + "\n")
                    n_utt += 1
                    tokens += len(t.split())
        out.flush()
    print(f"persona sentences: {n_pers:,}")
    print(f"utterances       : {n_utt:,}")
    print(f"tokens           : {tokens:,}")
    print(f"written          : {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
