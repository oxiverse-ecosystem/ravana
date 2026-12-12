"""Read a subject from several independent sources and let them corroborate.

Why this is the lever
---------------------
Three separate measurements said the same thing: a single page read twice yields mostly
`is_a` + `has_property`, so no subject accumulates >=2 substantive durable facts and
retrieval has nothing to say. Corroboration is what every classical system used to turn
cheap extraction into precision (URNS' (k, n) likelihood; Snowball's per-pattern
pos/(pos+neg); DIPRE's >=2 independent seeds).

Sources, deliberately heterogeneous so an error in one does not repeat in another:
  1. en.wikipedia REST summary
  2. simple.wikipedia REST summary  (different editors, simpler sentences)
  3. the local corpus definition     (offline, independent of Wikipedia)

The pipeline's `cross_source` feature is what records agreement: two sources naming the
same target head for the same (subject, relation) is evidence, and it raises confidence
without needing a second read of the same page.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from typing import Dict, List, Tuple

PROJ_ENV = "RAVANA_CORPUS"
_DEFAULT_CORPUS = "data/corpora/grounded_descriptions.txt"


def _wiki(title: str, lang: str) -> str:
    url = ("https://%s.wikipedia.org/api/rest_v1/page/summary/%s"
           % (lang, urllib.parse.quote(title)))
    req = urllib.request.Request(url, headers={"User-Agent": "ravana-learn/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return (json.loads(r.read().decode("utf-8")).get("extract") or "").strip()
    except Exception:
        return ""


def _corpus() -> Dict[str, str]:
    out: Dict[str, str] = {}
    root = os.environ.get("RAVANA_PROJ", "")
    path = os.path.join(root, _DEFAULT_CORPUS) if root else ""
    if not path or not os.path.exists(path):
        here = os.path.dirname(os.path.abspath(__file__))
        for _ in range(8):
            cand = os.path.join(here, _DEFAULT_CORPUS)
            if os.path.exists(cand):
                path = cand
                break
            parent = os.path.dirname(here)
            if parent == here:
                break
            here = parent
    try:
        for line in open(path, encoding="utf-8", errors="ignore"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                out[parts[0].strip().lower()] = parts[1].strip()
    except OSError:
        pass
    return out


def gather(subject: str, min_words: int = 25) -> List[Tuple[str, str]]:
    """(source_id, text) pairs that actually contain something, best-effort."""
    subj = subject.strip().lower()
    out: List[Tuple[str, str]] = []
    for lang in ("en", "simple"):
        t = _wiki(subj, lang)
        if len(t.split()) >= min_words:
            out.append(("wikipedia:%s" % lang, t))
    local = _corpus().get(subj, "")
    if len(local.split()) >= 8:
        out.append(("corpus:local", local))
    return out


def target_head(target: str) -> str:
    toks = [t for t in (target or "").lower().split()
            if t not in {"the", "a", "an", "of", "and", "or", "to", "in", "with",
                         "its", "their"}]
    return toks[-1] if toks else ""
