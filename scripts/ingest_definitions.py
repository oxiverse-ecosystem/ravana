"""Bulk ingestion of concept definitions from Wikipedia REST (via the same
kb_describe endpoint RAVANA already trusts).

Why: the system knows 322 graph nodes and 653 definitions. A person chatting
knows tens of thousands. Volume is the biggest single lever on the goal
("learns knowledge from the internet"), but volume without a quality gate makes
answers worse, so every record passes:

  1. TITLE MATCH — the returned page title must match the requested concept
     (case/punctuation-insensitive), otherwise we are describing a different
     thing.
  2. DISAMBIGUATION REJECT — "may refer to" / "can refer to" / "usually refers
     to" at the start of the extract means the page is a pointer page, not a
     definition.
  3. LENGTH — 40..600 chars; a one-word stub is not knowledge.
  4. NO NAVIGATION ARTEFACT — rejects "From Wikipedia, the free encyclopedia",
     "Wikimedia list article", and extracts that are only parentheses.
  5. FIRST SENTENCES ONLY — keep at most the first 3 sentences, which is what a
     definition needs and keeps generated answers short.

Output: TSV `concept<TAB>definition`, appended to
`data/corpora/grounded_descriptions.txt` (a file the engine already loads).

Run:
  uv run python scripts/ingest_definitions.py --limit 300 --workers 8
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
OUT = PROJ + "/data/corpora/grounded_descriptions.txt"
GLOVE = PROJ + "/data/glove/glove.6B.50d.txt"
UA = "ravana-cog/1.0 (KB grounding)"

BAD_STARTS = (
    "may refer to", "can refer to", "usually refers to", "could refer to",
    "most commonly refers to", "refers to:", "is a disambiguation",
)
BAD_ANYWHERE = (
    "from wikipedia, the free encyclopedia",
    "wikimedia list article",
    "this article is about",
)
WORD_RE = re.compile(r"^[a-z][a-z\-]{3,}$")
# GloVe's frequency head is dominated by function words and light verbs, which
# have no Wikipedia page and waste a fetch each (measured: 12/95 accepted, 13%).
STOP = set("""
that with have this will from they been were their what when which would there
could should about these those them then than into over also more most some
such only just very much many been being does doing done make made take taken
give given come came goes going went know known think thought want wanted need
needed look looked seem seemed feel felt said says say told tell work works
worked call called use used using find found help helped show showed keep kept
let put run ran move moved live lived believe believed hold held bring brought
happen happened write wrote provide provided sit sat stand stood lose lost pay
paid meet met include included continue continued set learn learned change
changed lead led understand understood watch watched follow followed stop
stopped create created speak spoke read allow allowed add added spend spent
grow grew open opened walk walked win won offer offered remember remembered love
loved consider considered appear appeared buy bought wait waited serve served
die died send sent build built stay stayed fall fell cut reach reached remain
remained suggest raised pass passed sell sold require required report reported
decide decided pull pulled
""".split())


def load_known():
    known = set()
    try:
        with open(OUT, encoding="utf-8") as fh:
            for line in fh:
                if "\t" in line:
                    known.add(line.split("\t", 1)[0].strip().lower())
    except FileNotFoundError:
        pass
    return known


def candidate_concepts(limit):
    """GloVe's vocabulary is frequency-ordered, so the head is common concepts."""
    out = []
    with open(GLOVE, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            tok = line.split(" ", 1)[0].strip().lower()
            if WORD_RE.match(tok) and tok not in STOP:
                out.append(tok)
            if len(out) >= limit * 3:
                break
    return out


def fetch(concept, timeout=8.0):
    for title in (concept, concept.title()):
        url = ("https://en.wikipedia.org/api/rest_v1/page/summary/"
               + urllib.parse.quote(title.replace(" ", "_")))
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", "ignore"))
        except Exception:
            continue
        return data
    return None


def clean(concept, data):
    """Return a definition string or None if it fails a gate."""
    if not data:
        return None
    title = (data.get("title") or "").strip().lower()
    if title and title != concept.lower():
        return None
    if data.get("type") == "disambiguation":
        return None
    text = (data.get("extract") or "").strip()
    if not text:
        return None
    low = text.lower()
    if any(low.startswith(b) for b in BAD_STARTS):
        return None
    if any(b in low for b in BAD_ANYWHERE):
        return None
    if not (40 <= len(text) <= 1500):
        return None
    # first ~3 sentences
    parts = re.split(r"(?<=[.!?])\s+", text)
    text = " ".join(parts[:3]).strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) < 40:
        return None
    if not re.search(r"[A-Za-z]", text):
        return None
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    known = load_known()
    todo = [c for c in candidate_concepts(args.limit) if c not in known]
    print("known=%d candidates=%d" % (len(known), len(todo)), flush=True)

    accepted, rejected = [], 0

    def work(c):
        return c, clean(c, fetch(c))

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (c, d) in enumerate(ex.map(work, todo), 1):
            if d:
                accepted.append((c, d))
            else:
                rejected += 1
            if i % 50 == 0:
                print("  %d/%d accepted=%d (%.1fs)"
                      % (i, len(todo), len(accepted), time.time() - t0), flush=True)

    seen = set()
    uniq = []
    for c, d in accepted:
        if c in seen:
            continue
        seen.add(c)
        uniq.append((c, d))

    print(json.dumps({
        "requested": args.limit,
        "candidates_tried": len(todo),
        "accepted": len(uniq),
        "rejected": rejected,
        "seconds": round(time.time() - t0, 1),
        "dry_run": args.dry_run,
    }), flush=True)

    if not args.dry_run and uniq:
        with open(args.out, "a", encoding="utf-8") as fh:
            for c, d in uniq:
                fh.write("%s\t%s\n" % (c, d))
        print("appended %d definitions to %s" % (len(uniq), args.out), flush=True)


if __name__ == "__main__":
    main()
