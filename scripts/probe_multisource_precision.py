"""P31d: does multi-source AGREEMENT fix precision?

Finding that forces this test: the dependency extraction has zero redundancy
(every subject has exactly one definition), so its facts cannot be corroborated and
per-relation precision ranges 0.33 (is_a) to 0.83 (border_to). Gating by relation
would strip the big buckets and leave coverage where it started.

Hypothesis: a fact asserted by TWO independent sources is far more likely true than a
fact from one. This fetches en.wikipedia and simple.wikipedia summaries for the same
subjects, extracts with the same code, and keeps only pairs both sources agree on.

Bars:
  S1 pairs supported by >=2 sources: precision >=0.80 (judged on the printed sample)
  S2 at least 2 such pairs per subject on average, or the filter is useless
"""
import json
import sys
import urllib.request

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")
sys.path.insert(0, PROJ + "/scripts")

from extract_props_dep import relations_for  # noqa: E402

SUBJECTS = ["water", "gravity", "star", "photosynthesis", "volcano",
            "antibiotic", "democracy", "photosynthesis", "rain", "moon"]


def summary(title, lang="en"):
    url = ("https://%s.wikipedia.org/api/rest_v1/page/summary/%s"
           % (lang, urllib.parse.quote(title)))
    req = urllib.request.Request(url, headers={"User-Agent": "ravana-research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode("utf-8"))
        return d.get("extract") or ""
    except Exception as e:
        return ""


def main():
    import urllib.parse  # noqa: F401  (used inside summary)
    out = []
    agreed_total = 0
    for subj in dict.fromkeys(SUBJECTS):
        a = summary(subj)
        b = summary(subj, "simple")
        ra = set((r, t.lower()) for r, t in relations_for(subj, a)) if a else set()
        rb = set((r, t.lower()) for r, t in relations_for(subj, b)) if b else set()
        both = sorted(ra & rb)
        agreed_total += len(both)
        out.append({"subject": subj, "en_chars": len(a), "simple_chars": len(b),
                    "only_en": len(ra - rb), "agreed": both})
        print("=== %s  (en %d chars, simple %d chars) agreed=%d" %
              (subj, len(a), len(b), len(both)))
        for rel, tgt in both:
            print("    %-16s %s" % (rel, tgt[:60]))
    print()
    print(json.dumps({"S2_agreed_total": agreed_total,
                      "S2_per_subject": round(agreed_total / len(out), 2),
                      "S2_pass": agreed_total / len(out) >= 2}, indent=1))


if __name__ == "__main__":
    main()
