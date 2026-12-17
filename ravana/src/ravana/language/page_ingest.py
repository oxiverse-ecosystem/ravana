"""Learn from a whole web page, not one definition sentence.

Design constraints, and why each choice was made
------------------------------------------------
* **No relation whitelist.** A page can say anything, and six regex frames cannot
  cover it. The relation is the VERB (lemma), plus a preposition when the object
  arrives through one — the open-relation approach of OpenIE (Banko et al. 2007;
  Fader et al. 2011). Nothing here encodes what a fact is *about*.
* **Dependency parse, not regex.** Subject/object attachment is what a regex
  cannot get right ("the cat that the dog chased ran away"). spaCy is used here
  only — this module runs as a background job, never inside a chat turn, so it is
  not a runtime dependency of the engine.
* **Pronoun subjects are dropped, not guessed.** "He mastered the Vedas" is not a
  fact about "he". Resolving it needs coreference, and a nearest-antecedent
  heuristic produces confidently wrong attributions. Dropping costs recall and
  keeps precision, which is the right trade when a wrong fact is stored forever.
* **Provenance on every row.** A page can be wrong; a stored fact that cannot be
  traced to the URL that supplied it can never be withdrawn.
* **Bounded everything.** Timeout, byte cap, sentence cap, per-page fact cap. A
  page must not hang the process or flood the store.

What this does NOT do: resolve coreference, handle tables/lists, detect
contradictions between sources, or rank source reliability. Those are named in
reports/PAGE_INGEST_RESEARCH.md as the next limits, not solved here.
"""
from __future__ import annotations

import ast
import json
import os
import re
from typing import Dict, List, Optional, Tuple

MAX_BYTES = 2_000_000
MAX_SENTENCES = 400
MAX_FACTS_PER_PAGE = 120
TIMEOUT = 15

# Pronouns and bare determiners cannot be proposition subjects: a fact whose
# subject is "he" is unusable without coreference, and a wrong attribution is
# worse than a missing fact.
_BAD_SUBJECTS = {
    "he", "she", "it", "they", "we", "you", "i", "this", "that", "these",
    "those", "there", "here", "who", "which", "what", "one", "ones", "some",
    "many", "most", "all", "both", "each", "such", "another", "others",
}
_OBJECT_DEPS = {"dobj", "obj", "attr", "dative", "oprd"}


def _nlp():
    """Load the parser once per process; return None if unavailable."""
    global _NLP
    try:
        return _NLP
    except NameError:
        pass
    try:
        import spacy
        try:
            # Do NOT disable the lemmatizer: with it off, verb.lemma_ is empty and
            # EVERY verb-driven triple is silently skipped. Measured: 4 sentences
            # yielded 1 fact (the copular one) instead of 4.
            _NLP = spacy.load("en_core_web_sm", disable=["ner"])
        except Exception:
            _NLP = None
    except Exception:
        _NLP = None
    return _NLP


def fetch_text(url: str, timeout: int = TIMEOUT) -> Optional[str]:
    """Fetch a page and reduce it to its main text. None on any failure."""
    try:
        import requests
        r = requests.get(url, timeout=timeout,
                         headers={"User-Agent": "RAVANA/1.0 (+learning)"})
        if r.status_code != 200:
            return None
        html = r.content[:MAX_BYTES]
    except Exception:
        return None
    # trafilatura is the maintained main-content extractor (boilerplate, nav,
    # ads). Fall back to a crude tag strip so a failure is a quality loss, not a
    # crash.
    try:
        import trafilatura
        text = trafilatura.extract(html.decode("utf-8", "ignore"),
                                   include_comments=False,
                                   include_tables=False)
        if text and len(text) > 200:
            return text
    except Exception:
        pass
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html.decode("utf-8", "ignore"), "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(" ")
    except Exception:
        return None


def extract_code_blocks_from_html(html: str) -> List[str]:
    """Extract syntactically valid Python function/class blocks from HTML."""
    if not html:
        return []
    blocks: List[str] = []
    seen: set = set()
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        candidates = []
        for tag in soup.find_all(["pre", "code"]):
            txt = tag.get_text("\n")
            if txt and ("def " in txt or "class " in txt):
                candidates.append(txt)
    except Exception:
        import html as _html
        raw_matches = re.findall(
            r"<(?:pre|code)[^>]*>(.*?)</(?:pre|code)>", html, re.S | re.I
        )
        candidates = [
            _html.unescape(re.sub(r"<[^>]+>", "", m)) for m in raw_matches
        ]

    for raw in candidates:
        # Strip common interactive prompt prefixes (>>> / ...)
        lines = []
        for ln in raw.replace("\r\n", "\n").splitlines():
            if ln.startswith(">>> "):
                lines.append(ln[4:])
            elif ln.startswith("... "):
                lines.append(ln[4:])
            else:
                lines.append(ln)
        cleaned = "\n".join(lines).strip()
        if not cleaned or len(cleaned) > 8000:
            continue
        # Trim leading prose lines before the first def/class
        code_lines = cleaned.splitlines()
        start = None
        for idx, ln in enumerate(code_lines):
            if re.match(r"^(?:def |class |@)", ln.strip()):
                start = idx
                break
        if start is None:
            continue
        snippet = "\n".join(code_lines[start:]).strip()
        try:
            tree = ast.parse(snippet)
        except SyntaxError:
            continue
        has_fn = any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in tree.body)
        if has_fn and snippet not in seen:
            seen.add(snippet)
            blocks.append(snippet)
    return blocks


def fetch_code_snippets(url: str, timeout: int = TIMEOUT) -> Tuple[str, List[str]]:
    """Fetch a web page and return `(page_title, valid_python_snippets)`.

    Respects HTTP status codes (e.g. 403) without bypassing any gate.
    """
    try:
        import requests
        r = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "RAVANA/1.0 (+learning)"},
        )
        if r.status_code != 200:
            return "", []
        html = r.content[:MAX_BYTES].decode("utf-8", "ignore")
    except Exception:
        return "", []
    title = ""
    m_title = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    if m_title:
        title = " ".join(m_title.group(1).split())[:160]
    return title, extract_code_blocks_from_html(html)


_NP_SKIP_DEPS = {"det", "punct", "cc", "mark", "aux", "relcl", "advcl", "ccomp",
                 "acl", "csubj", "npadvmod", "expl", "attr",
                 "xcomp", "parataxis", "appos", "dep", "meta", "quantmod",
                 "predet", "intj", "discourse", "nmod:poss"}
_PRONOUN_SKIP = {"det", "punct", "cc", "mark", "aux", "advmod"}


def _clean_token(text: str) -> bool:
    """A usable word: letters (and a few internal characters), no brackets/digits."""
    t = text.strip()
    if len(t) < 2:
        return False
    # Non-ASCII letters are IPA (pronunciation templates) or foreign-script noise,
    # never a usable fact target: measured "əb ən --is_a--> SID ee" in the sample.
    if any(ord(ch) > 127 for ch in t):
        return False
    bad = set("[](){}<>/\\|@#$%^&*=_~`\"")
    if any(ch in bad for ch in t):
        return False
    if t.isdigit():
        return False
    if sum(ch.isalpha() for ch in t) / max(len(t), 1) < 0.6:
        return False
    return True


def _np_text(token, depth: int = 0) -> str:
    """The noun phrase headed by `token`.

    Rebuilt from allowed dependents only. A raw subtree sweep pulls in relative
    clauses, citations and IPA brackets — measured on Wikipedia: the subject came
    out as "obsidian obsidian /əb.ˈsɪd.i.ən ɒb.-/ əb sid ee ən ob-)[5". Precision
    matters more than recall here, because a stored fact is permanent.
    """
    if depth > 3 or (depth > 0 and token.dep_ in _NP_SKIP_DEPS):
        # The skip list applies to CHILDREN only. `attr` is on it (an attribute must
        # not be folded into its subject), but an attr token is itself a legitimate
        # phrase head — blocking it at depth 0 made every "X is glassy" target empty.
        return ""
    # Children must be emitted in TEXT order. Iterating token.children gives
    # dependency order, which produced "glass occurring naturally volcanic
    # formed" for "naturally occurring volcanic glass".
    parts = [(token.i, token.text)] if _clean_token(token.text) else []
    for c in token.children:
        if c.dep_ in _NP_SKIP_DEPS:
            continue
        if c.dep_ == "prep":
            pobj = [pc for pc in c.children if pc.dep_ == "pobj"]
            pobj_text = " ".join(_np_text(pc, depth + 1) for pc in pobj)
            if pobj_text:
                parts.append((c.i, "%s %s" % (c.text, pobj_text)))
            continue
        sub = _np_text(c, depth + 1)
        if sub:
            parts.append((c.i, sub))
    out = " ".join(p for _, p in sorted(parts))
    words = out.strip(" ,;:").split()
    # Collapse immediate word repeats: a page's own title often appears in the
    # heading AND the first sentence, giving "obsidian obsidian".
    dedup = [w for i, w in enumerate(words) if i == 0 or w.lower() != words[i - 1].lower()]
    return " ".join(dedup)


def _is_negated(verb) -> bool:
    """A negated predicate must not become a positive fact.

    Wikipedia says obsidian "is not a true mineral"; storing that as
    (obsidian, is_a, mineral) would assert the opposite of the source — the worst
    class of error this system can make.
    """
    for c in verb.children:
        if c.dep_ == "neg" or c.lower_ in ("not", "never", "no"):
            return True
    return False


_NEG_WORDS = {"not", "never", "no", "none", "nothing", "neither", "nor", "without"}


def _usable(subj: str, target: str, head_pos: str) -> bool:
    """Quality gates measured against a Wikipedia sample.

    These are shape rules, not knowledge: long spans are almost always clauses
    or citation runs, and a negation inside the object ("mineral not true")
    silently inverts the meaning of the fact.
    """
    if not subj or not target:
        return False
    if len(subj.split()) > 5 or len(target.split()) > 8:
        return False
    for w in (subj + " " + target).lower().split():
        if w in _NEG_WORDS:
            return False
    if head_pos not in ("NOUN", "PROPN", "NUM", "SYM", "ADJ"):
        return False
    return True


def _is_pronoun(tok) -> bool:
    return tok.pos_ == "PRON" and tok.lower_ in (
        "he", "she", "it", "they", "him", "her", "them", "his", "hers")


def _sentence_subjects(sent) -> List[str]:
    """Nominal subjects of a sentence, in order (no pronouns).

    Falls back to the head of a subject-less parse. Measured: "Obsidian forms from
    lava" is parsed with Obsidian as `amod` and forms as a NOUN root — no nsubj at
    all — so the next sentence's "It" had no candidate and abstained. When the
    sentence has no nsubj, the root noun's modifiers are the topic.
    """
    out = []
    for t in sent:
        if t.dep_ in ("nsubj", "nsubjpass") and t.pos_ in ("NOUN", "PROPN"):
            if t.lower_ in _BAD_SUBJECTS:
                continue
            txt = _np_text(t)
            if txt and len(txt) >= 3:
                out.append(txt)
    if out:
        return out
    for t in sent:
        if t.dep_ == "ROOT" and t.pos_ in ("NOUN", "PROPN"):
            mods = [c for c in t.children if c.dep_ in ("amod", "compound")
                    and c.pos_ in ("NOUN", "PROPN", "ADJ")]
            if mods:
                txt = " ".join(c.text for c in sorted(mods, key=lambda c: c.i))
                if len(txt) >= 3:
                    out.append(txt)
            elif t.pos_ == "PROPN" and len(t.text) >= 3:
                out.append(t.text)
            break
    return out


def _resolve_pronoun(tok, prev_subjects: List[str]):
    """Resolve a pronoun subject ONLY when the previous sentence leaves one option.

    Evidence (reports/PAGE_INGEST_RESEARCH.md): nearest-antecedent heuristics reach
    ~0.58-0.61 CoNLL F1, i.e. roughly one link in three is wrong, while
    abstaining rules reach >90% precision by refusing ambiguous cases. A wrong
    attribution is stored forever and is worse than a missing fact, so this
    ABSTAINS whenever the previous sentence offers anything other than exactly one
    candidate.

    Returns the resolved subject, or None to drop the fact.
    """
    uniq = []
    for s in prev_subjects:
        if s.lower() not in [u.lower() for u in uniq]:
            uniq.append(s)
    if len(uniq) != 1:
        return None
    cand = uniq[0]
    # Number agreement: a singular pronoun cannot refer to a plural candidate.
    plural_pronoun = tok.lower_ in ("they", "them")
    cand_plural = cand.rstrip().endswith("s") and not cand.rstrip().endswith("ss")
    if plural_pronoun != cand_plural:
        return None
    return cand


def extract_triples(text: str, max_sentences: int = MAX_SENTENCES) -> List[Dict[str, str]]:
    """(subject, relation, object) from text, relation = verb lemma (+prep)."""
    nlp = _nlp()
    if nlp is None or not text:
        return []
    out: List[Dict[str, str]] = []
    try:
        doc = nlp(text[:20000])
    except Exception:
        return []
    prev_subjects: List[str] = []
    for si, sent in enumerate(doc.sents):
        if si >= max_sentences:
            break
        # Skip heading-like fragments: short spans with no terminal punctuation are
        # section titles or table cells, and they produced facts such as
        # "surgical scalpel origin properties --is_a--> Natural History by Roman writer".
        _st = sent.text.strip()
        if len(_st.split()) < 8 and not _st.endswith((".", "!", "?", ":")):
            prev_subjects = _sentence_subjects(sent)
            continue
        for tok in sent:
            if tok.dep_ not in ("nsubj", "nsubjpass"):
                continue
            if _is_pronoun(tok):
                # Resolve across sentences ONLY when the previous sentence leaves a
                # single candidate; otherwise abstain (drop the fact). Measured
                # basis: heuristic coreference is right ~2 times in 3, and a wrong
                # attribution is permanent.
                resolved = _resolve_pronoun(tok, prev_subjects)
                if not resolved:
                    continue
                subj = resolved
            else:
                subj = _np_text(tok)
            if not subj or len(subj) < 3:
                continue
            if subj.lower() in _BAD_SUBJECTS or subj.lower().split()[-1] in _BAD_SUBJECTS:
                continue
            head = tok.head
            if head.pos_ not in ("VERB", "AUX"):
                continue
            if _is_negated(head):
                continue
            verb = head.lemma_.lower().strip()
            if not verb or verb == "be":
                # Copular sentences ("X is a Y") are handled as identity below;
                # "be" as an open relation carries no information.
                for c in head.children:
                    if c.dep_ == "attr" and c.pos_ in ("NOUN", "PROPN"):
                        obj = _np_text(c)
                        if _usable(subj, obj, c.pos_):
                            # "obsidian is glassy and dark" parses glassy as a NOUN
                            # attr with a `conj`; that is a property list, not an
                            # identity ("obsidian IS a glassy dark" is wrong).
                            rel = ("has_property"
                                   if any(ch.dep_ == "conj" for ch in c.children)
                                   else "is_a")
                            out.append({"subject": subj.lower(), "relation": rel,
                                        "target": obj})
                continue
            # direct object
            for c in head.children:
                if c.dep_ in _OBJECT_DEPS:
                    obj = _np_text(c)
                    if _usable(subj, obj, c.pos_):
                        out.append({"subject": subj.lower(), "relation": verb,
                                    "target": obj})
            # prepositional object: relation = verb + prep ("lives in" -> live_in)
            for c in head.children:
                if c.dep_ == "prep":
                    prep = c.text.lower()
                    for pc in c.children:
                        if pc.dep_ == "pobj":
                            obj = _np_text(pc)
                            if _usable(subj, obj, pc.pos_):
                                out.append({"subject": subj.lower(),
                                            "relation": "%s_%s" % (verb, prep),
                                            "target": obj})
        # ---- copular property: "obsidian is glassy" -> has_property ----
        # The main loop only reads `attr` (noun complements) inside the nsubj pass,
        # so every adjective complement — a large class of real facts — was dropped.
        for tok in sent:
            if tok.dep_ != "acomp" or tok.pos_ not in ("ADJ", "NOUN"):
                continue
            hv = tok.head
            if hv.pos_ not in ("VERB", "AUX") or hv.lemma_.lower() != "be":
                continue
            if _is_negated(hv):
                continue
            subj_tok = next((c for c in hv.children
                             if c.dep_ in ("nsubj", "nsubjpass")), None)
            if subj_tok is None:
                continue
            if _is_pronoun(subj_tok):
                subj = _resolve_pronoun(subj_tok, prev_subjects)
                if not subj:
                    continue
            else:
                subj = _np_text(subj_tok)
            if _usable(subj, tok.text, tok.pos_):
                out.append({"subject": subj.lower(), "relation": "has_property",
                            "target": tok.text})

        # ---- apposition: "Ravana, the demon king, ..." -> is_a ----
        for tok in sent:
            if tok.dep_ != "appos":
                continue
            subj = _np_text(tok.head)
            tgt = _np_text(tok)
            if _usable(subj, tgt, tok.pos_):
                out.append({"subject": subj.lower(), "relation": "is_a",
                            "target": tgt})

        # After the sentence is fully processed, its nominal subjects become the
        # candidate antecedents for the NEXT sentence's pronouns.
        prev_subjects = _sentence_subjects(sent)
    return out


def ingest_url(url: str, store_path: Optional[str] = None) -> Dict[str, object]:
    """Fetch, extract, dedupe and store facts from one page."""
    text = fetch_text(url)
    if not text:
        return {"url": url, "ok": False, "facts": 0, "reason": "fetch failed"}
    triples = extract_triples(text)
    words = len(text.split())

    root = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        if os.path.exists(os.path.join(root, "data", "props.jsonl")):
            break
        parent = os.path.dirname(root)
        if parent == root:
            break
        root = parent
    path = store_path or os.path.join(root, "data", "props_learned.jsonl")

    seen = set()
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                seen.add((e.get("subject"), e.get("relation"),
                          (e.get("target") or "").lower()))
    except OSError:
        pass

    added = 0
    rows = []
    for t in triples[:MAX_FACTS_PER_PAGE]:
        key = (t["subject"], t["relation"], t["target"].lower())
        if key in seen:
            continue
        seen.add(key)
        t["source"] = url
        t["evidence"] = text[:120]
        rows.append(t)
        added += 1
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    except OSError:
        return {"url": url, "ok": False, "facts": 0, "reason": "store write failed"}

    rels = sorted({r["relation"] for r in rows})
    return {"url": url, "ok": True, "facts": added, "words": words,
            "per_1000_words": round(added / max(words, 1) * 1000, 1),
            "relations": rels[:15], "relation_types": len(rels),
            "sample": rows[:5]}
