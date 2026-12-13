"""Infobox extraction: the densest structured source for an entity.

Why this exists
---------------
Measured (P39-P44): prose extraction yields 25-138 facts per article but at most 2-3
about the article's own subject, and those are all `is_a`. Five slices fixed real defects
and none moved that number.

The literature says the target was wrong, not only the extractor:
  * NELL, after 7.5 years over 1.2B pages: 0.73 high-confidence beliefs per entity
    (Mitchell et al. 2018).
  * Knowledge Vault certifies 2% of free-text candidates (Dong et al. 2014).
  * DocRED: 11.15 facts per document over 19.5 entities = 0.57 facts per entity per
    document (Yao et al. 2019).
  * BUT an infobox holds 12.84 distinct attributes / 25.35 values per entity at
    0.72-0.91 precision, and only ~33% of articles have one (Sottovia et al. 2019;
    Lange et al. 2010; Zhang et al. 2013).

So the highest-yield move is not better prose extraction - it is reading the structured
block when it exists. Parsing `| key = value` lines is deterministic, needs no model, and
is exactly the "table/infobox first, prose second" order the density research recommends.
"""
from __future__ import annotations

import html as _html
import json
import os
import re
import urllib.parse
import urllib.request
from typing import List, Optional, Tuple

_API = ("https://en.wikipedia.org/w/api.php?action=parse&prop=wikitext"
        "&section=0&redirects=1&format=json&page=")

# Keys that are bookkeeping rather than facts about the entity.
_SKIP_KEYS = {"name", "image", "caption", "alt", "website", "footnotes", "references",
              "child", "embed", "header", "label", "data", "abovestyle", "headerstyle",
              "bodystyle", "imagestyle", "captionstyle", "title", "type"}

# Values that carry no fact.
_SKIP_VALUE = re.compile(r"^(?:|yes|no|none|n/a|unknown|\[.*\]|file:.*|image:.*)$", re.I)


def _clean_value(raw: str) -> str:
    v = raw
    v = re.sub(r"<ref[^>]*>.*?</ref>", " ", v, flags=re.S | re.I)
    v = re.sub(r"<ref[^>]*/>", " ", v, flags=re.I)
    v = re.sub(r"\{\{[^{}]*\}\}", " ", v)          # templates
    v = re.sub(r"\[\[([^\]|]*\|)?([^\]]*)\]\]", r"\2", v)   # [[a|b]] -> b
    v = re.sub(r"<[^>]+>", " ", v)
    v = v.replace("'''", "").replace("''", "")
    v = re.sub(r"\s+", " ", v).strip(" ,;:")
    return v[:120]


def _relation_of(key: str) -> str:
    """Infobox key -> relation name. Keeps the key's own semantics rather than guessing."""
    k = key.strip().lower().replace("-", "_").replace(" ", "_")
    k = re.sub(r"[^a-z0-9_]", "", k)
    return k or ""


def _split_params(block: str) -> List[str]:
    """Split an infobox body into parameters at TOP-LEVEL pipes only.

    MEASURED DEFECT: the body was split on newlines and only lines starting with "|" were
    read. Wikipedia infoboxes are written either inline (many params on one line) or with
    nested templates ({{flag|Peru}}, {{nowrap|...}}) whose own pipes and braces broke the
    naive split -- the Peru article yielded 2 attributes, and neither was `capital`, so
    "what is the capital of peru" had nothing to answer from. Nesting is tracked here so
    pipes inside {{...}}, [[...]] and <ref>...</ref> never split a parameter.
    """
    params: List[str] = []
    buf: List[str] = []
    tcur = tpar = lbr = 0
    i = 0
    n = len(block)
    while i < n:
        pair = block[i:i + 2]
        if pair == "{{":
            tcur += 1
            buf.append(pair)
            i += 2
            continue
        if pair == "}}":
            tcur = max(0, tcur - 1)
            buf.append(pair)
            i += 2
            continue
        if pair == "[[":
            lbr += 1
            buf.append(pair)
            i += 2
            continue
        if pair == "]]":
            lbr = max(0, lbr - 1)
            buf.append(pair)
            i += 2
            continue
        ch = block[i]
        if ch == "<":
            tag = re.match(r"<\s*/?\s*([a-zA-Z0-9]+)", block[i:])
            if tag and tag.group(1).lower() in ("ref", "nowiki", "math", "small", "gallery"):
                tpar += 1
            buf.append(ch)
            i += 1
            continue
        if ch == ">" and tpar > 0:
            tpar -= 1
            buf.append(ch)
            i += 1
            continue
        if ch == "|" and tcur == 0 and lbr == 0 and tpar == 0:
            params.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    params.append("".join(buf))
    return [p.strip() for p in params if p.strip()]


def parse_infobox(wikitext: str) -> List[Tuple[str, str]]:
    """(relation, value) pairs from the first {{Infobox ...}} block."""
    m = re.search(r"\{\{\s*Infobox", wikitext, re.I)
    if not m:
        return []
    start = m.start()
    depth = 0
    end = len(wikitext)
    i = start
    while i < len(wikitext) - 1:
        pair = wikitext[i:i + 2]
        if pair == "{{":
            depth += 1
            i += 2
            continue
        if pair == "}}":
            depth -= 1
            if depth == 0:
                end = i + 2
                break
            i += 2
            continue
        i += 1
    block = wikitext[start:end]
    # The outer {{Infobox ...}} wrapper must be stripped first: _split_params counts
    # nesting from zero, and a block that still opens with "{{" sits at depth 1 forever,
    # so no pipe ever qualified as top-level (measured: 1 "parameter" from a 40-key box).
    _open = block.find("{{")
    _close = block.rfind("}}")
    body_block = block[_open + 2:_close] if _open >= 0 and _close > _open else block
    out: List[Tuple[str, str]] = []
    seen = set()
    for body in _split_params(body_block):
        if "=" not in body:
            continue
        key, _, value = body.partition("=")
        rel = _relation_of(key)
        val = _clean_value(value)
        if not rel or rel in _SKIP_KEYS or not val or _SKIP_VALUE.match(val):
            continue
        if len(val.split()) > 8:
            continue          # a sentence, not an attribute
        if (rel, val.lower()) in seen:
            continue
        seen.add((rel, val.lower()))
        out.append((rel, val))
    return out


def fetch_infobox(subject: str, timeout: int = 20) -> List[Tuple[str, str]]:
    url = _API + urllib.parse.quote(subject)
    req = urllib.request.Request(url, headers={"User-Agent": "ravana-learn/1.0"})
    text = ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        text = data.get("parse", {}).get("wikitext", {}).get("*", "")
    except Exception:
        # a failed wikitext fetch must NOT abort: the rendered table is the route that
        # actually works for template-only infoboxes (measured: returning [] here made
        # every subject look like it had no infobox at all)
        text = ""
    rows = parse_infobox(text) if text else []
    if not rows:
        rows = fetch_infobox_rendered(subject)
    return rows


_HTML_API = ("https://en.wikipedia.org/w/api.php?action=parse&prop=text"
             "&section=0&redirects=1&format=json&page=")
_TAG = re.compile(r"<[^>]+>")
_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_TH = re.compile(r"<th[^>]*>(.*?)</th>", re.S | re.I)
_TD = re.compile(r"<td[^>]*>(.*?)</td>", re.S | re.I)


def _strip(html: str) -> str:
    txt = _html.unescape(html)
    txt = _TAG.sub(" ", txt)
    txt = (txt.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<")
              .replace("&gt;", ">").replace("&#160;", " "))
    txt = re.sub(r"\[\d+\]", " ", txt)
    return re.sub(r"\s+", " ", txt).strip(" ,;:")


def fetch_infobox_rendered(subject: str, timeout: int = 25) -> List[Tuple[str, str]]:
    """Parse the RENDERED infobox table.

    Measured: `section=0` wikitext holds `{{infobox gold}}`, a template transclusion, so
    the fields are NOT in the article's own wikitext (zero rows from that route). The
    rendered table is where the key/value pairs actually are.
    """
    url = _HTML_API + urllib.parse.quote(subject)
    req = urllib.request.Request(url, headers={"User-Agent": "ravana-learn/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        html = data.get("parse", {}).get("text", {}).get("*", "")
    except Exception:
        return []
    m = re.search(r'infobox', html, re.I)
    if not m:
        return []
    start = html.rfind("<table", 0, m.start())
    end = html.find("</table>", m.end())
    block = html[start:end] if start >= 0 and end > start else html
    out: List[Tuple[str, str]] = []
    seen = set()
    for row in _ROW.findall(block):
        ths = _TH.findall(row)
        tds = _TD.findall(row)
        if not ths or not tds:
            continue
        key, value = _strip(ths[0]), _strip(tds[0])
        rel = _relation_of(key)
        if not rel or rel in _SKIP_KEYS or not value or _SKIP_VALUE.match(value):
            continue
        if len(value.split()) > 10:
            continue
        if (rel, value.lower()) in seen:
            continue
        seen.add((rel, value.lower()))
        out.append((rel, value))
    return out


_SALIENCE_CACHE: Optional[dict] = None
_SALIENCE_PATH = "infobox_salience.json"


def build_salience(subjects, cache_path: Optional[str] = None) -> dict:
    """Document frequency of each infobox key across a sample of entities.

    Which attributes are worth leading an answer with is a PROPERTY OF THE CORPUS, not
    something to hand-list: keys that appear in most infoboxes ("appearance",
    "melting point") are the ones a person expects first, while "lattice constant" is
    real but rarely salient. Counting keys over a sample learns that ranking instead of
    me inventing it.
    """
    counts: dict = {}
    n = 0
    for subj in subjects:
        rows = fetch_infobox(subj)
        if not rows:
            continue
        n += 1
        for rel, _ in rows:
            counts[rel] = counts.get(rel, 0) + 1
    if not n:
        return {}
    sal = {k: round(v / n, 4) for k, v in counts.items()}
    if cache_path:
        try:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as fh:
                json.dump({"sample_size": n, "salience": sal}, fh, indent=0)
        except OSError:
            pass
    return sal


def load_salience(cache_path: Optional[str] = None) -> dict:
    """Salience map from disk, else built from a small sample (and cached)."""
    global _SALIENCE_CACHE
    if _SALIENCE_CACHE is not None:
        return _SALIENCE_CACHE
    path = cache_path or _default_cache_path()
    try:
        with open(path, encoding="utf-8") as fh:
            _SALIENCE_CACHE = json.load(fh).get("salience", {})
            return _SALIENCE_CACHE
    except Exception:
        pass
    sample = ["gold", "iron", "water", "sun", "insulin", "democracy", "volcano",
              "antibiotic", "copper", "earthquake"]
    _SALIENCE_CACHE = build_salience(sample, path)
    return _SALIENCE_CACHE


def _default_cache_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        cand = os.path.join(here, "data", _SALIENCE_PATH)
        if os.path.isdir(os.path.join(here, "data")):
            return cand
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    return _SALIENCE_PATH


_WORD = re.compile(r"[a-z][a-z'-]+")


def definition_text(subject: str) -> str:
    """The article's opening paragraph - what the text itself says matters."""
    try:
        from ravana.language.multi_source import _wiki
        return _wiki(subject, "en") or ""
    except Exception:
        return ""


def definition_salience(subject: str, rows=None) -> dict:
    """Rank an entity's infobox keys by whether the DEFINITION mentions them.

    Measured (P46): document frequency over an element-heavy sample ranked
    "crystal_structure" and "lattice_constant" first, so the answer led with a lattice
    constant. But the article's own first sentence says what the entity IS - "Gold is a
    chemical element; its symbol is Au and atomic number 79" - so keys whose words appear
    there are the definitional ones and everything else is a detail.

    This is a different signal from corpus frequency and needs no hand-written list: the
    overlap is computed between the key's own tokens and the definition's tokens.
    """
    text = definition_text(subject).lower()
    if not text:
        return {}
    words = set(_WORD.findall(text))
    rows = rows if rows is not None else fetch_infobox(subject)
    out = {}
    for rel, val in rows:
        toks = [t for t in re.split(r"[_\s]+", rel.lower()) if len(t) > 2]
        if not toks:
            continue
        # A key counts only when the definition names it (or its value verbatim).
        # Measured (P47): partial matching scored `group` 1.0 off the literal word
        # "group" in prose, which is coincidence, not salience. Requiring every
        # content token removes that; matching the VALUE is the stronger signal
        # ("79" appears in "atomic number 79").
        key_hit = sum(1 for t in toks if t in words)
        key_ok = key_hit == len(toks)
        val_toks = [t for t in _WORD.findall((val or "").lower()) if len(t) > 1]
        val_hit = sum(1 for t in val_toks if t in words)
        val_frac = (val_hit / len(val_toks)) if val_toks else 0.0
        if key_ok:
            out[rel] = round(1.0 + val_frac, 4)      # named explicitly, value confirms
        elif val_frac >= 0.75 and len(val_toks) >= 1:
            out[rel] = round(0.5 + val_frac, 4)      # value quoted in the definition
        else:
            out[rel] = 0.0
    return out


def facts_for(subject: str, source: Optional[str] = None) -> List[dict]:
    """Rows ready for the pipeline: subject, relation, target, provenance."""
    prov = source or ("infobox:%s" % subject)
    return [{"subject": subject.lower(), "relation": rel, "target": val,
             "provenance": prov} for rel, val in fetch_infobox(subject)]
