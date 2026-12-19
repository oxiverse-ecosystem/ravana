"""Parse a MediaWiki XML dump into clean text records (S2, dump variant).

Why a dump instead of the API: the API path hit HTTP 429 and needed 30 s backoffs
(measured), which makes 1e8 tokens impractical; the Simple English Wikipedia dump is a
single 362 MB download with no rate limit and a deliberately plain register — the right
corpus for learning phrase patterns a conversation would use.

Streaming SAX, so memory stays flat across ~250k articles. Wiki markup is stripped with
a small, tested cleaner; records keep provenance (title, url, dump source, sha1).

Usage:
    uv run python scripts/parse_wiki_dump.py \
        --dump data/corpora/dumps/simplewiki-latest-pages-articles.xml.bz2 \
        --out data/corpora/simplewiki.jsonl
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import os
import re
import sys
import time
import xml.sax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEMPLATE = re.compile(r"\{\{[^{}]*\}\}", re.S)
TABLE = re.compile(r"\{\|.*?\|\}", re.S)
REF = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", re.S)
COMMENT = re.compile(r"<!--.*?-->", re.S)
TAG = re.compile(r"<[^>]+>")
LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
EXT = re.compile(r"\[https?://[^\]]*\]")
HEAD = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.M)
BOLD = re.compile(r"'{2,5}")
BULLET = re.compile(r"^[*#:;]+\s*", re.M)


def clean(text: str) -> str:
    t = COMMENT.sub(" ", text)
    t = REF.sub(" ", t)
    t = TABLE.sub(" ", t)
    for _ in range(3):                 # nested templates
        t = TEMPLATE.sub(" ", t)
    t = LINK.sub(r"\1", t)
    t = EXT.sub(" ", t)
    t = HEAD.sub(r"\1.", t)
    t = TAG.sub(" ", t)
    t = BOLD.sub("", t)
    t = BULLET.sub("", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()


class DumpHandler(xml.sax.ContentHandler):
    def __init__(self, out_fh, min_words=60, limit=0):
        super().__init__()
        self.out = out_fh
        self.min_words = min_words
        self.limit = limit
        self.n_pages = self.n_written = self.tokens = 0
        self._field = None
        self._buf = []
        self._title = ""
        self._ns = ""
        self._text = ""

    def startElement(self, name, attrs):
        if name in ("title", "ns", "text"):
            self._field = name
            self._buf = []

    def characters(self, content):
        if self._field:
            self._buf.append(content)

    def endElement(self, name):
        if name == "title" and self._field == "title":
            self._title = "".join(self._buf).strip()
            self._field = None
        elif name == "ns" and self._field == "ns":
            self._ns = "".join(self._buf).strip()
            self._field = None
        elif name == "text" and self._field == "text":
            self._text = "".join(self._buf)
            self._field = None
        elif name == "page":
            self._emit()
            self._title = self._ns = self._text = ""

    def _emit(self):
        self.n_pages += 1
        if self._ns != "0" or not self._text:
            return
        body = clean(self._text)
        if len(body.split()) < self.min_words:
            return
        rec = {
            "title": self._title,
            "text": body,
            "url": "https://simple.wikipedia.org/wiki/" + self._title.replace(" ", "_"),
            "source": "simplewiki-dump",
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sha1": hashlib.sha1(body.encode("utf-8")).hexdigest(),
            "tokens": len(body.split()),
        }
        self.out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.n_written += 1
        self.tokens += rec["tokens"]
        if self.n_written % 2000 == 0:
            self.out.flush()
            os.fsync(self.out.fileno())
            print(f"  pages={self.n_pages:,} written={self.n_written:,} "
                  f"tokens={self.tokens:,}", flush=True)
        if self.limit and self.n_written >= self.limit:
            raise StopIteration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=os.path.join(
        ROOT, "data", "corpora", "dumps",
        "simplewiki-latest-pages-articles.xml.bz2"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "corpora",
                                                  "simplewiki.jsonl"))
    ap.add_argument("--min-words", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if not os.path.exists(args.dump):
        print(f"missing dump: {args.dump}\n  download it first (see plan S2)")
        return 2
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    handler = None
    with open(args.out, "w", encoding="utf-8") as out:
        handler = DumpHandler(out, args.min_words, args.limit)
        parser = xml.sax.make_parser()
        parser.setContentHandler(handler)
        parser.setFeature(xml.sax.handler.feature_external_ges, False)
        try:
            with bz2.open(args.dump, "rb") as fh:
                parser.parse(fh)
        except StopIteration:
            print("reached --limit")
        except Exception as exc:
            # a partial dump is a normal failure mode; keep what parsed
            print(f"[partial] parser stopped: {type(exc).__name__}: {exc}")
    print(f"pages seen   : {handler.n_pages:,}")
    print(f"records      : {handler.n_written:,}")
    print(f"tokens       : {handler.tokens:,}")
    print(f"written      : {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
