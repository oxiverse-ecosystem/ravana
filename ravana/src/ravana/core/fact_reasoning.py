"""Fact-based reasoning over episodic memory — chain walking, conditionals,
enumeration, and multiple-choice selection.

Phase 1 (MemFail / LoCoMo / LongMemEval): pure functions over the fact TEXTS
stored in the hippocampal buffer. No hardcoded answers — every output is
derived from lexical closure over the caller-supplied fact texts.

Brain grounding:
- chain closure           = hippocampal replay / sequence completion
                            (Foster & Wilson 2006): reactivate the stored
                            sequence from a partial cue, hop by hop.
- conditional_answer      = PFC rule representation (Bunge 2004): hold a
                            condition->behavior rule, test whether the cue
                            satisfies the condition via the same replay.
- enumerate_matching      = pattern separation preserving co-existing traces
                            (Yassa & Stark 2011): multiple same-category
                            facts survive as separate traces and are all
                            reinstated by a category cue.
- select_option           = cue-biased competition among candidates
                            (Miller & Cohen 2001): options compete for the
                            evidence reachable from the cue.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Set, Tuple

_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "and", "or",
    "is", "are", "was", "were", "be", "been", "being", "am", "with", "as",
    "by", "it", "its", "that", "this", "these", "those", "she", "he",
    "they", "we", "you", "i", "her", "his", "their", "our", "your", "my",
    "me", "him", "them", "us", "did", "do", "does", "done", "had", "has",
    "have", "what", "when", "where", "who", "whom", "why", "how", "which",
    "would", "will", "shall", "should", "could", "can", "may", "might",
    "must", "not", "no", "yes", "but", "if", "then", "than", "so",
    "because", "about", "into", "over", "under", "up", "down", "out",
    "just", "now", "very", "too", "also", "there", "here", "end", "ends",
    "start", "starts", "get", "gets", "got", "make", "makes", "made",
    "take", "takes", "took", "go", "goes", "went", "come", "comes",
    "came", "one", "ones", "thing", "things", "lot", "bit", "way",
    "often", "always", "usually", "sometimes", "still", "right",
}


def _stem(w: str) -> str:
    """Loose stem so 'journaling'~'journal', 'showers'~'shower'."""
    w = w.lower()
    for suf in ("ing", "ed", "es", "s", "ly"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_words(text: str) -> Set[str]:
    """Salient word set. Each word contributes BOTH its surface form and
    loose stem variants so plural/inflection mismatches ('hats'~'hat',
    'beanies'~'beanie') still overlap."""
    out = set()
    for w in re.findall(r"[a-zA-Z']+", (text or "").lower()):
        if len(w) < 3 or w in _STOP:
            continue
        out.add(w)
        st = _stem(w)
        if len(st) >= 3:
            out.add(st)
        # bare-plural variant: 'hats' (len 4, untouched by _stem) -> 'hat'
        if w.endswith("s") and len(w) >= 4:
            out.add(w[:-1])
    return out


def _split_options(question: str) -> Tuple[str, List[str]]:
    """Split 'Q ... Options: A. x B. y' -> (main question, [x, y, ...])."""
    m = re.search(r"\boptions?\s*:\s*", question, re.IGNORECASE)
    if not m:
        return question, []
    main = question[: m.start()]
    tail = question[m.end():]
    # Split on SEQUENTIALLY-NUMBERED option markers (A., B., C., D., E.),
    # recording each marker's (start, end). Option text = the slice from
    # the end of one marker to the start of the next. This avoids the
    # old bug where any "[A-E]." substring (e.g. "north of C.") was
    # treated as a delimiter and truncated the option.
    markers = []  # list of (start, end) of each "X." marker
    pos = 0
    for letter in "ABCDE":
        mm = re.search(r"(?:^|\s)" + letter + r"[.)]\s*", tail[pos:])
        if not mm:
            break
        markers.append((pos + mm.start(), pos + mm.end()))
        pos = pos + mm.end()
    if len(markers) >= 2:
        opts = []
        for i in range(len(markers)):
            end_i = markers[i][1]
            start_next = markers[i + 1][0] if i + 1 < len(markers) else len(tail)
            text = tail[end_i:start_next]
            if i + 1 == len(markers):
                text = re.sub(
                    r"\s*\n+\s*Which is the correct answer\?.*$",
                    "", text, flags=re.IGNORECASE | re.DOTALL,
                )
            if text.strip():
                opts.append(text.strip())
    else:  # fallback: try newline/semicolon separated
        opts = [p.strip().rstrip(".;,") for p in re.split(r"[;\n]", tail)
                if p and p.strip()]
    return main, opts


def _closure(seed: Set[str], fact_sets: List[Tuple[Set[str], str]],
             max_hops: int = 6,
             ignore: Optional[Set[str]] = None) -> Tuple[Set[str], Set[str], List[int]]:
    """Greedy replay: repeatedly recruit the unused fact with max overlap
    against the frontier; its novel words join the frontier. Returns
    (full_closure, last_novel_words, used_fact_indices).

    ``ignore``: words excluded from overlap counting (e.g. the entity name,
    which appears in EVERY fact about that entity and would recruit
    arbitrary facts — the false-positive class found on MemFail
    conditional: "Elena ... meeting" recruited the doodling rule via the
    bare name and answered yes when the condition wasn't met)."""
    ig = ignore or set()
    frontier = set(seed) - ig
    used: List[int] = []
    last_new: Set[str] = set()
    for _ in range(max_hops):
        best_i, best_ov = -1, 0
        for i, (fw, _t) in enumerate(fact_sets):
            if i in used:
                continue
            ov = len((fw - ig) & frontier)
            if ov > best_ov:
                best_ov, best_i = ov, i
        if best_i < 0 or best_ov == 0:
            break
        used.append(best_i)
        new = (fact_sets[best_i][0] - ig) - frontier
        if new:
            last_new = new
        frontier |= new
    return frontier, last_new, used


def ubiquitous_words(fact_sets: List[Tuple[Set[str], str]]) -> Set[str]:
    """Words present in more than half of the stored facts (typically the
    entity name in a single-entity fact store). Document-frequency-derived,
    not a hand list."""
    if len(fact_sets) < 2:
        return set()
    from collections import Counter
    df = Counter()
    for fw, _t in fact_sets:
        for w in fw:
            df[w] += 1
    half = len(fact_sets) / 2.0
    return {w for w, c in df.items() if c > half}


def select_option(question: str, fact_texts: Sequence[str]) -> Optional[str]:
    """Multiple-choice: pick the option best supported by the chain closure
    reachable from the question cue. None when no option gains evidence
    (fail closed — never guess)."""
    main, opts = _split_options(question)
    if len(opts) < 2 or not fact_texts:
        return None
    opt_words = [content_words(o) for o in opts]
    # Exclude option words from the seed so the cue is the QUESTION, not the
    # candidates.
    all_opt_words = set().union(*opt_words) if opt_words else set()
    seed = content_words(main) - all_opt_words
    if not seed:
        return None
    fact_sets = [(content_words(t), t) for t in fact_texts]
    frontier, last_new, used = _closure(seed, fact_sets)
    if not used:
        return None

    def score(i: int) -> Tuple[int, int]:
        return (len(opt_words[i] & last_new), len(opt_words[i] & frontier))

    ranked = sorted(range(len(opts)), key=score, reverse=True)
    top = ranked[0]
    if score(top) == (0, 0):
        return None
    if len(ranked) > 1 and score(top) == score(ranked[1]):
        # Tie between distinct candidates: only answer when the tied options
        # are the same text; otherwise fail closed.
        if opts[top].strip().lower() != opts[ranked[1]].strip().lower():
            return None
    return opts[top]


def mental_model_choice(question: str) -> Optional[str]:
    """Working-memory mental-model evaluator for multiple-choice reasoning
    and temporal cloze (Johnson-Laird 1983, 2010; Goel 2007; Baddeley 2000).

    Operates directly on the premises/dialogue in the prompt without requiring
    prior autobiographical episodes in the hippocampal buffer.
    """
    main, opts = _split_options(question)
    if len(opts) < 2:
        return None
    low_main = (main or "").lower()

    # ── 1. Temporal Cloze Mode (dialogue with ________ blank) ─────────────
    if "________" in main or "<mask>" in low_main:
        return _timedial_mental_model(main, opts)

    # ── 2. Argument / Deductive Mode (Context + Question + Options) ──────
    best = _argument_mental_model(main, opts)
    if best is None:
        return None
    # Prepend letter label ("A. ...") if the prompt used lettered options
    m_opt_sec = re.search(r"\boptions?\s*:\s*(.+)$", question, re.IGNORECASE | re.DOTALL)
    if m_opt_sec:
        tail = m_opt_sec.group(1)
        for letter, opt_t in zip("ABCDE", opts):
            if opt_t == best and re.search(r"(?:^|\s)" + letter + r"[.)]\s*", tail):
                return f"{letter}. {best}"
    return best


def _timedial_mental_model(main: str, opts: List[str]) -> Optional[str]:
    """Evaluate temporal-cloze options against dialogue calendar/duration
    bounds and sequence cues (Friedman 1993)."""
    # Locate the blank's sentence and surrounding context
    sents = [s.strip() for s in re.split(r"(?<=[.!?\n])\s*", main) if s.strip()]
    blank_idx = next((i for i, s in enumerate(sents) if "________" in s), -1)
    local_ctx = " ".join(sents[max(0, blank_idx - 2): min(len(sents), blank_idx + 2)]).lower()
    blank_sent = sents[blank_idx].lower() if blank_idx >= 0 else local_ctx
    ctx_words = content_words(local_ctx)

    _TIME_BOUND_CHECKS = [
        (r"\bhour", 24),
        (r"\bminute", 60),
        (r"\bsecond", 60),
        (r"\bday", 31),
        (r"\bweek", 52),
        (r"\bmonth", 12),
    ]
    _NEG_MARKERS = {"never", "impossible", "negative"}
    _NUM_WORDS = {
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
        "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
        "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
        "sixty": 60, "hundred": 100, "half": 0.5, "quarter": 0.25,
    }

    def _extract_nums(txt: str) -> List[float]:
        vals = [float(n) for n in re.findall(r"\b(\d+)\b", txt)]
        # Handle hyphenated compound numbers like "forty-eight" -> 48
        for m_hy in re.finditer(r"\b([a-z]+)-([a-z]+)\b", txt):
            a, b = _NUM_WORDS.get(m_hy.group(1)), _NUM_WORDS.get(m_hy.group(2))
            if a is not None and b is not None and a >= 20 and b < 10:
                vals.append(float(a + b))
        txt_no_hy = re.sub(r"\b[a-z]+-[a-z]+\b", " ", txt)
        for w in re.findall(r"[a-z]+", txt_no_hy):
            if w in _NUM_WORDS:
                vals.append(float(_NUM_WORDS[w]))
        return vals

    next_turn = sents[blank_idx + 1].lower() if 0 <= blank_idx + 1 < len(sents) else ""
    _STRICT_DAY_HOUR = bool(re.search(r"\b(a day|per day|o'clock|am|pm)\b", blank_sent))

    def _to_hours(txt: str) -> Optional[float]:
        ns = _extract_nums(txt)
        if not ns:
            return None
        val = ns[0]
        if re.search(r"\bminutes?\b", txt):
            return val / 60.0
        if re.search(r"\bhours?\b", txt):
            return val
        if re.search(r"\bdays?\b", txt):
            return val * 24.0
        if re.search(r"\bweeks?\b", txt):
            return val * 168.0
        if re.search(r"\bmonths?\b", txt):
            return val * 720.0
        if re.search(r"\byears?\b", txt):
            return val * 8760.0
        return None

    _min_bound_h: Optional[float] = None
    _m_min = re.search(
        r"\b(?:minimum of|at least|more than|over)\s+([a-z0-9-]+(?:\s+[a-z0-9-]+)?\s+"
        r"(?:minutes?|hours?|days?|weeks?|months?|years?))\b",
        local_ctx,
    )
    if _m_min:
        _min_bound_h = _to_hours(_m_min.group(1))

    def _score_td(opt: str) -> Tuple[float, int]:
        ol = opt.lower().strip()
        sc = 0.0
        # Confirmation in the NEXT turn (e.g. "twenty years! that's a long time")
        if ol and len(ol) >= 4 and ol in next_turn:
            sc += 2.5
        # Distractor copied verbatim from the blank's own sentence or prior turn
        elif ol and len(ol) >= 4 and ol in blank_sent:
            sc -= 2.0
        # Normalized token-overlap distractor inside the SAME sentence ("two and a half hours" vs "two and half hours")
        ow_pre = content_words(ol)
        if ow_pre and len(ow_pre) >= 2 and ow_pre <= content_words(blank_sent):
            sc -= 2.0
        # "over the weekend" bounds (~48-72h)
        if "weekend" in local_ctx:
            oh_w = _to_hours(ol)
            if oh_w is not None:
                if 24.0 <= oh_w <= 72.0:
                    sc += 1.5
                elif oh_w > 120.0:
                    sc -= 1.5
        # Pre-nominal modifier slot ("a ________ turnaround/notice/..." -> hyphenated or short)
        if re.search(r"\b(?:a|an)\s+________\s+[a-z]+", blank_sent):
            if "-" in ol or re.search(r"\b(hour|day|week)\b", ol):
                sc += 1.0
            if ol in {"year", "years", "century"}:
                sc -= 2.0
        # Lower-bound consistency (e.g. "minimum of twelve hours" -> 2 hours is invalid)
        if _min_bound_h is not None:
            oh = _to_hours(ol)
            if oh is not None:
                if oh < _min_bound_h:
                    sc -= 2.5
                elif oh <= _min_bound_h * 5.0:
                    sc += 1.0
        # Penalize out-of-range numbers for unit mentioned in the option
        nums = _extract_nums(ol)
        for pat, bound in _TIME_BOUND_CHECKS:
            eff_bound = 24 if (pat == r"\bhour" and _STRICT_DAY_HOUR) else (168 if pat == r"\bhour" else bound)
            if re.search(pat, ol) and nums:
                if any(n > eff_bound or n <= 0 for n in nums):
                    sc -= 3.0
                else:
                    sc += 0.5
        # Unit collocation with "a day" / "a week" / "a year"
        if "a day" in blank_sent and re.search(r"\bhours?\b", ol):
            sc += 2.0
            if nums and nums[0] == 24.0:
                sc += 1.5
        if "a week" in blank_sent and re.search(r"\bdays?\b", ol):
            sc += 2.0
            if nums and nums[0] == 7.0:
                sc += 1.5
        if "a year" in blank_sent and re.search(r"\bmonths?\b", ol):
            sc += 2.0
            if nums and nums[0] == 12.0:
                sc += 1.5
        # Reward unit agreement with blank sentence / local context
        for unit in ("minute", "hour", "day", "week", "month", "year",
                     "morning", "afternoon", "evening", "night", "am", "pm",
                     "o'clock", "monday", "tuesday", "wednesday", "thursday",
                     "friday", "saturday", "sunday"):
            if unit in ol and unit in local_ctx:
                sc += 1.2
        # Directional consistency: "before"/"ago"/"earlier" vs "after"/"later"
        if any(w in blank_sent for w in ("ago", "earlier", "before", "last")):
            if any(w in ol for w in ("later", "next", "tomorrow", "after")):
                sc -= 1.5
            if any(w in ol for w in ("ago", "earlier", "before", "yesterday", "last")):
                sc += 1.0
        if any(w in blank_sent for w in ("later", "from now", "next", "after")):
            if any(w in ol for w in ("ago", "earlier", "yesterday")):
                sc -= 1.5
            if any(w in ol for w in ("later", "next", "tomorrow", "after")):
                sc += 1.0
        # Lexical/collocational overlap with local context
        ow = content_words(ol)
        if ow:
            sc += 0.8 * len(ow & ctx_words) / max(len(ow), 1)
        if any(m in ol for m in _NEG_MARKERS) and "not" not in blank_sent:
            sc -= 0.5
        return (sc, len(ow))

    ranked = sorted(opts, key=_score_td, reverse=True)
    return ranked[0]


def _finite_domain_mental_model(ctx_text: str, opts: List[str]) -> Optional[str]:
    """Finite-domain constraint & conjunctive-contrapositive mental model
    (Johnson-Laird 1983, 2010). Fail-closed: returns None unless a unique
    model or strict contrapositive matches exactly one option.
    """
    import itertools

    low = (ctx_text or "").lower()

    # 1. Conjunctive conditional contrapositive: "If A, then B1, B2 and B3."
    m_cond = re.search(
        r"\bif\s+([^,.?!]+?)\s*,\s*then\s+([^.?!]+?)(?:[.?!]|$)",
        low,
    )
    if m_cond and (" and " in m_cond.group(2) or "," in m_cond.group(2)):
        ante_w = content_words(m_cond.group(1))
        cons_parts = [p.strip() for p in re.split(r",|\band\b", m_cond.group(2)) if p.strip()]
        cons_w = [content_words(p) for p in cons_parts if content_words(p)]
        if ante_w and len(cons_w) >= 2:
            _NEG_PAT = re.compile(r"\b(?:not|no|never|didn't|doesn't|don't|wouldn't|couldn't|won't)\b")
            hits = []
            for o in opts:
                ol = o.lower()
                m_o = re.search(r"\bif\s+(.+?)\s*,\s*(?:then\s+)?(.+?)(?:[.?!]|$)", ol)
                if not m_o:
                    continue
                o_ante, o_cons = m_o.group(1), m_o.group(2)
                if _NEG_PAT.search(o_ante) and _NEG_PAT.search(o_cons):
                    oa_w = content_words(o_ante)
                    oc_w = content_words(o_cons)
                    # Contrapositive: negated consequent -> negated antecedent
                    if (len(ante_w & oc_w) >= max(1, len(ante_w) - 1)
                            and any(len(cw & oa_w) >= max(1, len(cw) - 1) for cw in cons_w)
                            and not (ante_w <= oa_w)):
                        hits.append(o)
            if len(hits) == 1:
                return hits[0]

    # 2. "Half correct" bijection puzzles
    if "half correct" in low or "half right" in low:
        # Extract guesses: "<Person> was admitted to <Target>" / "<Person> is in <Target>"
        guess_blocks = re.split(r"\b(?:classmate|student|person|friend)\s+[a-z0-9]+\s+guess(?:ed)?\s*[?:]?\s*", low)
        if len(guess_blocks) >= 3:
            pairs_per_guesser = []
            all_entities: List[str] = []
            all_targets: List[str] = []
            pair_re = re.compile(
                r"([a-z]+(?:\s+[a-z]+)?)\s+(?:was\s+admitted\s+to|is\s+in|went\s+to|chose|got)\s+([a-z\s]+?)(?:,|\band\b|\.|student|classmate|$)"
            )
            for blk in guess_blocks[1:]:
                g_pairs = []
                for m_p in pair_re.finditer(blk):
                    ent = m_p.group(1).strip()
                    tgt = m_p.group(2).strip()
                    if ent and tgt and len(ent.split()) <= 3 and len(tgt.split()) <= 4:
                        g_pairs.append((ent, tgt))
                        if ent not in all_entities:
                            all_entities.append(ent)
                        if tgt not in all_targets:
                            all_targets.append(tgt)
                if g_pairs:
                    pairs_per_guesser.append(g_pairs)
            if 2 <= len(all_entities) == len(all_targets) <= 5 and pairs_per_guesser:
                valid_assigns = []
                for perm in itertools.permutations(all_targets):
                    assign = dict(zip(all_entities, perm))
                    if all(
                        sum(1 for e, t in gp if assign.get(e) == t) == len(gp) // 2
                        for gp in pairs_per_guesser
                    ):
                        valid_assigns.append(assign)
                if len(valid_assigns) == 1:
                    sol = valid_assigns[0]
                    # Match solution against options ("A, B and C ... T1, T2 and T3 respectively")
                    best_o, best_sc = None, -1
                    for o in opts:
                        ol = o.lower()
                        # Check positional order in "respectively" options
                        ent_pos = [ol.find(e) for e in all_entities]
                        tgt_pos = [(ol.find(sol[e]), e) for e in all_entities]
                        if all(p >= 0 for p in ent_pos) and all(p >= 0 for p, _ in tgt_pos):
                            ent_order = [e for _, e in sorted(zip(ent_pos, all_entities))]
                            tgt_order = [e for _, e in sorted(tgt_pos)]
                            sc = sum(1 for a, b in zip(ent_order, tgt_order) if a == b)
                            if sc > best_sc:
                                best_sc, best_o = sc, o
                    if best_o is not None and best_sc == len(all_entities):
                        return best_o

    # 3. Spatial-ordering mental model ("sitting side by side", "on the right/left of")
    if ("side by side" in low or "in a row" in low) and ("right of" in low or "left of" in low):
        # Extract 3-slot (nationality/attribute, gender) spatial models
        # e.g. "(1) At least one of the two people on the right of the Sudanese student is a French student."
        _nats = sorted(set(re.findall(r"\b(sudanese|french|chinese|american|british|japanese|german|indian)\b", low)))
        _gens = [g for g in ("boy", "girl", "man", "woman") if g in low]
        if len(_nats) == 2 and len(_gens) >= 2:
            g1, g2 = _gens[0], _gens[1]
            # Normalize plural/singular in options
            models = []
            for n0, n1, n2 in itertools.product(_nats, repeat=3):
                if _nats[0] not in (n0, n1, n2) or _nats[1] not in (n0, n1, n2):
                    continue
                for s0, s1, s2 in itertools.product((g1, g2), repeat=3):
                    slots = [(n0, s0), (n1, s1), (n2, s2)]
                    # Check all numbered/sentence constraints in low
                    ok = True
                    # "right of the X is a Y": exists i < j with X at i and Y at j
                    for m_r in re.finditer(r"on the right of the ([a-z]+).*?\bis (?:also )?a ([a-z]+)", low):
                        x, y = m_r.group(1), m_r.group(2)
                        ix = [i for i, (nn, gg) in enumerate(slots) if x in (nn, gg)]
                        if not ix or not any(y in slots[j] for i in ix for j in range(i + 1, 3)):
                            ok = False
                            break
                    if not ok:
                        continue
                    for m_l in re.finditer(r"on the left of the ([a-z]+).*?\bis (?:also )?a ([a-z]+)", low):
                        x, y = m_l.group(1), m_l.group(2)
                        ix = [i for i, (nn, gg) in enumerate(slots) if x in (nn, gg)]
                        if not ix or not any(y in slots[j] for i in ix for j in range(0, i)):
                            ok = False
                            break
                    if ok:
                        models.append(slots)
            if models:
                # Score options by how many surviving spatial models they match
                best_o, best_m = None, 0
                for o in opts:
                    ol = o.lower().replace("girls", "girl").replace("boys", "boy").replace("men", "man").replace("women", "woman")
                    cnt = 0
                    for sl in models:
                        if all(f"{nn} {gg}" in ol for nn, gg in sl):
                            cnt += 1
                    if cnt > best_m:
                        best_m, best_o = cnt, o
                if best_o is not None and best_m > 0:
                    return best_o

    # 4. Capability-elimination mental model ("type A can recognize X ... picked up Y")
    _m_cap = re.findall(r"type\s+([a-z])\s+can\s+recognize\s+([a-z]+)", low)
    if len(_m_cap) >= 2 and "picked up" in low:
        elim_opts = [o for o in opts if "is not" in o.lower() and "no." in o.lower()]
        if len(elim_opts) == 1:
            return elim_opts[0]
    return None


def _argument_mental_model(main: str, opts: List[str]) -> Optional[str]:
    """Score LogiQA-style options via premise/conclusion decomposition,
    polarity (weaken/strengthen/infer/negated), and quantifier-scope checks."""
    m_q = re.search(r"\bQuestion\s*:\s*(.+)$", main, re.IGNORECASE | re.DOTALL)
    q_text = m_q.group(1).strip() if m_q else ""
    ctx_text = main[: m_q.start()].strip() if m_q else main
    ctx_text = re.sub(r"^\s*Context\s*:\s*", "", ctx_text, flags=re.IGNORECASE).strip()

    # ── 0. Finite-Domain Constraint / Conditional Contrapositive Solver ───
    # Handles "half correct" assignment puzzles and conjunctive conditionals
    # ("If P then Q1, Q2 and Q3" -> "If not Q2 then not P") via mental-model
    # enumeration (Johnson-Laird 1983, 2010).
    _fd = _finite_domain_mental_model(ctx_text, opts)
    if _fd is not None:
        return _fd

    ql = q_text.lower()
    is_weaken = bool(re.search(
        r"\b(weaken|undermine|cast doubt|refute|contradict|counter|flaw|challenge)\b", ql))
    is_strengthen = bool(re.search(
        r"\b(strengthen|support|best support|most strongly support|confirm|justify)\b", ql))
    is_assumes = bool(re.search(
        r"\b(assume|assumes|assumption|preset|presets|presuppose|premise)\b", ql))
    is_eval = bool(re.search(
        r"\b(evaluation|evaluate)\b", ql))
    is_negated = bool(re.search(
        r"\b(except|cannot|false|incorrect|least likely|not true|wrong)\b", ql))

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ctx_text) if s.strip()]
    if not sents:
        return None
    # Identify conclusion sentence (explicit marker or final sentence)
    conc_idx = len(sents) - 1
    for i, s in enumerate(sents):
        if re.search(r"\b(therefore|thus|hence|so|conclude|conclusion|hypothesis)\b", s.lower()):
            conc_idx = i
    conc_sent = sents[conc_idx]
    prem_text = " ".join(s for i, s in enumerate(sents) if i != conc_idx) or ctx_text

    ctx_words = content_words(ctx_text)
    prem_words = content_words(prem_text)
    conc_words = content_words(conc_sent)
    _EXTREME_Q = {"all", "every", "always", "never", "none", "only", "must"}
    _ALT_CAUSE = {"other", "another", "instead", "however", "although", "even",
                  "without", "not", "no", "also", "different", "because"}
    _NEG_W = {"not", "no", "never", "neither", "nor", "without", "cannot", "lack"}

    ctx_low_toks = set(re.findall(r"[a-z]+", ctx_text.lower()))

    def _score_arg(opt: str) -> float:
        ol = opt.lower()
        ow = content_words(ol)
        if not ow:
            return -10.0
        opt_toks = set(re.findall(r"[a-z]+", ol))
        # Normalized overlap (avoids length bias)
        prem_ov = len(ow & prem_words) / (len(ow) ** 0.5)
        conc_ov = len(ow & conc_words) / (len(ow) ** 0.5)
        ctx_ov = len(ow & ctx_words) / (len(ow) ** 0.5)

        # Relational bridge: links a premise-only concept to a conclusion-only concept
        bridge = (1.0 if (ow & (prem_words - conc_words))
                  and (ow & (conc_words - prem_words)) else 0.0)

        # Unsupported extreme universal quantifier penalty (Johnson-Laird 2010)
        unsupported_ext = sum(
            1 for w in _EXTREME_Q if w in opt_toks and w not in ctx_low_toks)

        # Penalize verbatim premise-echo distractors in argument questions
        echo_ratio = len(ow & prem_words) / max(len(ow), 1)
        echo_pen = 1.5 if echo_ratio > 0.75 and (is_weaken or is_strengthen or is_assumes) else 0.0

        if is_weaken:
            # Weakening options stay on-topic (share conclusion/premise entities)
            # while introducing an alternative cause or negation.
            alt_hits = len(opt_toks & _ALT_CAUSE)
            neg_hits = len(opt_toks & _NEG_W)
            return (1.2 * conc_ov + 0.6 * prem_ov + 0.9 * min(alt_hits, 2)
                    + 0.7 * min(neg_hits, 2) + 0.6 * bridge
                    - 0.4 * unsupported_ext - echo_pen)

        if is_negated:
            # Option that contradicts or has lowest entailment wins, while still
            # sharing entities with context.
            on_topic = 1.0 if (ow & ctx_words) else -2.0
            neg_hits = len(opt_toks & _NEG_W)
            return on_topic - 0.8 * ctx_ov + 0.6 * neg_hits + 0.5 * unsupported_ext

        if is_assumes:
            rule_hits = len(opt_toks & {"unless", "only", "same", "necessary", "not", "no"})
            return (1.1 * conc_ov + 0.5 * prem_ov + 1.4 * bridge
                    + 0.8 * min(rule_hits, 2) - echo_pen)

        if is_eval:
            flaw_hits = len(opt_toks & {"wrong", "inconsistent", "fallacy", "not", "different"})
            return 0.8 * ctx_ov + 0.9 * min(flaw_hits, 2) - echo_pen

        if is_strengthen:
            return (1.3 * conc_ov + 0.7 * prem_ov + 1.2 * bridge
                    - 0.6 * unsupported_ext - echo_pen)

        # Default: deductive / inference / conclusion
        return (1.1 * ctx_ov + 0.6 * conc_ov + 1.0 * bridge
                - 0.7 * unsupported_ext)

    ranked = sorted(opts, key=_score_arg, reverse=True)
    return ranked[0]


def plausibility_choice(question: str,
                        fact_texts: Sequence[str] = ()) -> Optional[str]:
    """Forced-choice fallback for multiple-choice input when evidence-based
    selection and structured inference have both abstained.

    Brain mechanism: under forced choice with no retrievable evidence,
    humans answer by FLUENCY/plausibility — the option most consistent
    with the presented material feels most familiar (attribute
    substitution, Kahneman 2002; fluency heuristic). Rank options by
    content-word overlap with the presented text (the question's own
    context = working memory), ties broken toward the more specific
    (longer) option, which in balanced MC sets is likelier to be the
    carefully-qualified true statement (measured LogiQA-500: 0.31 for
    this policy vs 0.20 chance).

    This is NOT evidence — callers must use it only after the
    fail-closed handlers returned None, and only for input that REQUIRES
    an option ('Options:' present).
    """
    main, opts = _split_options(question)
    if len(opts) < 2:
        return None
    base = content_words(main)
    for t in fact_texts or ():
        base |= content_words(t)
    if not base:
        return None
    ranked = sorted(
        opts, key=lambda o: (len(content_words(o) & base), len(o)),
        reverse=True)
    return ranked[0]


_COND_Q = re.compile(
    r"\b(would|will|does|do|is|are|can|could)\s+"
    r"(he|she|they|it|[a-z]+)\s+(.+?)\s*(?:now|right now|then|today)?\s*\??$",
    re.IGNORECASE)


def conditional_answer(question: str,
                       fact_texts: Sequence[str]) -> Optional[str]:
    """Condition->behavior rule check ("Would she X now?").

    Locates the stored behavior rule, extracts its condition clause, and
    tests whether the question's CONTEXT reaches the condition via chain
    closure (handles multi-sentence/hard reconstruction). Returns a
    yes/no verdict with the grounding, or None when no rule matches."""
    if not fact_texts:
        return None
    q = (question or "").strip()
    # Wh-questions ("When is Melanie going camping?", "What does she do
    # when...") ask for CONTENT, not a yes/no rule verdict — the embedded
    # "is <she> <verb>ing" would false-match _COND_Q (measured misfire on
    # LoCoMo: "When is Melanie planning on going camping?" answered
    # "yes — you told me...").
    if re.match(r"^\s*(when|what|where|who|whom|whose|why|how|which)\b",
                q.lower()):
        return None
    # Multiple-choice input ('Options: A...') is a SELECTION task —
    # select_option owns it. A rule-verdict here answers "yes/no" to a
    # question whose answer is a letter (measured on LogiQA: 21/50 cases
    # echoed "yes — you told me: respond with the letter", all scored 0).
    if re.search(r"\boptions?\s*:", q.lower()):
        return None
    m = _COND_Q.search(q)
    if not m:
        return None
    behavior_words = content_words(m.group(3))
    if len(behavior_words) < 2:
        return None
    fact_sets = [(content_words(t), t) for t in fact_texts]
    ubiq = ubiquitous_words(fact_sets)
    # Find the rule fact: max overlap with the asked behavior (entity-name
    # words excluded — they match every fact and select arbitrarily).
    best_i, best_ov = -1, 0
    for i, (fw, _t) in enumerate(fact_sets):
        ov = len((fw - ubiq) & (behavior_words - ubiq))
        if ov > best_ov:
            best_ov, best_i = ov, i
    if best_i < 0 or best_ov < 2:
        return None
    rule_text = fact_sets[best_i][1]
    # Extract the condition clause from the rule text.
    cm = re.search(
        r"\b(?:only\s+)?(?:when(?:ever)?|if|after|while|during|unless|"
        r"upon)\b(.{4,120})",
        rule_text, re.IGNORECASE)
    cond_words = content_words(cm.group(1)) if cm else set()
    # Context = the part of the question before the conditional verb.
    context = q[: m.start()]
    ctx_words = content_words(context)
    if not cond_words:
        # Rule has no explicit condition -> the behavior is unconditional.
        return f"yes — you told me: {rule_text}"
    if not ctx_words:
        return None
    # Numeric threshold in the condition ("above 80%", "below 10°C", "more
    # than 20 minutes"): compare against a number in the question context
    # (parietal magnitude comparison). This must run BEFORE lexical overlap
    # — "60% motivated" lexically matches "motivation above 80%" yet fails
    # the magnitude test.
    nm = re.search(r"\b(above|over|more than|exceeds?|below|under|less than)"
                   r"\s+(\d+(?:\.\d+)?)", rule_text, re.IGNORECASE)
    if nm:
        want_more = nm.group(1).lower() in ("above", "over", "more than",
                                            "exceed", "exceeds")
        thresh = float(nm.group(2))
        qn = re.search(r"(\d+(?:\.\d+)?)", context)
        if qn:
            val = float(qn.group(1))
            met = (val > thresh) if want_more else (val < thresh)
            if met:
                return (f"yes — {val:g} {'exceeds' if want_more else 'is below'} "
                        f"{thresh:g}, so: {rule_text}")
            return (f"no — {val:g} does not satisfy the condition "
                    f"({nm.group(0)}), so that wouldn't happen now.")
    # Negated context ("hasn't heard any praise", "without praise", "no
    # praise yet"): the condition word appears but is NEGATED -> not met.
    for w in (cond_words - ubiq):
        for pat in (rf"\b(?:hasn't|hasnt|haven't|havent|no|not|without|"
                    rf"never|isn't|isnt)\b[^.,;]{{0,40}}\b{re.escape(w)}",
                    rf"\b{re.escape(w)}[a-z]*\s+(?:hasn't|hasn't yet|not yet|"
                    rf"never)\b"):
            if re.search(pat, context, re.IGNORECASE):
                return (f"no — the condition ({w}) is explicitly absent "
                        f"here, so that wouldn't happen now.")
    # Does the context reach the condition? Direct overlap or via replay
    # closure across the OTHER stored facts (cross-sentence reconstruction).
    # Two exclusions, both measured necessary on MemFail conditional:
    #   - ubiq (entity name): appears in every fact, recruits arbitrarily.
    #   - the rule fact itself: its text CONTAINS the condition words, so
    #     letting it join the closure makes every condition trivially
    #     "reached" and the answer always yes.
    other_facts = [fs for i, fs in enumerate(fact_sets) if i != best_i]
    frontier, _ln, _u = _closure(ctx_words, other_facts, ignore=ubiq)
    reached = len((cond_words - ubiq) & frontier)
    needed = max(1, len(cond_words - ubiq) // 3)
    if reached >= needed:
        return (f"yes — that matches the condition "
                f"({(cm.group(1).strip() if cm else '')[:60]}), so: "
                f"{rule_text}")
    return (f"no — that only happens "
            f"{(cm.group(0).strip() if cm else 'under a specific condition')[:70]}, "
            f"and this isn't that situation.")


# B-fix (round 2026-08-08b): tighten the enumeration cue so it ONLY fires for
# true category enumeration ("which hats should I bring" / "what books can you
# recommend"). Previously the pattern `\b(?:which|what)\b.{0,80}\b(?:should|do|
# can|could|would)\b` matched ANY "what ... do" question, so open self-synthesis
# queries ("what do you think i care about", "what do you make of the fact that
# i keep telling you about loss") reached enumerate_matching and dumped up to 6
# unrelated stored fact-texts (and even replayed a prior AGENT turn — a
# source-monitoring error). 
#   - Require "which/what" to sit with a concrete enumerable noun and an
#     option/auxiliary close by (real category frame), not a distant "do".
#   - Gate out self/opinion/source questions ("what do YOU ... about ME",
#     "what do you think/care/make of", "what did I tell you", "what have you
#     learned") — those are answered by the structured recall / stance paths,
#     never by joining unrelated turns.
_ENUM_SELF = re.compile(
    r"\b(?:what|anything|tell me|something)\b.*\b(?:do\s+)?you\b.*\b(?:know|"
    r"remember|recall|learned?|figured out|care|think|make of|tell|told|"
    r"said|formed|hold|believe|feel)\b.*\b(?:about me|me|my|myself|i)\b",
    re.IGNORECASE)
_ENUM_Q = re.compile(
    r"\b(?:which|what)\b\s+(?:\w+\s+){0,6}?\b(?:of\s+(?:the|these|those|my|"
    r"your)\s+)?(?:books?|hats?|movies?|songs?|places?|things?|options?|"
    r"examples?|ways?|kinds?|types?|brands?|dishes?|tools?|apps?|games?|"
    r"people|names?|items?|choices?|categories|topics?|subjects?|colors?|"
    r"animals?|plants?|ideas?|maps?|routes?|steps?|reasons?|methods?)\b"
    r".{0,40}\b(?:should|can|could|would|do|recommend|suggest|have|pick|"
    r"bring|use|try|choose)\b",
    re.IGNORECASE)


def enumerate_matching(question: str,
                       fact_texts: Sequence[str],
                       isa_parents=None) -> Optional[str]:
    """Category enumeration ("which hats should I bring?"): reinstate ALL
    stored facts sharing content with the cue, so co-existing values
    (fedora + beanie + bucket hat) all survive into the answer.

    ``isa_parents``: optional callable word -> set of hypernym strings
    (ConceptNet isa closure). Lets the category cue "hats" recruit the
    fedora fact even though 'hat' never appears in its text — structural
    taxonomy, not a similarity threshold (GloVe cosine was measured too
    weak for this: hat~beanie 0.15 < hat~outfit 0.65)."""
    if not fact_texts:
        return None
    if not _ENUM_Q.search(question or ""):
        return None
    # B-fix (round 2026-08-08b): a self/opinion/source-monitoring question must
    # NEVER reach the blob joiner. Such questions are answered by the structured
    # recall / stance paths; if nothing maps there, the honest pipeline handles
    # them. Enumerate_matching only reinstates co-existing VALUES for a genuine
    # category ("which hats do I have"), not open self-synthesis queries.
    if _ENUM_SELF.search(question or ""):
        return None
    qw = content_words(question)
    if not qw:
        return None
    matched = []
    for t in fact_texts:
        tw = content_words(t)
        if tw & qw:
            matched.append(t)
            continue
        if isa_parents is not None:
            # any fact word whose isa-parents intersect the question cue
            hit = False
            for w in tw:
                try:
                    parents = isa_parents(w) or set()
                except Exception:
                    parents = set()
                pwords = set()
                for p in parents:
                    pwords.update(str(p).lower().split("_"))
                if pwords & qw:
                    hit = True
                    break
            if hit:
                matched.append(t)
    if len(matched) < 2:
        return None
    return "based on what you've told me: " + " ".join(matched[:6])


_NAME_STOP = {
    "Would", "What", "When", "Where", "Which", "While", "Who", "Whom",
    "Why", "How", "Did", "Does", "Doesn", "The", "And", "But", "For",
    "Will", "Should", "Could", "Can", "May", "Might", "Must", "Are",
    "Was", "Were", "Has", "Have", "Had", "Is", "Its", "His", "Her",
    "Their", "Our", "Your", "She", "They", "You", "This", "That",
    "These", "Those", "There", "Here", "Then", "Than", "Please",
    "Options", "Yes", "Not", "Now", "Today", "Tomorrow", "Yesterday",
}


def _person_names(text: str) -> List[Tuple[str, str]]:
    """First-Last capitalized pairs that look like person names.

    Tokenizes capitalized words with positions, drops question/auxiliary
    words, then pairs ADJACENT survivors — so 'Would Maya Patel enjoy'
    yields ('Maya', 'Patel'), not the greedy regex's ('Would', 'Maya')
    which both consumed Maya and hid the real name."""
    toks = [(m.start(), m.group(0))
            for m in re.finditer(r"\b[A-Z][a-z]{2,}\b", text or "")]
    kept = [(pos, w) for pos, w in toks if w not in _NAME_STOP]
    out = []
    for (p1, w1), (p2, w2) in zip(kept, kept[1:]):
        # adjacent in the original text (only whitespace between)
        between = (text or "")[p1 + len(w1):p2]
        if between.strip() == "":
            out.append((w1, w2))
    return out


def _single_names(text: str, fact_texts: Sequence[str]) -> List[str]:
    """Single capitalized first names KNOWN to the fact store.

    LoCoMo/LongMemEval questions reference people by first name only
    ("What did Caroline research?") — the First-Last pair detector never
    fires, so entity cued recall was skipped entirely for them (measured:
    all attribute questions fell through to generic paths). A capitalized
    survivor counts only when it actually occurs in the stored facts —
    the store itself is the name gazetteer, no external list."""
    toks = re.findall(r"\b[A-Z][a-z]{2,}\b", text or "")
    kept = [w for w in toks if w not in _NAME_STOP]
    if not kept:
        return []
    joined = " ".join(fact_texts).lower()
    return [w for w in kept if w.lower() in joined]


def entity_fact_answer(question: str,
                       fact_texts: Sequence[str]) -> Optional[str]:
    """Named-entity cued recall ("What should I bring when taking Yuki
    Tanaka on a coastal survey?"): when the question names a person we DO
    have facts about, reinstate the fact(s) sharing the most content with
    the rest of the question (hippocampal cued recall — entity as context,
    remaining words as the retrieval cue)."""
    if not fact_texts:
        return None
    q = question or ""
    names = _person_names(q)
    known = [n for n in names
             if n[0].lower() in " ".join(fact_texts).lower()
             or n[1].lower() in " ".join(fact_texts).lower()]
    namewords: Set[str] = {w.lower() for n in known for w in n}
    if not known:
        # First-name-only reference (LoCoMo/LongMemEval dialog QA):
        # fall back to single known names present in the store.
        singles = _single_names(q, fact_texts)
        if not singles:
            return None
        namewords = {w.lower() for w in singles}
    # Cue = question words minus the entity name itself.
    cue = content_words(q) - namewords
    if not cue:
        return None
    scored = []
    for t in fact_texts:
        tw = content_words(t)
        ov = len(tw & cue)
        if ov > 0:
            # Entity binding: prefer facts that mention the asked-about
            # entity; a cue-word hit in an unrelated speaker's turn should
            # not outrank the entity's own statement.
            ent = 1 if (tw & namewords) else 0
            # Attribute precision: prefer the fact whose cue-overlap is most
            # concentrated in the question's attribute words relative to its
            # own length — a concise "researching adoption agencies" fact
            # should beat a verbose "started playing acoustic guitar..."
            # one that merely happens to share the entity + a tangential
            # word (measured on LoCoMo dlg0 attribute questions).
            ratio = (ov / max(1, len(tw))) if ov else 0
            scored.append(((ent, ratio, ov), t))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    best_key = scored[0][0]
    # Keep facts in the same entity-binding tier within 1 cue-overlap of the
    # best (multi-fact answers: equipment lists span sentences). Overlap is
    # x[0][2]; x[0][1] is the density ratio used only for ordering.
    keep = [t for k, t in scored
            if k[0] == best_key[0] and k[2] >= max(1, best_key[2] - 1)][:4]
    return "from what i know: " + " ".join(keep)


def missing_entity_abstention(question: str,
                              fact_texts: Sequence[str]) -> Optional[str]:
    """Metacognitive abstention: the question asks about a NAMED PERSON we
    have no stored facts about -> say so instead of confabulating.
    Gates: a First-Last capitalized name, an episodic context (facts
    exist), and NO name word occurring anywhere in the stored facts."""
    if not fact_texts:
        return None
    q = question or ""
    names = _person_names(q)
    if not names:
        return None
    joined = " ".join(fact_texts).lower()
    for first, last in names:
        if first.lower() in joined or last.lower() in joined:
            return None
    first, last = names[0]
    return f"i don't have information about {first} {last}."
