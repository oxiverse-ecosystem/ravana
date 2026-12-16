# HANDOFF — RAVANA "true human-like" project

Owner's standing goal (verbatim): *"study and find all templates either for parsing
or generating responses; research how the brain truly works; don't just implement one
easy way — implement phase wise; chat with it, identify the templates and work on
them; then human likeness: if not human, find the root cause, investigate, research
and implement; finally true RAVANA: like human, learning, dynamic, curious, emotions
… no hardcodings except seed knowledge."*

Repo: `C:\Users\Likhith\Documents\projects\ravana`. Branch
`feat/brain-faithful-dehardcoding-and-script-cleanup`. Phase history and every
measurement live in `docs/PHASE_PLAN_TRUE_RAVANA.md` — read the last four sections
before touching anything.

---

## The one rule

**No hardcoding except seed knowledge.** The test for any constant: *can the system
change this itself, through experience?*

Allowed: closed-class/structural vocabulary, schema markers, hyperparameters,
adaptive exemplars, short state-selected lexicon tokens, relation→predicate maps,
and **seed knowledge about its own construction** (it has no body, no sleep cycle).

Forbidden: authored reply prose, per-topic answer tables, Q→A dicts, full-sentence
templates with slots.

---

## How to run

```bash
cd /c/Users/Likhith/Documents/projects/ravana
PYTHONDONTWRITEBYTECODE=1 uv run python -c "
import sys
sys.path.insert(0,'ravana-v2/src'); sys.path.insert(0,'ravana/src'); sys.path.insert(0,'ravana_ml/src')
from ravana.chat.engine import CognitiveChatEngine
e=CognitiveChatEngine(dim=64,seed=42,baby_mode=True,user_suffix='_probe')
print(e.process_turn('why does ice melt?'))"
```

* `scripts/chat_probe.py --out scratch/x.txt` — the 20-turn conversation probe; flags
  TEMPLATE / NO-QUESTION / ECHO / LEAK. Runtime template hits were 6/20 at the start
  of this stretch, **4/20** after Phase 24.
* `scripts/template_audit.py` — static authored-prose inventory (639/52,142 = 1.2%).
* **Never** run pytest concurrently with anything else, and never edit a file while a
  run imports it. `tests/unit` is 397 files: run it in chunks or in the background,
  never piped through `tail` (that hides progress).
* `tests/unit/test_no_silent_dead_code.py` must stay green (pyflakes: zero undefined
  names, zero unreachable statements).

---

## What landed recently (all measured, all in the phase plan)

| phase | mechanism | evidence |
|---|---|---|
| 17 | social acts by prototype over mean-**centred** vectors + background margin + formulaic gate | raw centroid cosine 0.839 → −0.124; 14/17; unseen closings route |
| 18 | self-report register: count only when asked, no bookkeeping units | "i hold 1579 propositions" gone |
| 20 | why-questions answer from CAUSES (`_causal_chain_from_graph`), not effects | "why do we sleep?" declines honestly |
| 21 | relevance guard REFUSED by its own numbers; clause-keyed definitions refused | 0.63 vs 0.62/0.60 — no bar exists |
| 22 | cause chain must END at the event (anchor = event for why, subject for how) | ice melt declines; rain form unchanged |
| 23 | one empathy clause per turn; POS gate for wrong-sense rows refuted | "feeling anxious is a lot." |
| 24 | page furniture (headings, list markers) dropped from web answers | basalt answer clean |
| 25 | experience questions get a stance, not a state dump | dream/hopes/regrets |

---

## Open items, with the blocker named

1. **Self-model ontology.** The Phase 25 stance clauses are fixed frames. The next
   genuine step is a typed self-model (substrate, cycles, access) from which the
   stance is *generated* — a data table, not more strings. Components are already
   introspectable (`hippocampal_replay`, `_consolidator`, `_learned_props`).
2. **Why-question relevance.** `why do rivers flood?` still accepts a subject-only
   sentence. Two vector routes measured and refuted (see prereg doc); the missing
   input is event semantics the 64-D space does not carry.
3. **Wrong-sense rows.** `global` → "Global is a cross-functional team that helps
   Cornell thrive worldwide"; `bees` → a fragment. Not detectable because the store
   records `source` but **no page title**. Fix is in storage, not filtering.
4. **Store junk keys.** Clause-keyed rows are refused now (`ice melt`, `rivers
   flood`); other junk exists and needs a review pass, not a blind purge.

Known pre-existing test failures (verified by stashing the diff and re-running):
`test_curiosity_gaps::test_engine_asks_about_a_novel_term_but_not_a_known_one`
(shared-store contamination), `test_sm_grounding_gate::test_hub_noun_confabulation_is_ungrounded`,
`test_web_snippet_source_quality::test_encyclopedic_snippet_surfaced_end_to_end`.

---

## Traps that cost time here

* **Measurement before implementation.** Three guards in this stretch were refuted by
  their own pre-registered numbers before shipping (POS gate, similarity relevance,
  seed scoping). Pre-register the falsifier; it is cheaper than a revert.
* **A guard's failure mode is what it deletes.** Phase 22's first attempt fixed one
  question and broke another one line away; the test caught it.
* **Route by question type, not by a verb list.** "the chain must end at the
  anchor" needs no vocabulary; "why vs how" is the question word.
* **A requested product decision is not a bug.** The `[source: …]` tag is deliberate;
  do not "fix" it without the owner.
