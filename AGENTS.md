# AGENTS.md — Architectural Doctrine for RAVANA

## 1. Core Principle: Learn Mechanisms, Never Hardcode Language

RAVANA is a **brain-inspired cognitive architecture**, not an LLM wrapper or a template chatbot.
Every change must pass the deciding test:

> **Can RAVANA learn, adapt, or generalize this by itself through experience?**

### Forbidden
- **Never** hardcode slang, idioms, per-topic/per-entity reply dictionaries, Q→A lookup tables, or canned multi-sentence essays.
- **Never** patch a single failing phrase (e.g. `"catch you later"`, `"not bad"`) with a one-off regex or word-ban list. Language evolves continuously (new slang, new words, new constructions).
- **Never** bypass a failing mechanism with a string heuristic when a structural or learning mechanism is missing.

### Allowed (Seed Knowledge & Mechanisms)
- Closed-class structural/grammatical vocabulary (pronouns, prepositions, auxiliaries, wh-operators, determiners).
- Structural & neuro-inspired mechanisms:
  - **Parsing / Comprehension (Hickok–Poeppel Dual-Stream + Gleitman Syntactic Bootstrapping):** Infer unknown verbs from syntactic frames (`NP + V(-s) + PP`), learn `(verb, prep)` frames dynamically into `verb_frames`, and keep closed-class wh-syntax authoritative over bag-of-words similarity.
  - **Slang & Pragmatic Speech Acts (Tomasello Usage-Based Acquisition + Construction Grammar + Basal Ganglia Chunking):** Learn new slang and multi-word constructions from distributional context and conversational teaching (`learned_constructions`, `EmergentCategoryLearner`) rather than frozen phrase lists.
  - **Source Monitoring & Perspective (Johnson 1993 SMF + TPJ Deictic Shift + Broca's Agreement):** Keep `USER` vs. `SELF` attribution strict (`"what did I tell you"` → user episodic memory; `"what did YOU say"` → agent reply store), and shift person with full morphosyntactic agreement (`i am` → `you are`, never `you am`).
  - **Affect & Appraisal (Scherer CPM + Barrett Constructed Emotion):** Generalize OOV affect words via distributed semantic projection in GloVe space, respect negation scope (`not bad` ≠ `bad`), and separate ACC error detection from ToM distress (`"everything went wrong"` is distress, not a correction).
  - **Generation (Levelt Conceptualizer → Formulator):** Compose replies from live cognitive state (`_self_state_facts`), graph relations (`SurfaceRealizer`), and learned propositions.

---

## 2. How to Investigate & Fix Any Issue

1. **Chat with RAVANA first** (or run `scripts/chat_probe.py`) and read the transcript for unnatural, robotic, or wrong-source replies.
2. **Find the root cause** in the cognitive pipeline — ask *why* the mechanism failed rather than patching the surface string.
3. **Research how the human brain solves that problem** (psycholinguistics, cognitive neuroscience, memory/affect literature) before designing the code fix.
4. **Verify after your final edit:**
   - Run `uv run python -m pytest tests/unit/test_no_silent_dead_code.py -q` and targeted unit tests **serially** (never run pytest concurrently — SQLite stores will lock).
   - Re-run `scripts/chat_probe.py` and `scripts/template_audit.py` to confirm templates did not regress.
   - Isolate probes with `RAVANA_DATA_DIR` pointing to a temp directory so test/probe runs never pollute the live knowledge store.
