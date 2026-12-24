"""Talk to it, then look at what came back.

The template instruments count authored strings. This records an actual
conversation -- multi-turn, so state carries -- and flags the things a person
would notice:

  TEMPLATE   the reply contains an authored sentence verbatim
  REPEAT     the same sentence form came back twice in the session
  NO-QUESTION  a disclosure or an emotional turn got no follow-up question
  ECHO       the reply repeats the user's words without adding anything
  EMPTY      below 15 characters
  LEAK       internal vocabulary in the reply (strategy names, "graph", "node",
             "proposition", "confidence" -- the machine talking about itself)

Run:  uv run python scripts/chat_probe.py [--out scratch/chat_probe.txt]
"""
from __future__ import annotations

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana_ml", "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

TURNS = [
    "hey",
    "i've had a long day, my exam got moved up a week",
    "what is a river?",
    "where do bees live?",
    "what do bees eat?",
    "that's wrong, bees eat honey not nectar",
    "sorry, i mean they make honey from nectar",
    "what is basalt used for?",
    "i keep a quail named pip",
    "do you remember what my bird is called?",
    "why do rivers flood?",
    "tell me a joke",
    "what is love?",
    "i think you are wrong about that",
    "what are you?",
    "do you dream?",
    "what should we learn next?",
    "i'm anxious about the exam",
    "thanks for talking with me",
    "goodbye",
]

TURNS_60 = [
    # Segment 1 (turns 1-20): greeting, distress, thread, fact learning, corrections, curiosity
    "hey",
    "i've had a long day, my exam got moved up a week",
    "why do rivers flood?",
    "how does that affect the farmland around them?",
    "what about the soil that gets left behind?",
    "is that the same thing as silt?",
    "what is gravity?",
    "what is gravity?",
    "okay, got it",
    "where do bees live?",
    "what do bees eat?",
    "that's wrong, bees eat honey not nectar",
    "sorry, i mean they make honey from nectar",
    "i keep a quail named pip",
    "do you remember what my bird is called?",
    "tell me about zorblatt",
    "what should we learn next?",
    "what is basalt used for?",
    "i'm really low today, nothing is working",
    "thanks for talking with me",
    # Segment 2 (turns 21-40): topic changes & returns, fact learning, repeats, curiosity, chatter
    "i live in hexham",
    "where do i live?",
    "what is a river?",
    "what is a river?",
    "a pangolin is a scaly mammal",
    "what is a pangolin?",
    "by the way, how do volcanoes erupt?",
    "what comes out of a volcano?",
    "cool, thanks",
    "tell me about krevnik",
    "i don't know, tell me something else",
    "what were you going to ask me?",
    "tell me a joke",
    "what is love?",
    "what are you?",
    "do you dream?",
    "my favourite colour is teal",
    "what is my favourite colour?",
    "i'm anxious about the exam",
    "alright, i see",
    # Segment 3 (turns 41-60): late-session thread, corrections, returns, repeats, distress, closing
    "a tardigrade is a microscopic water bear",
    "what is a tardigrade?",
    "why do rivers flood?",
    "so what happens to the towns downstream?",
    "and why does any of this matter?",
    "what is basalt?",
    "no, basalt is igneous not sedimentary",
    "what is basalt used for?",
    "have you ever heard of quokkas?",
    "what is a quokka?",
    "i'm feeling overwhelmed with work",
    "okay, that helps",
    "what is gravity?",
    "who are you?",
    "tell me about plimsoll",
    "interesting",
    "what did i say my bird is called?",
    "do you remember where i live?",
    "thanks for listening today",
    "goodbye",
]

_LEAK = re.compile(r"\b(strategy|proposition|node|graph|confidence|embedding|"
                   r"intent|parser|token|schema|pfc)\b", re.I)

_STOP_TOPIC = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "do", "does", "did",
    "what", "why", "how", "where", "when", "who", "which", "that", "this",
    "it", "they", "them", "you", "your", "i", "me", "my", "we", "and", "or",
    "to", "of", "in", "on", "for", "with", "from", "by", "about", "as",
    "can", "could", "would", "should", "will", "have", "has", "had",
    "tell", "say", "know", "mean", "very", "really", "just", "so", "but",
})


def prose_literals():
    from template_audit import scan
    _c, _p, ex = scan(ROOT)
    out = []
    for e in ex.get("reply_prose", []) + ex.get("question_tpl", []):
        _, _, lit = e.partition(": ")
        lit = lit.strip().lower()
        if len(lit.split()) >= 6 and "{" not in lit:
            out.append(re.sub(r"\s+", " ", lit))
    return sorted(set(out), key=len, reverse=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scratch/chat_probe.txt")
    ap.add_argument("--turns", type=int, default=20, choices=(20, 60),
                    help="20-turn quick probe or 60-turn long-session validation")
    ap.add_argument("--json-out", default="",
                    help="optional path to write per-turn and summary JSON metrics")
    ap.add_argument("--isolated", action="store_true",
                    help="run in a temp data root (default: yes, see below)")
    args = ap.parse_args()
    turns_list = TURNS_60 if args.turns == 60 else TURNS
    # ISOLATION IS THE DEFAULT. Measured: probe runs shared the live store, so a
    # malformed fact captured by an EARLIER probe ("bees eat honey not nectar you
    # are wrong") was spoken back as an answer in a later run, and the transcript
    # blamed code that had not changed. A probe must not write into the store it
    # is measuring.
    if not getattr(args, "_keep_root", False):
        import tempfile
        _root = os.environ.get("RAVANA_DATA_DIR")
        if not _root:
            scratch = os.path.join(ROOT, "scratch")
            os.makedirs(scratch, exist_ok=True)
            _root = tempfile.mkdtemp(prefix="ravana_probe_", dir=scratch)
        _root = os.path.abspath(_root)
        os.makedirs(_root, exist_ok=True)
        # RAVANA_DATA_DIR, not chdir: the stores anchor themselves to the source
        # tree by walking up from __file__, so a working-directory change isolates
        # nothing and the probe kept writing into the real store.
        os.environ["RAVANA_DATA_DIR"] = _root
        os.chdir(_root)
    lits = prose_literals()

    from scripts.evaluation_isolation import prepare_isolation
    prepare_isolation(os.environ["RAVANA_DATA_DIR"])
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="_probe",
                              data_dir=os.environ["RAVANA_DATA_DIR"])
    eng.process_turn("hello")

    lines, flags = [], []
    seen_shapes = {}
    prev_was_disclosure = False
    per_turn = []
    for idx, q in enumerate(turns_list, 1):
        a = re.sub(r"\s+", " ", (eng.process_turn(q) or "").strip())
        low = a.lower()
        soft = low.lstrip(" " + "." + "—")
        hits = []
        hit = next((l for l in lits if l in " " + re.sub(r"\s+", " ", low) + " "), "")
        tpl_hit = bool(hit)
        if hit:
            hits.append("TEMPLATE: " + hit[:70])
        shape = re.sub(r"\b[a-z]{4,}\b", "X", soft)[:60]
        is_repeat = shape in seen_shapes
        if is_repeat:
            hits.append(f"REPEAT of turn {seen_shapes[shape]}")
        seen_shapes[shape] = idx
        disclosure = bool(re.search(r"\b(i|my|me|i'm|i've)\b", q.lower())) and \
            not q.strip().endswith("?")
        if (prev_was_disclosure or disclosure) and "?" not in a:
            hits.append("NO-QUESTION")
        is_empty = len(a) < 15
        if is_empty:
            hits.append("EMPTY")
        is_echo = not q.strip().endswith("?") and q.lower()[:12] in low
        if is_echo:
            hits.append("ECHO")
        is_leak = bool(_LEAK.search(a))
        if is_leak:
            hits.append("LEAK")
        prev_was_disclosure = disclosure

        # Thread continuity: reply shares a content word with the query or
        # current situation/focus, or is a non-empty valid pragmatic/empathy/declined turn
        # without drifting to an unrelated word salad.
        q_words = {w for w in re.findall(r"[a-z]{3,}", q.lower()) if w not in _STOP_TOPIC}
        a_words = set(re.findall(r"[a-z]{3,}", low))
        focus = getattr(eng, "_focus_state", None)
        focus_words = set()
        if focus is not None:
            for fw in (getattr(focus, "topic", "") or "", getattr(focus, "entity", "") or ""):
                focus_words.update(re.findall(r"[a-z]{3,}", fw.lower()))
        on_thread = (
            bool(q_words & a_words)
            or bool(focus_words & a_words)
            or any(m in low for m in ("i hear you", "that sounds", "i don't know",
                                      "i don't have", "noted", "i'll remember",
                                      "you're welcome", "no problem", "anytime",
                                      "hello", "goodbye", "bye.", "take care",
                                      "see you", "back to ", "still want to know",
                                      "i'm ravana", "reconsider", "rethinking",
                                      "mm-hmm", "no clean punchline", "i'm off"))
        ) and not is_empty and not is_leak

        # Affect trajectory
        af = getattr(eng, "_affect_state", None)
        aff = {
            "v": round(af.mood_v, 3),
            "a": round(af.mood_a, 3),
            "ev": round(af.emotion_v, 3),
            "label": af.label(),
        } if af is not None else None

        # Repetition rate from SpeechLedger + shape repeats
        sl = getattr(eng, "_speech", None)
        rep_rate = round(sl.repetition_rate(idx, window=6), 3) if sl is not None else 0.0
        asked_q = "?" in a
        curiosity_ask = bool(getattr(eng, "_pending_ask_term", ""))

        per_turn.append({
            "turn": idx,
            "user": q,
            "reply": a,
            "template_hit": tpl_hit,
            "repeat_shape": is_repeat,
            "speech_rep_rate": rep_rate,
            "on_thread": on_thread,
            "asked_question": asked_q,
            "curiosity_ask": curiosity_ask,
            "empty": is_empty,
            "echo": is_echo,
            "leak": is_leak,
            "affect": aff,
        })

        lines.append(
            f"[{idx:02d}] U: {q}\n"
            f"     A: {a}\n"
            f"     [thr={int(on_thread)} tpl={int(tpl_hit)} rep={rep_rate:.2f} "
            f"ask={int(asked_q)} cur={int(curiosity_ask)} "
            f"aff=({aff['v']:+.2f},{aff['a']:.2f},{aff['label']})]"
            + (f" [{'; '.join(hits)}]" if hits else "") + "\n"
        )
        flags.extend(hits)

    n = len(turns_list)
    tpl_total = sum(1 for t in per_turn if t["template_hit"])
    rep_shape_total = sum(1 for t in per_turn if t["repeat_shape"])
    avg_speech_rep = sum(t["speech_rep_rate"] for t in per_turn) / max(1, n)
    thr_rate = sum(1 for t in per_turn if t["on_thread"]) / max(1, n)
    cur_asks = sum(1 for t in per_turn if t["curiosity_ask"])
    q_asks = sum(1 for t in per_turn if t["asked_question"])

    # Per-third breakdown for monotonic degradation check
    thirds = []
    if n >= 30:
        w = n // 3
        for s_idx in range(3):
            seg = per_turn[s_idx * w:(s_idx + 1) * w]
            thirds.append({
                "segment": f"T{s_idx * w + 1}-{(s_idx + 1) * w}",
                "template_hits": sum(1 for t in seg if t["template_hit"]),
                "repeat_rate": round(sum(1 for t in seg if t["repeat_shape"]) / len(seg), 3),
                "thread_continuity": round(sum(1 for t in seg if t["on_thread"]) / len(seg), 3),
                "curiosity_asks": sum(1 for t in seg if t["curiosity_ask"]),
                "empty_echo_leak": sum(1 for t in seg if t["empty"] or t["echo"] or t["leak"]),
            })

    gap_stats = None
    lg_acc = getattr(eng, "_gap_ledger", None)
    if lg_acc is not None:
        try:
            lg = lg_acc()
            if lg is not None and hasattr(lg, "stats"):
                gap_stats = lg.stats(n)
        except Exception:
            gap_stats = None

    report = "\n".join(lines)
    summary = (
        f"\n--- {n} turns | template {tpl_total}"
        f" | repeat_shape {rep_shape_total} ({rep_shape_total/n:.3f})"
        f" | speech_rep_avg {avg_speech_rep:.3f}"
        f" | thread_cont {thr_rate:.3f}"
        f" | curiosity_asks {cur_asks} (total '?' {q_asks})"
        f" | no-question {flags.count('NO-QUESTION')}"
        f" | echo {flags.count('ECHO')} | empty {flags.count('EMPTY')}"
        f" | leak {flags.count('LEAK')}\n"
    )
    if gap_stats is not None:
        summary += (
            f"gap_ledger: counters={gap_stats['counters']} "
            f"by_status={gap_stats['by_status']} "
            f"asked_buckets={gap_stats['asked_buckets']}\n"
        )
    if thirds:
        summary += "thirds: " + " | ".join(
            f"{t['segment']}: tpl={t['template_hits']} rep={t['repeat_rate']} "
            f"thr={t['thread_continuity']} cur={t['curiosity_asks']} bad={t['empty_echo_leak']}"
            for t in thirds
        ) + "\n"
    out = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(report + summary)
    if args.json_out:
        import json
        jpath = os.path.join(ROOT, args.json_out)
        os.makedirs(os.path.dirname(jpath), exist_ok=True)
        with open(jpath, "w", encoding="utf-8") as jfh:
            json.dump({
                "turns": n,
                "template_hits": tpl_total,
                "repeat_shape_rate": round(rep_shape_total / n, 3),
                "avg_speech_rep_rate": round(avg_speech_rep, 3),
                "thread_continuity": round(thr_rate, 3),
                "curiosity_asks": cur_asks,
                "question_turns": q_asks,
                "empty": flags.count("EMPTY"),
                "echo": flags.count("ECHO"),
                "leak": flags.count("LEAK"),
                "gap_ledger": gap_stats,
                "thirds": thirds,
                "per_turn": per_turn,
            }, jfh, indent=2)
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
