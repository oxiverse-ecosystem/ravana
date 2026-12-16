# Self-model ontology — design (Phase 26)

Why: Phase 25 gave experience questions a stance, but the stance lives in fixed
frames chosen by `if` branches. Adding "do you get bored?" would mean another
branch and another string. A self-model should be **data the system can consult**,
with the answer generated from it.

## What a self-model has to represent

Three kinds of fact, and they behave differently:

| kind | example | how it is known | how it changes |
|---|---|---|---|
| **substrate** | no body, no senses | construction fact (seed) | never, at runtime |
| **cycles** | no sleep; replay runs when idle | construction + live counter | counter moves |
| **access** | can replay, cannot introspect raw weights | construction fact | never |

Metzinger's self-model theory (2003, *Being No One*) is the framing the repo
already leans on elsewhere: a self-model is a representational structure, not an
inner observer; what matters is which states it can represent *as its own*. Damasio
(1999, *The Feeling of What Happens*) separates the proto-self (a standing map of
bodily/functional state) from core consciousness (that map being modified by an
object). Northoff et al. (2006, *NeuroImage*) give the operational test the repo
already uses in `_route_self_experience`: self-referential processing is
functionally dissociable and precedes semantic retrieval. **[M]** — the mapping to a
symbolic architecture is engineering, not a claim about brains.

## Representation

```python
@dataclass(frozen=True)
class Mechanism:
    name: str                  # the system's own component vocabulary
    attrs: tuple[str, ...]     # attributes to PROBE on the engine
    counters: tuple[str, ...]  # state to report when it is present

@dataclass(frozen=True)
class Faculty:
    name: str                  # dream, hope, regret, boredom
    requires: tuple[str, ...]  # mechanisms the faculty presupposes
    shows: tuple[str, ...]     # mechanisms to report when a requirement is absent
    verb: str                  # for the frame: "i don't <verb>"
    noun: str                  # for the frame: "whether that counts as <noun>"
```

Presence is **probed, never asserted**: a mechanism exists iff one of its `attrs`
is present and not `None` on the live engine. That is the same discipline as
`_self_state_facts` (counters read defensively), and it means a component that is
removed from the build makes the corresponding faculty's answer change by itself.

Seed rows (documented as seed knowledge, allowed by the doctrine):

| faculty | requires | shows | why |
|---|---|---|---|
| dream | `sleep_cycle` | `hippocampal_replay` | no sleep cycle exists in this build; replay does |
| hope | `goal_planning` | `curiosity_drive` | a learning queue is the nearest real state |
| regret | `error_undo` | `correction_log` | nothing stored is flagged as undoable |
| boredom | `satiation` | `novelty_drive` | habituation exists; satiation does not |

## Generation (one frame per shape)

* requirement ABSENT → `"i don't {verb} — what i have is {mechanism}: {state}. whether that counts as {noun} is open. what do you think?"`
* requirement PRESENT → `"{mechanism} is running: {state}."` (no stance clause; the
  faculty is simply real for this system)

`{state}` comes from the counters (`"3 waiting to be replayed, 11 run"`), and the
Phase 18 register projector strips counts when the question did not ask for them.

## Falsifiers (pre-registered)

1. **A new faculty row must produce a new answer with no code change.** Add
   `boredom` to the table only; `do you get bored?` must answer in the stance shape
   and must NOT mirror the question back or recite a state dump.
2. **An absent requirement must be declined, not substituted.** If `sleep_cycle` is
   absent, the answer must not claim a sleep cycle and must name the mechanism it
   actually has.
3. **A present requirement must not produce the absence frame.** With `goal_planning`
   wired on, `do you have hopes?` must stop saying "i don't hope the way you do".
4. **Removing a mechanism must change the answer.** Delete `hippocampal_replay` from
   the engine in a probe; `do you dream?` must lose its replay clause (falling back
   to the absence-only stance). If it does not, presence is being asserted, not
   probed.

## What this does NOT do

It does not make the system conscious, and it must not claim to. Every row is a
statement about construction or live counters. The open question ("whether that
counts as X is open") stays in the frame precisely because the system cannot verify
the experiential claim, and asserting one would be the confabulation the rest of
this codebase works to prevent.
