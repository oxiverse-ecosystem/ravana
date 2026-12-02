# RI-CC0 — relation induction with a real, declared evidence channel (CLEAR, with G6 caveat)

Branch `invest/ri-realchannel` (worktree `ravana_ri_realchannel`), base `main` @ `cffeec3`.
Companion pre-registration (written before any run): `RSI_REALCHANNEL_PREREG.md`.
Probe `scratch/ri_realchannel_probe.py`; decisions `scratch/ri_realchannel_results.json`;
stdout `scratch/ri_realchannel_run.log`; pure module `scratch/ri_realchannel_evidence.py`.
The recorded RSI rows used by the contrast (`scratch/rsi_focus_live_rows.json`) are
force-added to this branch so the contrast is reproducible offline.

## Outcome

**Pre-registered criterion CLEAR; the headline 1.00 is G6-saturated and is NOT capability
evidence. The informative signals are H1 (real) and H2 (honest limit).** Option (a) and
option (b) of the delegated question are both answered: a real declared channel plus a
brain-grounded mechanism performs **relation-guided selection** on held-out real facts
(H1 = 86/86 against inverted credibility), while the same mechanism yields **0 picks on
RSI's arbitrary gold**, demonstrating that RSI cannot be a capability test without a
benchmark redesign. No gate, threshold, item, prompt, scorer, engine or production file
was changed. The new module is pure, default-OFF and unwired.

## What was built

| artifact | purpose |
|---|---|
| `scratch/ri_realchannel_probe.py` | boot-free A/B over 86 relation-switch + 49 held-out items, all built from real CC0 facts; 9 controls + 2 post-hoc hard diagnostics |
| `scratch/ri_realchannel_results.json` | every per-row decision (relation induced, admitted statement URLs, scores, margin, pick, reason) |
| `scratch/rsi_reltarget_wikidata_raw.json` | frozen CC0-1.0 Wikidata snapshot (368 usable real assertions) reused as the declared channel |
| `scratch/ri_realchannel_evidence.py` | pure, default-OFF (`RAVANA_RI_REALCHANNEL=1`) selector; imports production primitives UNCHANGED; AST self-proof; no production import |

New declared input channel: for any subject, **all** its real CC0 assertions across CAUSE /
PART_OF / PRECEDES / OPPOSITE, each with statement URI, rank-derived credibility and
provenance. It is a licensed, frozen, independent source — never the item bank's gold key,
world model, type sets or domains. Demos are other subjects' real facts (≥2, per
Gick & Holyoak 1983); the query subject and its target are held out of the demos.

## Measured results (one process, PYTHONHASHSEED=0, identical state)

| endpoint | value | reading |
|---|---|---|
| Set A relation-switch, FULL | 86/86 = **1.00** | G6-saturated by construction (options contain exactly one admitted R-target) |
| Set A, OFF / SHAM | 0 / 0 picks | default-off + wrong-tag provenance intact |
| Set B held-out, FULL | 49/49 = **1.00** | G6-saturated: foils drawn outside the subject's targets |
| Set B, OFF / SHAM | 0 / 0 picks | as above |
| **H1 credibility inversion (post-hoc)** | **86/86 = 1.00** | **real signal**: wrong target at cred 1.0, correct at 0.2; pick still follows taught relation → relation-driven, not credibility-driven |
| **H2 same-relation ambiguous (post-hoc)** | **0/31 = 0.00** | **honest limit**: several real facts of the SAME relation displayed → no information distinguishes them |
| C9 relation-switch | 25/25 pairs both correct = 1.00 | pick follows taught relation |
| C3 negation veto / C7 order invariance | 0 wrong picks / 135 of 135 invariant | controls OK |
| C1 AST / C2 licence+provenance / C8 oracle | 0 leaked ids / all CC0+URI / 1.00 | instrument valid |
| **RSI contrast** | **0 picks in 288 rows** (144 have channel records, 0 name a displayed option) | **no real channel fact can name RSI's arbitrary gold** |

### Why the 1.00 needs the caveat

The pre-registered item builder made foils that are **not** the query subject's real
targets, so only one channel record is admissible and the pick is correct by
construction. That tests plumbing, not capability. The two post-hoc hard diagnostics
(added after seeing saturation, clearly labelled, *not* used to move the verdict) separate
the signals: H1 shows the pick is genuinely driven by the demo-induced relation and
resists a strong credibility lure; H2 shows that when the relation alone cannot identify
a target, the mechanism fails completely. **The deployable signal is relation-guided
evidence selection, not general relation induction to an arbitrary target.**

## Brain mechanism — peer-reviewed ledger

Mapping is an analogy to a symbolic read path, not a claim that the brain stores Wikidata.

- **Gick, M. L., & Holyoak, K. J. (1983)**, Schema induction and analogical transfer,
  *Cognitive Psychology* 15(1):1–38, doi:10.1016/0010-0285(83)90002-6 — *verified* against
  PsycNET, ScienceDirect and UMich records: "two prior analogs … derived a problem schema …
  predictive of subsequent transfer." **SUPPORT** for ≥2 demos → schema → transfer.
- **Holyoak, K. J., & Thagard, P. (1997)**, The analogical mind, *American Psychologist*
  52:35–44 — *verified* (UCLA PDF, PhilPapers): multiconstraint theory; comparison of
  multiple analogs induces a schema that facilitates transfer. **SUPPORT** (theory).
- **Gentner, D., & Namy, L. L. (2006)**, Analogical processes in language learning,
  *Current Directions in Psychological Science* 15(6), doi:10.1111/j.1467-8721.2006.00456.x
  — *verified* (SAGE + Northwestern PDF): comparison highlights relational commonalities.
  **SUPPORT** for relation-over-attribute selection.
- **Gentner (1983)** structure mapping, *Cognitive Science* 7(2):155–170,
  doi:10.1207/s15516709cog0702_3; **Tse et al. (2007)** schema assimilation, *Science*
  316(5821):76–82, doi:10.1126/science.1135935; **McClelland, McNaughton & O'Reilly
  (1995)** complementary learning systems, *Psychological Review* 102(3):419–457,
  doi:10.1037/0033-295X.102.3.419 — **SUPPORT** (schema formation / storage analogy).
- **Johnson, Hashtroudi & Lindsay (1993)** source monitoring, *Psychological Bulletin*
  114(1):3–28, doi:10.1037/0033-2909.114.1.3 — **SUPPORT**: trust read from provenance,
  not from credibility (H1 confirms the pick ignores a credibility lure).
- **Tulving & Thomson (1973)** encoding specificity, *Psychological Review*
  80(5):352–373, doi:10.1037/h0020071 — **SUPPORT**: the M2 type-label channel cannot
  retrieve a relation-target trace; explains the prior F7 root cause.
- **Eichenbaum et al. (2009)** relational memory, *Frontiers in Neuroscience*,
  doi:10.3389/neuro.01.023.2009; **Yassa & Stark (2011)** pattern separation, *Trends in
  Neurosciences* 34(10):515–525, doi:10.1016/j.tins.2011.06.006; **Tomasello (2000)**
  item-based role schemas, *Trends in Cognitive Sciences* 4(6):209–214 — **ANALOGY**.
- **EXTRAPOLATION (flagged):** mapping hippocampus/neocortex ↔ buffer/graph, and treating
  a forced-choice pick as "transfer." H2 is an empirical information limit of this
  instrument, not a neural claim.

## Answer to the delegated question

- **(a) Real channel supplied:** yes — a licensed, frozen CC0 relation-target channel,
  with the mechanism selecting a real target for a held-out subject under source
  monitoring, resisting a credibility lure (H1).
- **(b) RSI needs redesign:** yes — with the relation given free and 144 subjects having
  channel records, 0/288 rows name a displayed option, so no real channel can carry an
  arbitrary hash-picked gold. This is an information-deficit proof, not a threshold fault.

## Implementation status

- Module is pure and **default-OFF** (`RAVANA_RI_REALCHANNEL=1` only); flag equivalence
  verified: unset ⇒ `None` before touching input; set ⇒ pick; AST independence passes.
- Imports production `schema_induction` primitives **unchanged**; not imported by any
  production file; no engine boot, no store write, no network at import; no gate/scorer/item
  change. Kept as evidence + reusable channel, **not wired** into RSI, TRA-K, M1/M2/M3.

## Reproduce (boot-free)

```bash
cd C:/Users/Likhith/Documents/projects/ravana_ri_realchannel
PYTHONHASHSEED=0 PYTHONPATH="C:/Users/Likhith/Documents/projects/ravana_ri_realchannel/ravana/src" \
  C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe \
  scratch/ri_realchannel_probe.py
```

## Exact next A/B (handed to parent)

Same probe, one process, fresh identical state, change ONLY the channel arm; require H1
stays ≥0.80 and H2/SHAM/negation/flag-off unchanged:

1. **Real vs SHAM**, already in the probe: `FULL` (CC0-provenanced) vs `SHAM`
   (wrong-tag) on the 86 set-A items — expect 86 vs 0 picks.
2. **Channel-density sweep** on set A: leave demos and options fixed, vary the channel
   from 1 → all real statements per subject; measure pick stability and H1. This tests
   whether added real evidence changes the relation-guided choice or only adds noise.
3. **RSI redesign gate** (the decisive one): rebuild an RSI-style bank whose gold target
   is a *real* CC0 relation fact and whose options are drawn from the same channel, then
   run `M1+M2+M3` vs `SHAM` on fresh stores; require near/far > 0 with foil/negative = 0.
   Until that bank exists, no RSI scoring change can be capability evidence.
