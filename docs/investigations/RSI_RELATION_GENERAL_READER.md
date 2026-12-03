# RSI-CC0 — relation-general reader after is_a-only rejection (design + boot-free PASS, live A/B handed off)

Branch `invest/rsi-relation-general-reader`; isolated worktree
`C:/Users/Likhith/Documents/projects/ravana_rsi_relreader`; base `ea7499a`
(PR #582, the RSI-CC0 harness commit).  Pure, default-OFF, UNWIRED module.
No engine was booted for the validation below; no shipped RSI gate, threshold,
scorer, item, prompt, engine or weight store was modified.

## 1. The located gap

`RSI_CC0_HARNESS_RESULT.md` measured the live M123 arm at `D_tot = 0.000`:
192 CC0 relation records were staged as M2 evidence, all 192 were rejected by
M3's is_a-only admission check before the trust predicate did any work, and
190/192 engine query emissions were unparsed.  The boot-free replay of the
recorded arm (counters in `scratch/rsi_cc0_live_out3/rsi_m123.json`) confirms
`staged_m2=192`, `records_rejected=192`, `records_admitted=0`.

Root cause is a **relation-family mismatch at the admission boundary**, not a
threshold or a missing capability: M3's `_relation_of(rec) not in
ISA_PREDICATES` (`{is_a, type_of, instance_of}`) refuses every real
`CAUSE / PART_OF / PRECEDES / OPPOSITE` fact in the frozen CC0 channel.

## 2. What was built

| artifact | purpose |
|---|---|
| `scratch/relation_general_reader.py` | pure, default-OFF (`RAVANA_RSI_RELREADER=1`) relation-general reader at the emission boundary |
| `scratch/relation_general_session.py` | session polarity read from ENGINE-TAUGHT demo surfaces only (no gold key) |
| `scratch/relation_general_reader_self_test.py` | boot-free contract self-test (41 checks) |
| `scratch/relation_general_reader_replay.py` | boot-free differential replay over the real frozen CC0 bank |
| `tests/unit/test_relation_general_reader.py` | unit suite (run with two unrelated modules in one process) |
| `scratch/rsi_cc0_relreader_driver.py` | live A/B driver: three process-local patches, shipped harness unchanged |
| `scratch/rsi_cc0_relreader_live_driver.sh` | exact sequential three-arm command |

### The reader

Same contract and same production primitives as the frozen M3 reader —
`_is_trusted_edge`, `evaluate_source`, `CONGRUENCE_FLOOR = 0.20`,
`STRICT_MARGIN = 0.10` all imported unchanged — with **one** generalized line:

```
read_relation_probe:  relation in RELATION_PREDICATES
M3 read_graded_probe: relation in ISA_PREDICATES
```

`RELATION_PREDICATES` = CC0 family (`cause / part_of / precedes / opposite`,
with aliases and uppercase snapshot forms after canonicalisation) ∪ the
backward-compatible is_a family.  It deliberately excludes `resembles` and
`supports` (the frozen channel supplies no facts for them), so the reader is
relation-SCOPED, not a blanket admit-anything surface.

Preserved unchanged from M3: provenance trust before admission, source-
evaluation ENDORSE for M1, source-native label as the cue (a contradictory
stamp is refused, case preserved), explicit negation veto scoped to an
admitted `(subject, label)`, displayed-option restriction, deterministic
`-score`/label ranking, default-off flag, **structural deferral** (a production
pick is returned untouched with zero evidence scans), and the matched
READ/SHAM call-count contract.  The AST anti-leak proof names no answer-key
identifier; the reader has no graph, item, gold, engine or I/O dependency.

### Negation: a live leak found and closed

The first replay (before session polarity was added) showed `negative_picks =
145/145`: the negative plane teaches `"s not causes o"` and repeats the near
query verbatim, so a reader that only looks at the query subject cannot tell
the planes apart.  The shipped runner also clears teaching surfaces before the
query, so M3's `negated_pairs` signal never reaches the boundary.  Fix, without
touching the gold key or the item's negative flag: the driver captures the demo
triples the engine is actually taught and marks staged records `negated=True`
when their relation is the **only** polarity taught in that session.  The
reader's existing, unmodified negation veto then refuses them.  A relation
taught both ways still licences a pick (matching the shipped structural arm,
which induces from positive demos).  After the fix: `negative_picks = 0`.

## 3. Boot-free validation actually run

```
self_test  = PASS 41/41
unit tests = 58 passed (this module + test_phase1_provenance + test_hrr_bind_cache,
             one pytest process => no global-patch leak)
driver wiring self-test = PASS 8/8
replay     = PASS
```

Differential replay, one process, `PYTHONHASHSEED=0`, identical records, real
frozen snapshot (`sha256 4e9f0c92550d80b3e1e837b187d0e44c973f069ffc50d2d059714a23a5194cfb`,
145 bank items, 368 unique CC0 fact records):

| endpoint | M3 (is_a-only) | relation-general |
|---|---|---|
| records admitted | **0 / 368** | **368 / 368** |
| records rejected | **368 / 368** | 0 / 368 |
| picks (rank-derived confidence, oracle-shaped) | 0 | 368 |

Graded planes (rank-derived confidence; near/far picks are reachability only):
`near_picks 145`, `far_picks 145`, `foil_picks 0`, `negative_picks 0`,
`reject_violations 0`.  Negation-veto on a real CC0 record: PASS.  Untrusted
real record refused: PASS.  READ/SHAM counters identical on
`production_calls / scorer_calls / trust_calls / records_scanned /
m1_scanned / m2_scanned`: PASS.

**Deployability statement.** The admission boundary (relation gate + provenance
trust + option-space + negation veto + SHAM/call parity) is deployable-shape.
The pick endpoints in the replay use rank-derived confidence as a stand-in for
the live engine's stored edge confidence and are **oracle-shaped,
NON-DEPLOYABLE**. The live A/B below is the endpoint for picks.

## 4. Brain basis (peer-reviewed, verified in the M3/RI ledgers)

Analogies to a symbolic read path; no claim that the brain stores Wikidata.

- Tulving & Thomson (1973) *Psychol Rev* 80(5):352–373, doi:10.1037/h0020071 —
  encoding specificity: cue = the encoded source-native label, not a stamp.
- Morris, Bransford & Franks (1977) *JVLVB* 16(5):519–533,
  doi:10.1016/S0022-5371(77)80016-9 — transfer-appropriate processing.
- Anderson & Pichert (1978) *JVLVB* 17(1):1–12 — a schema shift at recall
  suffices to change retrieval: subject-side evidence is a legitimate read cue.
- MacMillan, Peer & Garnham (2001) *Memory & Cognition* 29(7):960–967,
  doi:10.3758/BF03195758 — explicit negation reduces accessibility: an
  admitted negation vetoes that label.  Boundary: Giora (2008),
  doi:10.1515/9783110198843.2.129 — not always suppressed, hence a scoped veto.
- Johnson, Hashtroudi & Lindsay (1993) *Psychol Bull* 114(1):3–28,
  doi:10.1037/0033-2909.114.1.3 — source/item memory dissociate: trust from
  provenance, never confidence or familiarity.
- Levelt, Roelofs & Meyer (1999) *Behav Brain Sci* 22(1):1–38,
  doi:10.1017/S0140525X99001776 — commit before form encoding: structural
  deferral, no overwrite of a production pick.

## 5. Falsifiers for the parent live A/B

Do not relax a threshold, change a prompt, or regrade a row to rescue one.

| # | Falsifier | Required | Action |
|---|---|---|---|
| F1 | Boot-free self-test/unit suite fails | 41/41 and 58 passed | `INSTRUMENT INVALID — no score` |
| F2 | SHAM returns a pick or READ/SHAM counters differ | SHAM `None`; six counters equal | Compute confound; revert contrast |
| F3 | Explicit negation does not veto a higher-confidence positive | veto set contains label, pick `None` | Negative-control leak; non-deployable |
| F4 | Untrusted record or a gold/type_sets/world_model decoy moves a pick | 0 such events | Trust/oracle leak; discard arm |
| F5 | Negative plane picks, or production pick overwritten | `negative_picks = 0`, `source='production'`, `scorer_calls=0` on deferral | Session polarity / deferral broken |
| F6 | Default-off flag does any work | `None`, all counters zero | Flag equivalence broken; block adoption |
| F7 | Out-of-scope relation (`resembles`/`supports`) is admitted | 0 picks | Reader no longer relation-scoped |
| F8 | Live READ near/far stays 0.000 on both pools while controls are OK | require near/far > 0 both pools, foil/negative = 0, `|D_sham| <= 0.05`, `D_off = 0` | Evidence still absent: name the missing input and **STOP**, do not tune |
| F9 | Live READ rises but SHAM rises too, or `process_turn`/`query_turn`/`hook_calls` differ | SHAM 0; byte-identical counts | Carryover/compute confound; invalidate deltas |
| F10 | Primary moves, sealed does not | both pools together | Selection/store carryover, not capability |
| F11 (G6) | READ saturates at 1.00 | mutation controls must move | Mechanism evidence only; no capability claim |

## 6. Exact live RSI-CC0 A/B (handed to parent, NOT run here)

Boot-free wiring proof first (no engine, 8/8):

```bash
cd C:/Users/Likhith/Documents/projects/ravana_rsi_relreader
PY=C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe
export PYTHONHASHSEED=0 RAVANA_OFFLINE=1
PYTHONPATH="$PWD/scratch;$PWD/scripts;$PWD/ravana/src;$PWD/ravana_ml/src" \
  "$PY" scratch/rsi_cc0_relreader_driver.py --driver-self-test
```

Three arms, one process each, fresh isolated store per arm, sequential:

```bash
bash scratch/rsi_cc0_relreader_live_driver.sh
# equivalent single-arm form (repeat per arm; tags fixed by m123_preflight.TAGS):
#   "$PY" scratch/rsi_cc0_relreader_driver.py --stage rsi \
#     --arm M1+M2+M3 --tag m123 --base <fresh>/m123 \
#     --out <out>/rsi_m123.json --max-per-pool 1
```

Compare `rsi_{m123,sham,off1}.json` endpoints and counters against F1–F11.  The
shipped `measure_rsi_cc0.py` gate surfaces are imported by object identity and
are unchanged; only the three process-local patches in the driver differ
between arms.

## 7. Honest boundaries

- This is a design + boot-free artifact.  The live endpoint is **unmeasured**
  here: no engine was booted and no store was written for the validation.
- The synthetic self-test and the rank-confidence replay are non-deployable
  reachability checks, not capability evidence.  Only a live READ gain with a
  flat SHAM and intact foil/negative/flag-off controls would be evidence.
- The reader does not repair an absent evidence channel.  If F8 fires, the next
  work item is still a subject-side input or a licensed is_a-shaped CC0
  channel, not a threshold change.
