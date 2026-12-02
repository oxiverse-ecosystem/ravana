# WFA GloVe-present unblock — HRR role-binding cache (default-OFF)

**Branch/worktree:** `perf/hrr-encode-cache` from `main` @ `cffeec3`, worktree
`C:/Users/Likhith/Documents/projects/ravana_hrr_encode`. The worktree has its
**own copy** of `weights/` (pkl, db, GloVe npz) and `data/`; the parent store was
never booted or written by this investigation. **No gate, threshold, item,
prompt, scoring rule or production default was changed.**

## Problem

`WFA_GLOVE_BOOT_MEMO.md` recorded the completed no-GloVe full run (855.5 s) and
the GloVe-present run timing out at 3600 s. Reprofile after the GloVe memo
(13-turn PD slice, 6.24 M calls): `ConceptGraph.add_edge` 4.614 s / 6,419 calls,
`_hrr_encode_hook` 4.404 s, `DualCodeSpace.encode_fact` 4.293 s,
`hrr_bind` 3.346 s, `numpy.fft._raw_fft` 3.028 s / 57,939 calls. The repeated
work is three FFT circular convolutions per graph edge — one per role/filler
pair — even when the same relation word and atom recur thousands of times.

## Mechanism (engineering optimisation, no cognitive mechanism change)

`DualCodeSpace.bind_role(role, filler_word)` is the single binding primitive.
With **`RAVANA_HRR_BIND_CACHE=1`** (only the literal `1`; unset/`0`/anything else
leaves the original path untouched), the engine computes each unique
`(role, atom-array)` binding once, stores `(role_array, atom_array, bound_vector)`,
and returns `bound_vector.copy()` to every caller. Entries validate by **array
identity**, so replacing a role or atom vector invalidates them;
`clear_bind_cache()` is an explicit invalidation hook. The default path is a
two-line refactor of the original expression (`hrr_bind(self.role(role),
self.atom_hrr(filler_word))`) with the same evaluation order.

Brain grounding (analogy only; this changes no cognitive mechanism): repeated
stimuli elicit reduced cortical processing while preserving the representation
(Grill-Spector, Henson & Martin, 2006, *Trends in Cognitive Sciences* 10(1):14–23,
doi:10.1016/j.tics.2005.11.006); the HRR binding being reused is the same
unitary-role circular convolution specified by Plate (2003, *Holographic Reduced
Representation*) and already used for integrative encoding in this codebase
(Zeithamova & Preston, as cited in `hrr_reasoner.py`). The optimisation reuses the
*identical* vector instead of changing what is stored or recalled.

## Scratch evidence (boot-free, production functions unmodified)

`scratch/bootfree_hrr_bind_cache.py` monkeypatches only `bind_role` locally;
production code was untouched until the scratch arm cleared. Two runs with
`PYTHONHASHSEED=0` produced identical digests and `SCRATCH_VERDICT=PASS`:

| check | result |
|---|---|
| `encode_fact` arrays, 300 triples, BASE vs CAND | `np.array_equal` all 300 |
| graph + HRR digest, 2,000 hook writes | `9f46671e…d49` on **both** arms |
| cold `pickle` reload + 12 continued writes | pre/post digests equal |
| copy independence (mutate a returned binding) | cache unaffected |
| 6,419 encodes, BASE/CAND/BASE2/CAND2 | 4.821 / 0.344 / 4.262 / 0.372 s → **14.0×** (repeat run 16.4×) |

`GRAPH_COUNTS_BASE=60 nodes 60 edges`; the digest covers node labels, graph
edge fields and `relation_vector` bytes, provenance, all HRR fact arrays, atoms,
subject index and per-verb object pools. Cross-process digest stability required
mirroring the production hook's `#suffix` strip (otherwise Python's hash-seeded
OOV atoms vary per process) — the final scratch uses the production-equivalent
hook.

## Production flag controls

| control | result |
|---|---|
| `tests/unit/test_hrr_bind_cache.py` + `tests/unit/test_hrr_reasoner.py`, one pytest process, import verified from worktree | **9 passed** |
| flag unset / `0` / `false`: no cache reads or writes, bind equals original expression | PASS |
| flag `1`: bind byte-equal, fresh array per caller, mutation cannot poison cache, 1 entry per unique pair | PASS |
| atom replaced after caching | identity guard recomputes; `clear_bind_cache` empties |
| graph + HRR digest and cold-pickle reload across flags | equal |
| 4-turn GloVe-present two-arm boot on separate store copies (`scratch/boot_equivalence.py`) | replies equal; OFF/OFF2 control digest equal; OFF/ON digest equal `e160be72…7be` → **PASS** |

Boot digest initially differed because new conversation edges carry a wall-clock
`ingested_at` stamp. A repeated-baseline OFF/OFF2 control isolated it (exactly
one differing field, the stamp), and the digest now excludes only `ingested_at`
/ `timestamp`. No real graph or HRR state difference was found.

Focused A/B on the harness's own 3-item PD slice with both existing flags on,
separate GloVe-present store copies, identical 22,008 edges at the end:
`RAVANA_HRR_BIND_CACHE` unset **10.43 s** vs `1` **5.82 s** → **1.79×** end-to-end
(`scratch/profile_flag_ab.py`). Microbenchmark gain is larger because other
per-turn engine work is unaffected.

## Exact full-run command (GloVe present, cache flag ON)

Run from the isolated worktree; remove any stale summary first. The worktree's
`weights/` and `data/` contain the copied GloVe artifacts — do **not** hide them.

```bash
cd C:/Users/Likhith/Documents/projects/ravana_hrr_encode
rm -f scratch/learn5_wfa_summary.json scratch/learn5_wfa_probes.jsonl
LOG=scratch/wfa_full_glove_hrr_cache.log
printf "RUN_START %s\n" "$(date)" > "$LOG"
PYTHONPATH="C:/Users/Likhith/Documents/projects/ravana_hrr_encode/ravana_ml/src;C:/Users/Likhith/Documents/projects/ravana_hrr_encode/ravana/src;C:/Users/Likhith/Documents/projects/ravana_hrr_encode/." \
RAVANA_OFFLINE=1 PYTHONHASHSEED=0 RAVANA_PRIOR_ACT_TRACE=1 \
RAVANA_GLOVE_BOOT_MEMO=1 RAVANA_HRR_BIND_CACHE=1 \
timeout 3600 C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe \
  -c "import sys; sys.path.insert(0,'scripts'); import measure_learn5_wfa as w; sys.exit(w.main([]))" \
  >> "$LOG" 2>&1
echo "WFA_FULL_EXIT=$? $(date)" >> "$LOG"
```

Omitting `RAVANA_HRR_BIND_CACHE=1` gives the matched full-bank OFF control. No
full 272-item verdict is claimed here: the parent run is the deliverable that
must consume these commands and compare against the 855.5 s no-GloVe endpoint.

## Artifacts

- `scratch/bootfree_hrr_bind_cache.py` / `.log` — boot-free A/B, digest and speed
- `scratch/boot_equivalence.py` / `.log` — GloVe-present boot equivalence + baseline control
- `scratch/profile_flag_ab.py` / `.log` — focused 3-item harness-slice speedup
- `tests/unit/test_hrr_bind_cache.py` — regression tests
- Production change: `ravana/src/ravana/core/dual_code_space.py` (default-off flag only)
