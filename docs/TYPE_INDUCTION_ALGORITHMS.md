# Inducing a Semantic Type Inventory Without an LLM

Goal: from a corpus, assign each content word a discrete **category id** so runtime can map `question word -> category` and `stored value -> category` and match when no surface word is shared
(identity ~ transgender woman, relationship status ~ single, activities ~ pottery/camping/painting, occupation ~ counselor, location ~ Sweden). No LLM, no pretrained neural encoder.
`data/glove/glove.6B.100d.txt` (400k types, 100d) is allowed.

**Verdict: at 400 turns (~6k tokens) no corpus-induced method beats random assignment.** The cheapest method that works at 10^6 is selectional preference; everything else needs 10^7-10^8. So induce
the *inventory* offline on a real corpus and assign at runtime from GloVe prototypes — two problems, two data requirements.

| Method | Tokens to beat random | Runtime cost | Works at 6k? | Role |
|---|---|---|---|---|
| Brown clustering (1992) | 10^6-10^7 usable; 4x10^7 for cited quality | O(V*C^2 + N) | No | Offline inventory builder |
| Selectional preference (Resnik 1996) | ~10^6 (shown at 0.5-1M) | O(N*w) + O(V_slot*K)/EM pass | No, but closest | Slot/attribute typing |
| PPMI + truncated SVD (2014/15) | 10^7 first usable, 10^8 reliable | O(N*w); SVD O(nnz*d) | No | Offline vectors (skip: GloVe exists) |
| WordNet supersenses | n/a (downloaded) | O(1) | Yes, but forbidden | Comparison baseline only |
| **GloVe + seeded prototypes** | baked into the vectors | O(|V|*A*d) | **Yes** | **Recommended** |

## 1. Brown clustering (Brown, deSouza, Mercer, Della Pietra & Lai 1992)

Repeatedly merge the cluster pair whose merge costs least mutual information until `C` classes remain. A word's class is a **prefix** of its binary-tree bit string, so one run gives every granularity
at once.

| | |
|---|---|
| Inputs / outputs | Tokenized, sentence-segmented corpus + target `C` -> bit string per type; cluster = any prefix |
| Complexity | Naive O(V^5); improved O(V^3) per merge sequence; practical O(V*C^2 + N) (Liang 2005; Derczynski et al. 2015 write O(k^2*V)) |
| Corpus in the paper | 365,893,263 words, 260,741 types -> 1,000 classes, mean class 260 words |
| Quality signal | Class 3-gram perplexity 271 vs word 3-gram 244; interpolated 236 (1.01M-word Brown corpus) |
| Incremental | **No.** Merges are irreversible; new data means re-run. Streaming Brown unpublished (UNVERIFIED that any exists) |
| Defaults | `C`=1000 for POS-like use, 2000-5000 for semantic; min-count 5-10; quality rises with min-count |

Rare words poison clusters: "frequent words in a cluster exhibit clear semantic relatedness, but rare words are often semantically quite unrelated" (Šuster & van Noord 2014), and quality rises roughly
logarithmically with the frequency threshold. At C=1000 over news most clusters are part-of-speech, not semantic type (Brown et al.: the method gives "syntactically based or semantically based
groupings depending on the nature of the underlying statistics"); bigram contexts encode syntactic position, so *counselor* lands near *teacher*, not near *occupation*. Dependency-context Brown fixes
that at equal complexity but needs a parser. Incrementality substitute: freeze the tree, assign new words by argmax cluster affinity — that is nearest-centroid assignment, not Brown, and should be
labelled so in code and claims.

## 2. Selectional preference / argument clustering (Resnik 1996; Erk 2007; Chambers & Jurafsky)

```
A(p,r,c) = (1/|C|) * P(c|p,r) * log( P(c|p,r) / P(c) )     SR(p,r) = sum_c P(c|p,r) * log(P(c|p,r)/P(c))
```

The only method here with published success near 10^6: **Resnik (1996) used the ~1M-word Brown corpus and ordered 11 of 16 argument pairs correctly**; a replication on ~500k automatically parsed BNC
words also gets 11/16 (W07-0606). Erk (2007) drops the WordNet hierarchy for distributional similarity — `score(head) = sum_h wt(h)*sim(h,head)`, Jaccard or Lin — reaching pseudo-disambiguation error
**0.16-0.19** (0.1588 Jaccard/uniform, 0.1806/discriminativity), 15 points better than EM clustering, with lower coverage; Erk et al. (2010) run it on the 100M-word BNC. Chambers & Jurafsky cluster
verbs by PMI over verbs sharing **coreferring** arguments (ACL-08/09) — needs a parse and coreference, hence out of scope here. The "Chambers & Jurafsky 2010 unsupervised verb-class induction" title
is **UNVERIFIED**; the 2010 paper in that line is the LREC narrative-schema database, which reuses the 2009 clustering.

Tooling-free implementation — no parser, tagger or coref. This is the one to build:

| Step | Operation | Cost |
|---|---|---|
| 1. Slot frames | Mine frequent frames `a _ b` with count >= 5 (Mintz 2003). Keeps `I am _`, `my _ is`, `I live in _` | O(N) |
| 2. Slot/value counts | `C(frame, w)` for every filler | O(N) |
| 3. Induce filler classes | EM: seed K classes by k-means++ on PPMI rows; E-step argmax class per filler; M-step re-estimate (the EM-clustering baseline Erk compares to) | O(iters*|fillers|*K) |
| 4. Score | `A(frame,c)` above, induced classes in place of WordNet | O(|frames|*K) |

That yields `frame -> class -> members` = `attribute -> category -> values`: frame is the question word, class is the category, fillers are stored values. Linear in tokens, no vocabulary-wide matrix.
Defaults: K=30-60, min frame count 5 (3 at 6k tokens), 20 iterations, add-0.5 smoothing, drop fillers with count < 2. Failures: frames are genre-bound (chat mostly gives `I am _`); EM collapses to one
class unless priors are flat; association is unbounded both ways, so compare only **within** a frame.

## 3. PPMI + truncated SVD (Levy & Goldberg 2014; Levy, Goldberg & Dagan 2015)

SGNS implicitly factorizes `PMI(w,c) - log k`, so `SVD(SPPMI)` is a deterministic substitute needing no neural code.

| Knob | Value | Note |
|---|---|---|
| Window | ±2 to ±5, **dynamic** (weight 1/d) | Levy et al.: "DO use PPMI and SVD with short contexts (window 2)" |
| cds | **alpha = 0.75** on context unigram counts | The only knob they say can be applied blindly |
| Shift k | **k = 1 (no shift) for SVD** | "DON'T use shifted PPMI with SVD" — shift is an SGNS artifact |
| Eigenvalue weight p | **p = 0.5** (or 0) | p=1 ("doing SVD correctly") costs ~15 points vs p=0.5 |
| d / subsampling / min-count | 100-300; t=1e-5; 5 small, 50-100 web; unit rows | |

```
PMI(w,c) = log( f(w,c)*T / (f(w)*f(c)) ),  f(c) -> #(c)^0.75 / sum_c' #(c')^0.75
SPPMI    = max(PMI - log k, 0);   W = U_d * Sigma_d^0.5
```

Counting O(N*w); randomized truncated SVD O(nnz*d). At 10^9 tokens the matrix is 4M x 4M and must be pruned to ~50k context dims first — itself a documented quality hit (Sahlgren & Lenci 2016).

**Minimum viable corpus, measured.** Sahlgren & Lenci (2016, EMNLP, Table 1), ukWaC subsamples, identical hyperparameters; random = 25% on TOEFL/ESL, 0 on rank correlation:

| Corpus | PPMI TOEFL | TSVD TOEFL | PPMI SimLex | TSVD SimLex | ISVD SimLex |
|---|---|---|---|---|---|
| 1M words | 26.25 | 27.50 | 8.28 | 4.43 | 14.33 |
| 10M words | 52.50 | 38.75 | 26.44 | 19.27 | 30.19 |
| 100M words | 66.25 | 46.25 | 33.75 | 25.11 | 40.98 |
| 1B words | 71.25 | 56.25 | 35.69 | 31.36 | 44.77 |

At 1M words **no model beats random on the ESL synonym test**, and their conclusion is that "even the top scores for the smallest data set are substandard". First usable 10^7, credible 10^8 — our 6k
measurement is 3-4 orders of magnitude short, consistent with what we measured.

## 4. Supersenses as a comparison point, not a recommendation

26 noun supersenses (Ciaramita & Johnson 2003: person, artifact, location, act, ...). Supervised tagging of *unknown* nouns reaches only 36-52% token accuracy (their Table 2); a supervised HMM
supersense tagger gets ~67.6 precision (Ciaramita & Altun 2006, as cited by Yuret & Yatbaz 2010); the 2016 DiMSUM winner scored 57.7% F1. Coarse semantic type is hard **with** labels. Unsupervised
induction against those 26 classes from a distributional thesaurus (Watset, J19-3002 Table 19):

| Method | #clusters | nmPU | niPU | F1 |
|---|---|---|---|---|
| Watset[CWlin, CWlog] | 47,054 | 57.20 | 40.52 | **47.44** |
| CWlog | 108 | 35.03 | 46.17 | 39.84 |
| MCL / MaxMax | 368 / 4,050 | 61.34 / 68.48 | 15.31 / 4.15 | 24.50 / 7.82 |

An induced inventory reaches ~57% pairwise F1 against hand-built supersenses while producing 47k clusters instead of 26. **Yes, a supersense-like inventory can be induced** — the granularity comes out
different, which is fine because our ids are opaque ints anyway.

## 5. Falsifiable evaluation

| Metric | Catches | Baseline to also report |
|---|---|---|
| Purity | 1.0 trivially at one-cluster-per-word -> never report alone (Manning et al. 2008, IIR ch.16) | 1/k |
| NMI / AMI | Chance-corrected agreement with gold | random-label AMI |
| BCubed P/R/F (Amigó et al. 2009) | Per-item P/R, robust to imbalance | all-singletons, all-one-cluster |
| Selectional AP / pseudo-disambiguation | Whether a slot ranking is right | random order, frequency order |
| Coverage / abstention | Silent instead of wrong | — |

In-repo gold set, kept independent of LoCoMo: (1) **source discipline** — write the gold by hand from the attribute schema *before* seeing any induction output; LoCoMo is never an input to any step
and its answer key is never open while the gold is written; pin both files under `pre_registered/` with a recorded sha256. (2) **size** — 80-120 words x 12-20 categories in `gold_typing.tsv` (word,
category, annotator); n=100 gives a BCubed F CI of about ±0.06, smaller is not worth the run. (3) **held-out categories** — drop 2-3 categories from every seeded/labelled step and evaluate on them; if
they fail, the mechanism is a lookup table, not induction. (4) **disjointness** — `assert not (gold_words & seed_words)`. (5) **two-pass labels** — re-label blind after >=7 days, report Cohen's kappa,
target >=0.7; below that the category definitions are the problem, not the algorithm. (6) one results table: method x {BCubed F, NMI, coverage} plus the baselines above.

## 6. Minimum corpus size, plainly

| Method | First beats random | Solid | Source of the number |
|---|---|---|---|
| Random | — | 1/k purity | definition |
| Resnik selectional preference | 5x10^5 - 10^6 | 10^6 | Resnik 1996 (1M Brown, 11/16); W07-0606 (0.5M, 11/16) |
| Erk similarity SP | 10^7 | 10^8 | Erk 2007 (error 0.16); Erk et al. 2010 (100M BNC) |
| PPMI / truncated SVD | 10^7 | 10^8 | Sahlgren & Lenci 2016 Table 1 |
| Brown clustering | 10^6-10^7 | 4x10^7 | Derczynski et al. 2015 (1M/8M/72M/115M curves); Šuster & van Noord 2014 (41M words -> 0.19; 10k sentences -> 0.14); Brown 1992 used 3.66x10^8 |
| HMM-tree semantic classes | 10^8 | 10^8 | W13-3511 ("10^8 tokens, 10^5 types") |
| GloVe 6B pretrained | n/a | n/a | Pennington et al. 2014; corpus already in the file |

**"Hundreds of millions of tokens" is the honest answer for distributional clustering done properly; tens of millions is the honest answer for a first signal.** 6k tokens is not a small version of
that problem — it is a different problem.

## 7. Naming a discovered cluster without an LLM

| Scheme | Mechanism | Cost | Defensible as learning? |
|---|---|---|---|
| Most frequent member | `argmax_w count(w)` in cluster | O(n) | No — labels like `just`/`said` are unrepresentative and unstable |
| Medoid / centroid-nearest member | member with max mean cosine to cluster | O(n^2) in-cluster, trivial for n<50 | Weak: representative token, not an attribute name |
| Centroid-nearest seed | `argmax_a cos(centroid_cluster, centroid_seeds_a)` | O(A*d) | Yes, **if** seeds only name a finished partition |
| Seed-set expansion | 3-8 seeds -> similarity >= theta or Hearst patterns -> grow | O(|V|*d) | Only as weak supervision, reported as such |

The defensible construction is **two strictly separated passes**. Pass A induces the partition with no labels at all (Brown tree cut, EM classes, k-means on GloVe). Pass B names the finished partition
by max mean cosine to 3-8 seeds per attribute, with a margin test (`best - second >= 0.05`) and fallback `unnamed_<id>`. The claim is then precise: *inventory and membership are learned; the label
strings are annotations*, and the id survives a wrong label. Report a pass-B stability number: re-name each cluster from a disjoint half of the seeds, and if more than ~15% of clusters flip, the
clusters are not coherent. Do not do the reverse (seeds -> membership -> "induction"): that is a hand-written lexicon with extra steps and it fails the held-out-category test in §5. Seed quality is
unstable in its own right — Kozareva & Hovy (2010) show bootstrapping yield depends heavily on seed choice; Hearst (1992) patterns give high precision at very low recall.

## 8. What to build here

| # | Action | Detail |
|---|---|---|
| 1 | **Now, at 6k tokens** | seeded prototype typing over GloVe, no corpus induction: centroid of 5-10 seeds per attribute, unit-normalized, `s = cos(v_w, centroid_a)`, accept if `s >= tau` **and** margin `>= 0.05`, else abstain; calibrate `tau` on gold to maximize BCubed F at coverage >= 0.6; emit `(word, cat_id, score, margin)` |
| 2 | Slot typing | §2 steps 1-4, K=40, min frame count 3 — question side only, not values |
| 3 | Defer | Brown and PPMI-SVD until a >=10^7-token corpus exists, gated by a measured NMI-vs-corpus curve, not a paper's number |
| 4 | Runtime matching | `cat_id` equality, never cosine; abstain rather than guess, since a false match manufactures a contradiction between two stored facts (worse than a miss); ids opaque, labels separate with provenance; top-2 only within margin so polysemy (*counselor* = occupation and person) is not a coin flip |

Expected failures: GloVe 6B is lowercased with 400k types, so multiword values (`transgender woman`, `relationship status`) need phrase vectors (mean of tokens, or `_`-joined when present) and will be
the main error source; proper nouns and typos are OOV; and 2014 web-text biases type `Sweden` cleanly but `pottery` only weakly as an activity — report per-category F1, not just the mean.

## References

- Amigó, Gonzalo, Artiles & Verdejo (2009). Extrinsic clustering evaluation metrics based on formal constraints. *IP&M* 45(4).
- Brown, deSouza, Mercer, Della Pietra & Lai (1992). Class-based n-gram models of natural language. *CL* 18(4):467-479.
- Chambers & Jurafsky (2008) ACL; (2009) ACL; Ciaramita & Johnson (2003) EMNLP; Ciaramita & Altun (2006) EMNLP.
- Derczynski, Chester & Bøgh (2015). Tune your Brown clustering, please. RANLP. Erk (2007) ACL 216-223; Erk, Padó & Padó (2010) *CL* 36(4).
- Hearst (1992) COLING; Kozareva & Hovy (2010) NAACL; Levy & Goldberg (2014) NIPS; Levy, Goldberg & Dagan (2015) *TACL* 3:211-225.
- Liang (2005) PhD, MIT (reference Brown impl.); Manning, Raghavan & Schütze (2008) IIR ch.16; Mintz (2003) *Cognition* 90.
- Pennington, Socher & Manning (2014) EMNLP; Resnik (1996) *Cognition* 61:127-159; Sahlgren & Lenci (2016) EMNLP 975-980.
- Šuster & van Noord (2014) COLING 1382-1391; Ustalov et al. (2019) Watset, *CL* 45(3); Yuret & Yatbaz (2010) *CL* 36(1).
