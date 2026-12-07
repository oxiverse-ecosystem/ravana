# LingGen CE comparison

N = 120 (scored 101)

Method: per-path surface forms scored by the same decoder (read-only sampled-softmax NLL); coherence is a path-independent check

## Decision signals (these decide the flag)

decoder shared-reference CE = 3.3983

template shared-reference CE = 3.3548

decoder shared-ref CE <= template: False

decoder coherence = 0.1988

template coherence = 0.2376

decoder not worse on coherence: False

### Paired differences with 95% intervals

CE delta is decoder minus template: POSITIVE means the decoder is worse. Coherence delta: NEGATIVE means the decoder is worse.

shared-ref CE delta (decoder - template): mean 0.0435, 95% CI [0.0114, 0.0763], excludes zero: True (n=101)

coherence delta (decoder - template): mean -0.0388, 95% CI [-0.0631, -0.0171], excludes zero: True (n=101)

## Transparency only — NOT a valid comparison

Both paths scored by the same decoder. A model always scores its
own samples higher, so this column says which path the decoder
happens to agree with, not which reply is better. Do not decide
anything from these numbers.

decoder-CE (self-scored, invalid) = 2.0485

template-CE (self-scored, invalid) = 2.3849

decoder-CE <= template-CE (invalid): True

decoder training examples = 20281798

uniform baseline CE (ln 51) = 3.9318

decoder path: calls 89, returned 57 (reachability 0.6404)

replies produced: decoder 101/120, template 101/120

Decision: use_linggen = False. Flag stays False. Deciding signals: shared-reference CE FAIL (3.3983 vs 3.3548), coherence FAIL (0.1988 vs 0.2376).

Note: N_scored = 101 of 120 probes. Both intervals exclude zero at 95%, so the
DIRECTION is established. The magnitude is small (see the deltas) — a narrow but
real deficit.
