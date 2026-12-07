# LingGen CE comparison

N = 120 (scored 91)

Method: per-path surface forms scored by the same decoder (read-only sampled-softmax NLL); coherence is a path-independent check

## Decision signals (these decide the flag)

decoder shared-reference CE = 3.3069

template shared-reference CE = 3.2803

decoder shared-ref CE <= template: False

decoder coherence = 0.2423

template coherence = 0.2637

decoder not worse on coherence: False

### Paired differences with 95% intervals

CE delta is decoder minus template: POSITIVE means the decoder is worse. Coherence delta: NEGATIVE means the decoder is worse.

shared-ref CE delta (decoder - template): mean 0.0266, 95% CI [-0.0066, 0.0616], excludes zero: False (n=91)

coherence delta (decoder - template): mean -0.0215, 95% CI [-0.0405, -0.0048], excludes zero: True (n=91)

## Transparency only — NOT a valid comparison

Both paths scored by the same decoder. A model always scores its
own samples higher, so this column says which path the decoder
happens to agree with, not which reply is better. Do not decide
anything from these numbers.

decoder-CE (self-scored, invalid) = 2.1786

template-CE (self-scored, invalid) = 2.5712

decoder-CE <= template-CE (invalid): True

decoder training examples = 20281798

uniform baseline CE (ln 51) = 3.9318

decoder path: calls 84, returned 53 (reachability 0.631)

replies produced: decoder 91/120, template 91/120

Decision: use_linggen = False. Flag stays False. Deciding signals: shared-reference CE FAIL (3.3069 vs 3.2803), coherence FAIL (0.2423 vs 0.2637).

Note: N_scored = 91 of 120 probes. At least one interval straddles zero: UNDETERMINED at this sample size. Do not resolve it in either direction.
