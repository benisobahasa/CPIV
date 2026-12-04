# CPIV results on a public corpus (Free Spoken Digit Dataset)

All numbers are **mean ± 95% confidence half-width** (t-interval, 5 seeds). Seeds change the speaker split, the utterance composition and all intervention parameters. Reproduce with `experiments/fsdd_experiment.py`.

## Setup

- Corpus: Free Spoken Digit Dataset (github.com/Jakobovski/free-spoken-digit-dataset, CC BY-SA 4.0; 6 English speakers, 8 kHz). No audio is redistributed here. Each utterance = 5 random digit recordings of one speaker concatenated (about 2.5-3 s), upsampled to 16 kHz.
- Utterances per seed: 24; samples per seed: 680; split sizes (mean): train 252, val 84, test_seen 136, test_severity 128, test_combo 48, test_unknown 32
- Speakers are disjoint between train, validation and test (3 / 1 / 2 speakers).
- Model: random forest (150 trees) on 104 interpretable features; baseline: logistic regression.
- Test protocols: `test_seen`, `test_severity` (stronger than training), `test_combo` (cause pairs never seen in training), `test_unknown` (manipulations outside the known list).

## Micro-F1 (higher is better)

| System | seen | stronger severity | unseen combinations |
|---|---|---|---|
| paired / rf | 0.861 ± 0.051 | 0.868 ± 0.033 | 0.399 ± 0.044 |
| blind / rf | 0.708 ± 0.107 | 0.735 ± 0.061 | 0.381 ± 0.061 |
| paired / logreg | 0.779 ± 0.065 | 0.765 ± 0.051 | 0.631 ± 0.026 |

## Subset accuracy (every cause of a sample exactly right)

| System | seen | stronger severity | unseen combinations |
|---|---|---|---|
| paired / rf | 0.769 ± 0.075 | 0.764 ± 0.055 | 0.004 ± 0.012 |
| blind / rf | 0.588 ± 0.124 | 0.592 ± 0.091 | 0.004 ± 0.012 |
| paired / logreg | 0.621 ± 0.135 | 0.541 ± 0.125 | 0.150 ± 0.056 |

## Hamming loss (lower is better)

| System | seen | stronger severity | unseen combinations |
|---|---|---|---|
| paired / rf | 0.029 ± 0.010 | 0.030 ± 0.007 | 0.193 ± 0.009 |
| blind / rf | 0.054 ± 0.015 | 0.057 ± 0.013 | 0.198 ± 0.013 |
| paired / logreg | 0.058 ± 0.025 | 0.071 ± 0.024 | 0.161 ± 0.016 |

## Expected calibration error (lower is better)

| System | seen | stronger severity | unseen combinations |
|---|---|---|---|
| paired / rf | 0.076 ± 0.007 | 0.078 ± 0.008 | 0.106 ± 0.006 |
| blind / rf | 0.061 ± 0.015 | 0.061 ± 0.013 | 0.100 ± 0.013 |
| paired / logreg | 0.040 ± 0.031 | 0.060 ± 0.037 | 0.126 ± 0.009 |

## Unseen cause combinations: per-cause F1 is not the whole story

Macro-F1 over causes present: paired/rf 0.356 ± 0.047, blind/rf 0.340 ± 0.072, paired/logreg 0.599 ± 0.052

## Per-cause F1 on `test_seen` (paired / rf)

| Cause | F1 |
|---|---|
| telephone_channel | 0.951 ± 0.086 |
| codec_compression | 0.766 ± 0.042 |
| replay | 0.987 ± 0.022 |
| additive_noise | 0.907 ± 0.169 |
| reverberation | 0.909 ± 0.079 |
| voice_conversion | 0.717 ± 0.233 |
| pitch_manipulation | 0.747 ± 0.123 |
| natural_variation | 0.810 ± 0.050 |

## Unknown manipulations (open-set detection, AUROC; 0.5 = chance)

| System | novelty score | uncertainty score |
|---|---|---|
| paired / rf | 0.621 ± 0.089 | 0.660 ± 0.105 |
| blind / rf | 0.696 ± 0.106 | 0.678 ± 0.066 |
| paired / logreg | 0.621 ± 0.089 | 0.468 ± 0.134 |

## Faithfulness of the evidence (paired / rf)

A positive gap means the cited evidence features matter more to the model than random features.

| k features | deletion gap | sufficiency gap |
|---|---|---|
| 1 | 0.113 ± 0.016 | 0.127 ± 0.046 |
| 3 | 0.240 ± 0.023 | 0.313 ± 0.095 |
| 5 | 0.313 ± 0.024 | 0.430 ± 0.110 |
| 10 | 0.398 ± 0.033 | 0.655 ± 0.119 |

## Most confused cause pairs (mean probability given to the wrong cause)

- reverberation -> codec_compression: 0.27
- replay -> additive_noise: 0.25
- pitch_manipulation -> natural_variation: 0.25
- voice_conversion -> pitch_manipulation: 0.20
- reverberation -> natural_variation: 0.19
- telephone_channel -> natural_variation: 0.18

## What these numbers do and do not support

**Supported.** Single known causes are attributed well, including at stronger severity than in training (paired/rf micro-F1 0.86 seen, 0.87 stronger severity). Having the reference recording matters: blind mode reaches 0.71.

**Supported, with a caveat.** The evidence is not decorative: the sufficiency gap at k=5 is +0.43 and is positive in 5 of 5 seeds. The deletion gap is partly self-consistent by construction, because evidence features are ranked by the same occlusion mechanism that the deletion test then removes; the sufficiency gap is the stronger evidence. Both measure what the model relies on, not physical proof of a mechanism.

**Not supported: unseen cause combinations.** Random-forest subset accuracy is 0.00. rf: 0.57 causes predicted per sample (true: 2), both found 0.00, nothing predicted 0.45; logreg: 1.51 causes predicted per sample (true: 2), both found 0.22, nothing predicted 0.04. The benchmark exposes this failure; closing it is an open problem, not a result of this release.

**Not supported: reliable detection of unknown manipulations.** Novelty AUROC is 0.62 (0.5 = chance) with a wide interval.

**Not tested:** real telephone calls, real replay recordings, neural voice cloning, more than 6 speakers, languages other than English.

## Limitations of this experiment

- Only 6 speakers and one language; confidence intervals are wide and reflect speaker-split variation.
- The corpus is 8 kHz, so telephone-band and codec-bandwidth effects are partly invisible.
- Perturbations are simulated (replay/room are statistical models; voice conversion is a proxy).
- Digits concatenated into utterances are not natural continuous speech.
- These results show the pipeline behaves as designed on real recordings. They do not prove performance on real phone calls, real replay attacks or neural voice cloning.
