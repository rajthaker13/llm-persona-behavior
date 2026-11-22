# HCP validation experiment: historical design notes

> **Historical.** These are the design notes as they stood during the study, kept for the record. They are
> superseded by the paper (`paper/persona-behavior-gap.md`) and the top-level README. Details here are out
> of date: the study grew from 20 to 27 targets and from one model to six, Sonnet 5 and Opus 5 ran at
> default sampling rather than temperature 0, and the arm `fc_decoded` in the commands below is now
> `fc_neo`. The sealed-confirmation section was written before the sealed set was scored; it was not
> externally timestamped (this repository's history starts on 2026-11-22).

Does conditioning on a person's connectome predict that person's real behavior
better than conditioning on their measured personality, or on demographics alone?

Every prediction is scored against the real HCP Young Adult subject it was made for.

## Design

**Targets (20).** 16 self-report scales (NIH Toolbox Emotion battery, PSQI) and
4 task measures (delay discounting x2, emotion recognition, fluid intelligence).
Self-report targets share method variance with the NEO-FFI; task measures do
not, so the two families are always reported separately.

**LLM arms.** A zero-shot model estimates each target as a percentile within the sample.

| Arm | The model is told |
|---|---|
| `llm_demo` | age band, gender |
| `llm_neo` | + measured Big Five percentiles |
| `llm_shuffled` | + another subject's Big Five (permutation control) |
| `llm_fc_decoded` | + Big Five decoded out-of-fold from functional connectivity |

The three trait arms use the same prompt wording, so they differ only in the
information carried by the five numbers.

**Supervised baselines.** 10-fold cross-validated ridge regression:
`ridge_demo`, `ridge_demo_neo`, `ridge_fc`, and `ridge_demo_neo_plus_fc`
(FC fitted to the residuals of the demographics + NEO model).

**Metric.** Pearson r between predicted and observed score across subjects,
per target, averaged within family. 95% intervals and arm contrasts use a
paired bootstrap over subjects (2,000 resamples).

## Hypotheses, fixed before the full FC data exists

1. `llm_neo` > `llm_shuffled` and `llm_demo` on self-report targets.
2. `llm_fc_decoded` is not reliably better than `llm_shuffled`.
3. `ridge_demo_neo_plus_fc` is not reliably better than `ridge_demo_neo` on
   self-report targets, and any FC gain is confined to fluid intelligence.

## Run

```bash
python -m experiments.hcp_validation.compute_fc --n-subjects 300 --workers 4   # resumable
python -m experiments.hcp_validation.baselines --fc-h5 data/hcp/HCP_FC_Schaefer400_7Net.h5
python -m experiments.hcp_validation.llm_arms --arms demo neo shuffled fc_decoded
python -m experiments.hcp_validation.analyze
```

LLM responses are cached in `results/llm_cache.jsonl`; reruns make no API calls.

## Known limitations

- HCP contains twins and siblings. Family IDs are restricted-access, so folds
  are not family-aware and cross-validated FC performance is mildly optimistic.
- No confound regression (head motion, reconstruction version) on FC.
- Decoded traits are rank-transformed to percentiles, which hides how strongly
  the decoder shrinks toward the mean. This favors the FC arm.
- One LLM, one prompt, temperature 0.

## Sealed confirmation (frozen 2026-09-28, before any sealed subject was analyzed)

Design changes made after looking at data, all on the 762 development subjects
or earlier: behavior measures expanded from 4 to 11; brain input switched from
resting-state connectivity to task activation maps; cognitive anchors added to
the decoded profile. The 236 subjects with complete task maps that were
downloaded after the 762-subject snapshot were not used in any of these
decisions. `confirm.py` fits everything on the 762 and scores the 236 once.

Pre-specified tests, on mean r across the 11 behavior measures:
1. Trained model: brain task maps > personality.
2. LLM: own brain-decoded profile > another person's brain-decoded profile.
3. LLM: brain-decoded profile > measured personality.
