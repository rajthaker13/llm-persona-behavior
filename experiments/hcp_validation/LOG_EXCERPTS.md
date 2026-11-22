# Work-log excerpts

Three entries from the project's working log, which is kept outside this repository because most of it is
unrelated operational notes. Some interpretive bullets are left out; the text that is included is changed only
for American spelling, with the clock times moved out of the headings.

**How to read them.** The log is an author-kept file and is not externally timestamped. It says that entries
were appended in order, newest at the bottom, and the CNP plan appears before the CNP result. The clock times in
the headings are approximate and not monotonic: the plan is headed 09:30 and the result 09:25. Treat the order
in the file, not the clock times, as the evidence, and treat neither as a formal pre-registration.

## 2026-09-28 — UCLA CNP replication: plan fixed before any analysis

Data verified: 272 participants (130 controls, 50 schizophrenia, 49 bipolar, 43 ADHD). Delay discounting
(log k, all sums, $25 to $85) for 269. Precomputed first-level FEAT contrast maps for 264, in MNI space at
3x3x4 mm (same grid across subjects checked), for BART (risk), stop signal and task switching.
In-scanner performance is in phenotype/bart.tsv, stopsignal.tsv, taskswitch.tsv.

Differences from HCP that limit the replication: different scanned tasks (no social task, which carried
most of the HCP signal), a clinical sample, smaller n, no Big Five. So this can test the general claim,
not the specific task localization.

**Pre-specified test.** Target: patience = negative log discounting rate (ddt_log_total_k), so higher =
more patient, as in HCP. Base model: age, gender, diagnosis group, all in-scanner performance summary
variables, WAIS IQ. Question: do the task contrast maps (Schaefer 400 parcels) add predictive accuracy for
patience beyond the base model? 10-fold out-of-fold ridge, same code as HCP, bootstrap CI on the gain in r.
Success = gain > 0 with 95% CI excluding 0.

**Power, estimated in advance.** The HCP gain was +0.086 with CI half-width 0.048 at n=740. At n≈260 the
half-width scales to about 0.08, so if the true gain were the same, the CI would be about [0.00, 0.17]:
roughly a coin flip to detect. A null here is weak evidence against; a positive is meaningful.

## 2026-09-28 — UCLA CNP replication: not replicated

Ran exactly the pre-specified test. 247 people had all three task maps; 234 also had discounting and every
base variable (111 controls, 43 schizophrenia, 43 bipolar, 37 ADHD). Base = age, gender, diagnosis group,
10 in-scanner performance variables, 3 WAIS raw scores.

| Model | r with patience |
|---|---|
| Base | +0.152 [+0.015, +0.290] |
| Brain maps only | -0.077 [-0.226, +0.066] |
| Base + brain | +0.136 [-0.016, +0.287] |

**Gain from brain beyond base: -0.017 [-0.074, +0.037]. Not replicated.**

- Also fixed a bug: single-target predictions failed in baselines.py (shape (n,) vs (n,1)); multi-target
  results reported earlier are unaffected.

## 2026-09-28 — Adapter version 1, cross-fitted over 762 (5 folds)

| Unseen measures | Adapter | Shuffled tokens | No brain | Decoded-ability average (no LLM) | Ridge ceiling |
|---|---|---|---|---|---|
| Cognition (4) | 0.095 | -0.019 | 0.001 | 0.354 | 0.364 |
| Patience (2) | 0.080 | -0.043 | -0.003 | 0.198 | 0.262 |
| Self-report (2) | 0.022 | -0.037 | -0.017 | 0.060 | 0.088 |
| All unseen (8) | 0.073 | -0.029 | -0.005 | 0.241 | 0.270 |

- Person-specific: adapter vs shuffled tokens +0.102 [0.060, 0.143] on all unseen measures; +0.122 [0.036, 0.205]
  on patience.
- But weak: the single-split patience result (0.20 on 162 people) shrank to 0.08 with every person tested, and a
  trivial non-LLM baseline beats it everywhere (-0.168 [-0.200, -0.132] on all unseen).

Re-running `python -m experiments.hcp_validation.adapter1cv analyze` on the saved per-fold outputs reproduces
these numbers exactly (checked 2026-11-22). The per-fold outputs are not distributed because they contain
per-person predictions.
