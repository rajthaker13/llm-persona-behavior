---
title: "What does a language model need to know about a person to predict what they do?"
author: "Raj Thaker"
date: "Working paper (not peer reviewed) · November 2026 · revised December 2026"
lang: en-US
---

<div class="abstract">

**Abstract.** We asked six language models from four developers to predict questionnaire scores and lab task
performance from age band, gender and measured Big Five personality scores. Five models were evaluated on
1,190 adults from the Human Connectome Project (HCP) and one on a subset of 600. Mean Pearson correlations
across people were 0.38–0.49 for 16 self-report scales and 0.02–0.09 for 11 lab tasks. A supervised ridge
regression scored 0.49 and 0.17 on the full cohort. On the 600-person subset, adding vocabulary, reading and
processing speed scores raised mean task correlations from 0.07 to 0.26 for Claude Haiku 4.5 and from 0.06
to 0.29 for Claude Sonnet 5. Giving Haiku 16 more questionnaire scores raised its mean to 0.08. Three Claude
models estimated patterns of correlation more closely for self-reports than for tasks. Providing sample
correlations improved task prediction for both models tested with that information. In an imaging holdout of
236 people, all five models scored higher with profiles decoded from task fMRI than with measured Big Five
scores. The 95% intervals for the gains excluded zero for four models. The decoded profiles also included
cognitive scores. On development data, adding maps to demographics and in-scanner performance raised mean r
for ridge by 0.020. Soft-token adapters scored below a simple average of decoded ability scores on unseen
measures. These results concern measured lab performance. Prediction of everyday decisions remains an open
question.

</div>

## 1. Introduction

A language model can answer questions as a member of a demographic group [1], take part in a simulated town
[2] or represent a particular person using an interview or hundreds of prior answers [3, 4]. A common test
asks how often the simulated person reproduces the real person's survey responses. For example,
interview-based agents reproduced General Social Survey answers about 85% as accurately as participants
reproduced their own answers two weeks later [3].

A different test asks how well the model predicts what the person does on a task. Self-report and
performance measures can correlate weakly even when they address the same construct [5]. Differences in
reliability [6] and in what the instruments measure can both matter. A person can describe how well they
think they remember information. A memory test records what they recall under particular conditions.

We compare these two kinds of prediction in the same adults. We ask how much it helps to give the model the
right person's scores, how predictions compare with a regression trained on observed outcomes, and which
additional information improves task prediction. We then examine what a profile decoded from brain activity
contributes when the tasks performed in the scanner also provide behavioral measurements.

Earlier work raises questions about the limits of survey-based simulation [3, 4]. We compare six models on a
common dataset. Shuffling personality profiles tests whether the match to the individual matters. A
demographics-only prompt tests what the traits add, and a regression trained on the same variables gives a
supervised reference for each set of outcomes.

## 2. Related work

**Simulating individuals.** Argyle et al. used demographic backstories to reproduce subgroup attitudes with
GPT-3 [1]. Park et al. developed agents with memory and reflection [2] and later built agents from two-hour
interviews with 1,052 people [3]. Their 85% figure uses human retest agreement as its denominator. Our
correlations across people answer a different question about individual differences on each outcome.

A preregistered mega-study of the Twin-2K-500 panel used over 500 answers per person to construct digital
twins. Across 164 outcomes, the average correlation with participants' responses was about 0.20 [4]. Liu et
al. found that models given Big Five responses could reproduce patterns of correlation across nine other
psychological scales [7]. Reproducing relationships between scales and assigning the right score to a
particular person are distinct tests.

**Supervised comparisons.** Hu and Collier studied how much variance persona variables explain in annotation
datasets. Their 70B model captured 81% of the variance captured by regression on the same variables [8]. We
also fit a regression, but report mean correlations. A ratio of mean correlations has no direct
interpretation as a share of variance explained.

**Measurement.** Questionnaires can share response tendencies as well as substantive content [5].
Test–retest reliability also varies across tasks and scales [6]. The HCP batteries differ in both content
and method, so the contrast between them cannot isolate the effect of measurement method.

**Brain data and language models.** BrainLLM [9] and MindLLM [10] used fMRI-derived representations to
decode perceived content. Our adapter analysis uses learned soft prompts for a frozen model [11] to ask
whether a representation of a person transfers to measures withheld from adapter training.

## 3. Data

**HCP Young Adult (S1200) [12].** The complete-case sample comprised 1,190 adults aged 22–37 with
demographics, NEO-FFI Big Five scores, three cognitive inputs and all 27 outcomes. The 16 self-reports came
from the NIH Toolbox emotion battery and the Pittsburgh Sleep Quality Index. The 11 task outcomes were delay
discounting for $200 and $40,000 (two measures of willingness to wait for money), emotion recognition, fluid
intelligence, episodic memory, working memory, cognitive flexibility, inhibitory control, verbal memory,
spatial orientation and sustained attention. Vocabulary, reading and processing speed served as inputs in
the main prediction experiments and as training labels in the separate adapter experiments.

**HCP imaging.** For 998 participants with all seven tasks, we averaged 28 level-2 task-fMRI contrast maps
within the 400 parcels of the Schaefer atlas [13], giving 11,200 features per participant. Resting-state
connectivity was available for 1,017 participants, with 79,800 edges each. Analyses requiring additional
measures used smaller subsets.

**Basel–Berlin Risk Study [14].** We compared personality profiles on a second sample of 274 participants
with complete data on the Big Five, 18 self-reports and 11 tasks. These included choices under risk, working
memory and numeracy.

**UCLA Consortium for Neuropsychiatric Phenomics (OpenNeuro ds000030) [15].** For a separate replication
attempt, 234 participants had task maps, discounting data and complete comparison variables. We used the
negative log discount rate so that higher values indicated more patience, consistent with the direction of
the HCP area-under-the-curve measures.

## 4. Methods

### 4.1 Predicting scores from personality

**Prompts.** Each HCP prediction prompt gave the participant's gender and age band. The personality
condition added their Big Five scores as whole-number percentile ranks within the cohort. The model received
a short description of each outcome and estimated the participant's percentile on each. The instructions
encouraged estimates close to the median when information was limited. The parser clipped values to 0–100.
The main analysis compared participants with complete predictions in every selected condition.

**Controls.** We kept demographics fixed and randomly permuted Big Five profiles across the cohort using one
seeded permutation. A permutation can leave a profile in place. A separate condition provided only
demographics. Comparing the correct profile with a shuffled one asks whether the match matters. Comparing it
with demographics alone asks whether adding the profile improves prediction. For Basel–Berlin, the
demographic inputs were sex, age and test location.

**Models.** We used Claude Haiku 4.5, Sonnet 5 and Opus 5 through the Anthropic API. Haiku ran at
temperature 0. Sonnet and Opus ran at default sampling settings with extended thinking disabled. Llama 3.3
70B [16], Qwen 2.5 32B [17] and Mistral Small 24B were instruction-tuned models served with vLLM [18] on
rented GPUs using greedy decoding. The repository records the model identifiers and prompt text. The code
cached responses by model and prompt, so identical demographic prompts could share an output.

**Supervised benchmark.** Ridge regression used gender, age-band indicators and the original Big Five
scores. It had access to outcome labels for training participants. The main prompts supplied rounded trait
percentiles and no observed HCP outcomes. Ridge provides a reference for these variables under one supervised
procedure. Other estimators or encodings could perform differently.

For the main comparison, we generated out-of-fold predictions with ten shuffled folds. We fit the feature
scaler and selected the ridge penalty for each outcome within the training portion of each fold. Five models
used all 1,190 participants. Opus used the first 600 in source-file order with four resting-state runs. Its
matched ridge scores come from restricting the full-cohort out-of-fold predictions to these participants. No
brain measurements entered these predictions.

### 4.2 Scoring and uncertainty

For each outcome we computed Pearson r across participants between the predicted value and the recorded
score on its original scale. We averaged these correlations with equal weight within each family. A constant
prediction has undefined Pearson r. The scoring code assigns it zero. A high r can coexist with poor
calibration of a person's predicted percentile. The two discounting amounts receive separate weights, as do
the other nine task outcomes.

For each bootstrap sample we drew participants with replacement, using the same draw across conditions and
keeping predictions fixed. We report 95% percentile intervals. We used 2,000 resamples except for the
adapters (500 for the version 1 single split and 1,000 for the five-fold analyses). Contrast intervals use
paired differences. We report nominal intervals without adjustment for multiple comparisons. Point estimates
and differences were rounded separately. The correlation probe compares summary statistics across cells and
has no participant bootstrap interval.

### 4.3 Elicited correlations and additional information

**Correlation estimates.** In a separate prompt for each of the 27 outcomes, we asked three Claude models
for correlations with seven predictors in HCP. The predictors were the five trait percentiles, a female
indicator and ordinal age band. We calculated sample correlations with the original outcome scores across
all 1,190 participants. We then correlated the model's estimates with these observed correlations across the
112 self-report or 77 task cells. This measures agreement in the pattern across cells. The cells share
predictors and outcomes. They are not independent observations.

**Source and test participants.** For the additional-information comparisons, we used the same 600 test
participants as for Opus. The other 590 provided the training data for ridge and the source pool for
prompts. This was a fixed, nonrandom split. The full-cohort personality analysis includes these test
participants.

We added either three measured cognitive scores, 16 self-report scales, both sets of scores, 20 worked
examples, or a table of sample correlations to the demographic and Big Five profile. Haiku alone received
self-reports as inputs, with and without cognitive scores. Those prompts requested just the 11 task
outcomes. Other prompts requested all 27 outcomes.

The examples used one fixed random sample of 20 source participants and their outcomes. The table gave all
seven predictor correlations for each of the 27 outcomes, estimated on the 590 source participants. Both
additions provided information about observed outcomes. Percentile ranks were computed across all 1,190
participants before splitting. Consequently, the reference distributions for the example outcome ranks
included test outcomes, although no test participant appeared as a worked example.

### 4.4 Imaging and adapter experiments

**Task-map holdout.** At the download snapshot 762 people had complete task maps. They formed the
development group. The remaining 236 formed the imaging holdout. The study notes record three planned
comparisons of mean task r. We compared task maps with demographics plus Big Five for ridge, then compared
each participant's decoded profile with a shuffled decoded profile and with measured Big Five for each
language model. The notes predate scoring according to the study record and lack an external timestamp.

We fit the holdout regressions and the decoder on development participants only. The ridge decoder estimated
five traits and three cognitive scores from task maps. We ranked decoded values within the holdout and
measured traits within the full HCP cohort. Age band and gender stayed fixed across prompts. Each model was
scored on participants with responses in all three conditions.

**In-scanner performance.** We compared maps alone with demographics plus 16 scanner task measures,
including accuracy, response time and difficulty. For the incremental comparison, we fit a second ridge
model to the first model's training residuals and added its predictions in the test fold. This control used
development participants.

**Adapters.** We reduced task maps to 256 principal components and learned four soft tokens for a frozen
Llama 3.1 8B [16]. Both versions included age band and gender. Version 1 supplied scan information through
tokens. Version 2 also supplied a text profile decoded from the training measures. We trained on 40 measures
and withheld eight (four cognitive, two discounting and two self-report). We scored the expected decile from
the model's probabilities over digits 0–9. A comparison predictor averaged seven standardized, ridge-decoded
ability scores. We evaluated version 1 on a single split and both versions with five folds, averaging
within-fold correlations.

## 5. Results

### 5.1 Personality profiles predict self-reports better than lab tasks

Across six models, mean r ranged from 0.38 to 0.49 for self-reports and from 0.02 to 0.09 for lab tasks. All
six scored below ridge on both families when evaluated on the same participants. The ratios of model to
ridge mean r were 78–96% for self-reports and 14–57% for tasks. These descriptive ratios depend on the
benchmark and are sensitive to small denominators.

![Figure 1. Mean Pearson r across 16 self-reports or 11 lab tasks. Bars show 95% participant bootstrap
intervals. The dashed lines show ridge on all 1,190 adults. Opus 5 used 600 of them. Its matched ridge
values were 0.515 for self-report and 0.159 for tasks. All conditions included age band and
gender.](figures/fig1_say_vs_do.png)

| Model | Self-report | Tasks | Shuffled self-report | Shuffled tasks |
|---|---|---|---|---|
| Claude Opus 5 (n = 600) | 0.49 | 0.09 | 0.01 | 0.02 |
| Claude Sonnet 5 | 0.44 | 0.07 | 0.00 | −0.01 |
| Claude Haiku 4.5 | 0.42 | 0.07 | 0.01 | −0.01 |
| Llama 3.3 70B | 0.39 | 0.08 | 0.00 | 0.01 |
| Qwen 2.5 32B | 0.39 | 0.04 | 0.01 | −0.01 |
| Mistral Small 24B | 0.38 | 0.02 | 0.02 | 0.00 |
| Ridge (n = 1,190) | 0.49 | 0.17 | | |
| Ridge (Opus subset) | 0.52 | 0.16 | | |

**Controls.** Relative to shuffled profiles, correctly matched traits raised mean r by 0.361–0.480 for
self-reports and 0.022–0.080 for tasks. All six self-report intervals and five of six task intervals
excluded zero. The Mistral task contrast was +0.022 [−0.012, 0.056]. Against demographics alone, task gains
for Opus (+0.016 [−0.023, 0.054]) and Sonnet (+0.027 [−0.001, 0.054]) also had intervals spanning zero.
Full-cohort ridge scored 0.079 on tasks with demographics alone and 0.170 with traits added.

**Basel–Berlin.** On 274 participants, all five tested models scored higher on self-reports with correctly
matched traits than with shuffled traits. Their self-report means were 0.11–0.24, versus 0.26 for ridge.
Task means were near zero for both the models and ridge (0.02 for ridge). With such a low ridge score, this
cohort offers little evidence about the task gap relative to ridge.

### 5.2 Correlation estimates matched self-report patterns more closely

| Model | Self-report agreement | Task agreement | Task sign match |
|---|---|---|---|
| Claude Haiku 4.5 | 0.91 | 0.44 | 62% |
| Claude Sonnet 5 | 0.95 | 0.70 | 69% |
| Claude Opus 5 | 0.97 | 0.69 | 64% |

Haiku estimated a mean absolute task correlation of 0.13 against an observed 0.07. The 31–38% sign mismatch
rates count zero estimates as mismatches with nonzero observations. Small correlations can change sign with
sampling variation.

The original sign calculation used unrounded correlations. The public table rounds the age-band correlation
with emotion recognition to zero, yielding 61%, 69% and 62% agreement in table order.

### 5.3 Adding information to the profile

![Figure 2. Each addition is relative to the first row. Bars show 95% intervals for each condition on 600
participants. Ridge trained on the other 590. Dashes in the table indicate no corresponding ridge
condition.](figures/fig2_what_closes_gap.png)

| Added to age band, gender and Big Five | Haiku 4.5 | Sonnet 5 | Ridge |
|---|---|---|---|
| Nothing | 0.069 | 0.063 | 0.173 |
| 16 self-report scales | 0.080 | Not run | 0.188 |
| 20 worked examples | 0.061 | 0.095 | — |
| Source-sample correlations | 0.121 | 0.108 | — |
| 3 measured cognitive scores | 0.258 | 0.290 | 0.353 |
| 16 scales and 3 cognitive scores | 0.251 | Not run | 0.343 |

Three cognitive scores roughly quadrupled mean task r in both models. Self-reports alone added 0.011 for
Haiku. Ridge scored 0.19 with extra self-reports and 0.35 with cognitive scores. Worked examples changed
mean r by −0.01 for Haiku and +0.03 for Sonnet.

Subtracting the displayed means gives gains of +0.052 for Haiku and +0.045 for Sonnet with the correlation
table. These equal 50% and 41% of the respective gaps to baseline ridge. The released summaries omit paired
intervals for the changes, so these comparisons are descriptive.

### 5.4 Brain data and task performance

**Development comparisons.** On 762 participants, task maps predicted lab tasks at 0.29 and self-report at
0.04. The corresponding means for demographics plus Big Five were 0.16 and 0.50. The map regression used
development folds. The personality scores here use full-cohort out-of-fold predictions restricted to the
development group. For the holdout comparison we trained both regressions on the same development
participants.

**Task-map holdout.** On the 236 held-out participants, mean task r was 0.257 for task maps and 0.177 for
demographics plus Big Five. The paired gain was +0.08 [0.03, 0.13]. For four of five language models, both
contrasts in Figure 3 had positive point estimates and intervals excluding zero. Qwen's estimates were also
positive, with both intervals spanning zero.

![Figure 3. Differences in mean task r for a participant's own decoded profile relative to a shuffled
decoded profile or measured Big Five. Age band and gender were fixed. The 95% paired bootstrap intervals are
unadjusted. The holdout had 236 eligible people. The aggregate files omit the final count after response
filtering for each model.](figures/fig3_sealed_brain_profile.png)

| Model | Shuffled | Big Five | Own | Own vs shuffled | Own vs Big Five |
|---|---|---|---|---|---|
| Claude Sonnet 5 | 0.00 | 0.09 | 0.20 | +0.20 [0.13, 0.27] | +0.11 [0.05, 0.18] |
| Claude Haiku 4.5 | 0.01 | 0.06 | 0.17 | +0.16 [0.09, 0.23] | +0.11 [0.05, 0.17] |
| Llama 3.3 70B | −0.01 | 0.09 | 0.17 | +0.17 [0.10, 0.24] | +0.08 [0.01, 0.14] |
| Mistral Small 24B | 0.03 | 0.03 | 0.13 | +0.10 [0.03, 0.18] | +0.11 [0.04, 0.17] |
| Qwen 2.5 32B | 0.05 | 0.03 | 0.09 | +0.04 [−0.02, 0.10] | +0.06 [−0.01, 0.12] |

Shuffling reassigns the same decoded profiles across people. The comparison with measured traits changes
both the source and the number of inputs. It compares eight decoded scores, including cognition, with five
measured traits. It cannot isolate the value of imaging relative to directly measured cognition.

**Scanner performance.** On 748 development participants with complete scanner measures, demographics plus
in-scanner performance predicted tasks at 0.32. The difference for maps alone relative to that benchmark was
−0.054 [−0.076, −0.033]. Adding maps to the model with demographics and performance gave a small positive
increment of +0.020 [0.011, 0.029].

![Figure 4. Ten-fold ridge predictions on 748 development participants. Scanner scores comprise 16 task
variables. Demographics include gender and age band. The maps-only regression omitted demographics.
Lines show 95% bootstrap intervals.](figures/fig4_brain_vs_performance.png)

In a descriptive check of the rounded per-measure table, the increment from adding maps was about +0.07 for
$200 discounting and +0.14 for $40,000 discounting. Across the other nine tasks the average difference was
close to zero. This post hoc comparison uses fewer covariates than the discounting analysis below.

**Other development controls.** Resting-state connectivity predicted task performance at 0.18 on 726
participants, against 0.12 for demographics plus Big Five. Adding connectivity to demographics and
in-scanner performance gave +0.017 [0.007, 0.027].

Only Qwen 2.5 32B had predictions from decoded profiles for this development control. Adding its prediction
for each outcome to a ridge model with demographics and scanner performance gave +0.008 [0.004, 0.013].
Allowing all 27 predictions together gave +0.025 [0.015, 0.035]. These are gains in a downstream regression.
The same comparison was unavailable for the four models with clearer holdout gains.

**Exploratory discounting result.** In HCP, we additionally adjusted for Big Five and a general cognition
composite. Task maps improved prediction of patience for $40,000 by +0.086 [0.038, 0.133] on 740
participants. The $200 estimate was +0.030 [−0.014, 0.073]. The work log describes an advance plan to test
the broader finding in UCLA CNP, using age, gender, diagnosis, task performance and WAIS scores. The result
did not replicate (−0.017 [−0.074, 0.037], n = 234).

The work log estimated roughly 50% power in advance by scaling the HCP interval width. UCLA included
clinical groups, used smaller stakes and lacked the social task that contributed much of the HCP signal.
These differences limit comparability. Neither the log nor the imaging design notes constitute a timestamped
preregistration.

**Soft-token adapters.** On a split with 520 training, 80 validation and 162 test participants, version 1
improved on shuffled tokens by +0.18 [0.08, 0.28] across eight unseen measures. Its mean r on the two
discounting measures was 0.20. Across five folds covering all 762 development participants, the advantage
over shuffled tokens was +0.10 [0.06, 0.14], but mean r fell to 0.07 on unseen measures and 0.08 on
discounting. The difference relative to the decoded-ability average was −0.17 [−0.20, −0.13]. The cross-fit
figures come from the published work-log excerpt.

Version 2's five-fold gain over the text profile alone was +0.031 [−0.003, 0.064] on unseen measures. For
discounting, replacing shuffled tokens with the person's own tokens while keeping the text fixed gave +0.007
[−0.046, 0.059]. Across all eight measures, the text-plus-token model scored 0.115 compared with 0.241 for
the decoded-ability average.

## 6. Discussion

**Personality.** Shuffling Big Five scores while keeping demographics fixed substantially reduced
self-report prediction. The effect on task prediction was smaller. Ridge also scored lower on tasks,
suggesting that the choice of predictors and outcomes matters alongside the model. Differences from ridge
depend on the estimator, input encoding and access to training labels.

**Prompt information.** Correlations across cells can be high even when estimates are too large or too
small. The probe includes gender and age, so it cannot isolate knowledge about the five traits. Providing
source correlations improved task prediction, but also supplied cohort-specific supervision, including
demographic associations. These tests cannot identify the model's internal beliefs or attribute the gap to
its training text.

**Imaging.** Matching decoded profiles to participants improved mean task r in the imaging holdout. On
development data, ridge gained little on average from adding maps to scanner performance and demographics.
The comparisons suggest overlapping predictive information. They cannot establish how much of the language
models' gain was due to task ability. In the adapter experiments, averaging decoded scores provided a
stronger reference than either adapter on the eight unseen measures.

## 7. Limitations

- **Sampling and scope.** The main sample consisted of healthy young US adults with complete data. The
  600-person subset depended on scan availability and file order. Lab tasks were measured once. Reliability
  may limit correlations [6], and everyday behavior was outside the evaluation.
- **Related participants.** HCP includes twins and siblings. Restricted family IDs were unavailable for
  grouping. Relatives may cross folds or splits, which can inflate estimates for trained predictors and
  decoders. Resampling individuals can also understate uncertainty for language models without a trained
  decoder.
- **Design changes.** After early analyses, we expanded the task list from 4 to 11, switched from resting
  connectivity to task maps and added cognitive scores. The imaging holdout tested three planned comparisons
  within HCP. Other HCP analyses were exploratory. The same people can contribute to several comparisons, so
  agreement across models on this holdout is evidence from one cohort.
- **Reproducibility.** The split of 762 development and 236 holdout participants followed download order.
  Without the original subject lists, it cannot be reconstructed exactly. We did not regress head motion out
  of the task maps. We used one prompt template per condition and tested some conditions on only a subset of
  models.
- **Uncertainty.** Participant bootstraps omit variation from refitting models, choosing folds, drawing
  another shuffle or set of examples, and sampling new responses. Sonnet and Opus used default sampling. The
  analysis code has not undergone a full independent audit.

## 8. Conclusion

For these participants, Big Five profiles predicted other self-reports better than lab performance. In the
two models tested, adding vocabulary, reading and processing speed scores improved prediction of the 11 lab
outcomes. Whether the gains transfer to other populations or everyday choices remains open.

## Disclosure, data and code

The code, analyses and much of the text were produced with substantial AI assistance (Claude Code), directed
and reviewed by the author. The author checked the original results against saved outputs. The December
revision used AI assistance for editing and aggregate checks, with no new inference or participant-level
analysis. This working paper has not been peer reviewed.

Prompts sent to Anthropic included demographics, percentile ranks and, in some conditions, example outcomes
or aggregate correlations. They omitted participant identifiers. Open-weight models ran on rented GPUs.

The repository provides aggregate results, figure data and code. Scripts print the resting-state, adjusted
discounting and Qwen controls. Work-log excerpts document the version 1 cross-fit and UCLA plan. The README
lists analyses requiring the unavailable split.

HCP data were provided by the Human
Connectome Project, WU-Minn Consortium (Principal Investigators: David Van Essen and Kamil Ugurbil;
1U54MH091657), funded by the 16 NIH Institutes and Centers that support the NIH Blueprint for Neuroscience
Research, and by the McDonnell Center for Systems Neuroscience at Washington University. Under HCP's
open-access data use terms, subject-level data are not redistributed.

## References

<div class="refs">

1. Argyle, L. P., Busby, E. C., Fulda, N., Gubler, J. R., Rytting, C., & Wingate, D. (2023). [Out of one, many:
   Using language models to simulate human samples](https://doi.org/10.1017/pan.2023.2). *Political Analysis*, 31(3), 337–351.
2. Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S. (2023). [Generative
   agents: Interactive simulacra of human behavior](https://doi.org/10.1145/3586183.3606763).
   *Proceedings of UIST 2023*, Article 2, 22 pp.
3. Park, J. S., Zou, C. Q., Shaw, A., Hill, B. M., Cai, C., Morris, M. R., Willer, R., Liang, P., & Bernstein,
   M. S. (2024). [Generative agent simulations of 1,000 people](https://arxiv.org/abs/2411.10109v1). arXiv:2411.10109v1.
4. Peng, T., et al. (2026). [Digital twins are funhouse mirrors: Five systematic distortions](https://doi.org/10.1126/sciadv.aeh8260).
   *Science Advances*, 12(36), eaeh8260. Preprint arXiv:2509.19088.
5. Dang, J., King, K. M., & Inzlicht, M. (2020). [Why are self-report and behavioral measures weakly correlated?](https://doi.org/10.1016/j.tics.2020.01.007)
   *Trends in Cognitive Sciences*, 24(4), 267–269.
6. Enkavi, A. Z., Eisenberg, I. W., Bissett, P. G., Mazza, G. L., MacKinnon, D. P., Marsch, L. A., & Poldrack,
   R. A. (2019). [Large-scale analysis of test–retest reliabilities of self-regulation measures](https://doi.org/10.1073/pnas.1818430116).
   *PNAS*, 116(12), 5472–5477.
7. Liu, Y.-F., Lu, Y.-L., He, D., & Zhang, H. (2026). [From five dimensions to many: Large language models as
   precise and interpretable psychological profilers](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3d312e0c52a714b3c340507cd6bbf3e1-Abstract-Conference.html).
   *Proceedings of ICLR 2026*. arXiv:2511.03235.
8. Hu, T., & Collier, N. (2024). [Quantifying the persona effect in LLM simulations](https://aclanthology.org/2024.acl-long.554/).
   *Proceedings of ACL 2024*, Vol. 1 (Long Papers), 10289–10307.
9. Ye, Z., Ai, Q., Liu, Y., de Rijke, M., Zhang, M., Lioma, C., & Ruotsalo, T. (2025). [Generative language
   reconstruction from brain recordings](https://doi.org/10.1038/s42003-025-07731-7). *Communications Biology*,
   8, 346. BrainLLM preprint arXiv:2311.09889.
10. Qiu, W., Huang, Z., Hu, H., Feng, A., Yan, Y., & Ying, Z. (2025). [MindLLM: A subject-agnostic and versatile
    model for fMRI-to-text decoding](https://proceedings.mlr.press/v267/qiu25e.html). *Proceedings of ICML 2025*,
    PMLR 267, 50572–50593.
11. Lester, B., Al-Rfou, R., & Constant, N. (2021). [The power of scale for parameter-efficient prompt tuning](https://aclanthology.org/2021.emnlp-main.243/).
    *Proceedings of EMNLP 2021*, 3045–3059.
12. Van Essen, D. C., Smith, S. M., Barch, D. M., Behrens, T. E. J., Yacoub, E., & Ugurbil, K., for the WU-Minn
    HCP Consortium (2013). [The WU-Minn Human Connectome Project: An overview](https://doi.org/10.1016/j.neuroimage.2013.05.041).
    *NeuroImage*, 80, 62–79.
13. Schaefer, A., et al. (2018). [Local-global parcellation of the human cerebral cortex from intrinsic
    functional connectivity MRI](https://doi.org/10.1093/cercor/bhx179). *Cerebral Cortex*, 28(9), 3095–3114.
14. Frey, R., Pedroni, A., Mata, R., Rieskamp, J., & Hertwig, R. (2017). [Risk preference shares the
    psychometric structure of major psychological traits](https://doi.org/10.1126/sciadv.1701381).
    *Science Advances*, 3(10), e1701381.
15. Poldrack, R. A., et al. (2016). [A phenome-wide examination of neural and cognitive function](https://doi.org/10.1038/sdata.2016.110).
    *Scientific Data*, 3, 160110.
16. Llama Team, AI @ Meta (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). arXiv:2407.21783.
17. Qwen Team (2024). [Qwen2.5 technical report](https://arxiv.org/abs/2412.15115v1). arXiv:2412.15115v1.
18. Kwon, W., et al. (2023). [Efficient memory management for large language model serving with
    PagedAttention](https://doi.org/10.1145/3600006.3613165). *Proceedings of SOSP 2023*, 611–626.

</div>
