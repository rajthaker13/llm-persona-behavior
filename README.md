# What does a language model need to know about a person to predict what they do?

**Raj Thaker** · Working paper (not peer reviewed) · November 2026 · revised December 2026

[PDF](paper/persona-behavior-gap.pdf) · [Watch Figure 1](https://rajthaker.com/personas/) · [Check the results](#check-the-result)

Given a person's age band, gender and Big Five personality scores, can a language model predict how that person will perform on a task?

I tested six models using data from the Human Connectome Project. Across 16 self-report scales, the models scored **mean Pearson r = 0.38–0.49**. Across 11 lab tasks, they scored **0.02–0.09**. I calculated the correlation across participants for each outcome, then averaged those correlations with equal weights. A high correlation can coexist with poor estimates of individual percentiles.

![Predictions for questionnaire responses and measured behavior across six models, with bootstrap intervals](paper/figures/fig1_say_vs_do.png)

Five models were evaluated on 1,190 adults. The Opus 5 run used 600. The dashed lines show the full-cohort ridge benchmark (0.486 for self-report and 0.170 for tasks). On the Opus subset, the corresponding values were 0.515 and 0.159. Ridge learned from training outcomes and used the original trait scores. The personality prompts supplied rounded trait percentiles, age band and gender.

[Figure data and intervals](paper/figures/data/fig1_say_vs_do.json) · [Paper in Markdown](paper/persona-behavior-gap.md)

## What helped?

- **[Additional scores](paper/figures/fig2_what_closes_gap.png).** Claude Haiku 4.5 was the only language model tested separately with each addition. On 600 people, its mean task correlation rose from 0.07 to 0.26 with three measured cognitive scores and to 0.08 with 16 self-report scales. For Sonnet 5, the three scores raised the mean from 0.06 to 0.29. Giving either model sample correlations or worked examples supplied information about other participants’ outcomes.
- **[Brain profiles](paper/figures/fig3_sealed_brain_profile.png).** In an imaging holdout of 236 people, all five models had higher mean task correlations with decoded profiles than with measured Big Five scores. Paired 95% intervals excluded zero for four models. Qwen’s interval included zero. The decoded profiles also contained three cognitive scores. Age band and gender were held fixed.
- **[Scanner performance](paper/figures/fig4_brain_vs_performance.png).** On 748 development participants, adding task-fMRI maps to demographics and in-scanner task performance raised mean behavioral correlation by 0.02 for ridge regression. A [separate control](experiments/hcp_validation/supplementary.py) tested the added value of language model predictions for Qwen alone.

## December 2026 revision

- Corrected the adapter training count from 22 to **40 measures**, with eight held out. The three cognitive scores were training labels in this separate experiment. See the [measure lists](experiments/hcp_validation/adapter.py) and [per-measure results](experiments/hcp_validation/results/adapter2_per_measure.csv).
- Distinguished the full-cohort ridge predictions, the 590 source and 600 test participants, and the 762 development and 236 holdout participants in the imaging analysis. Clarified demographic inputs, percentile ranking and the limits of the scanner control.
- Labeled the matched Opus benchmark and added the existing [combined questionnaire and cognitive condition](experiments/hcp_validation/results/ext_summary_claude-haiku-4-5.csv) in Figure 2. Section 5.3 now shows three decimals. The gains calculated from the rounded means are +0.052 for Haiku and [+0.045 for Sonnet](experiments/hcp_validation/results/ext_summary_claude-sonnet-5.csv), previously reported as +0.05 and +0.04.
- Clarified how rounding and zero estimates affect [probe sign agreement](experiments/hcp_validation/results/probe_truth.csv). The revision uses existing results only. No experiments were rerun and no participant records or result CSVs changed.

## Check the result

Run this from the repository root with Python 3. It prints the six model scores and checks the plotted correlations, shuffled controls, ridge baseline and confidence intervals against the published CSV summaries. No model access or participant data is needed.

```sh
python3 scripts/check_figure1.py
```

This checks the Figure 1 JSON against the summaries, including the full-cohort ridge values. The matched Opus references come from the [600-person summary](experiments/hcp_validation/results/summary_claude-opus-5_n600.csv). The original JSON key `ridge_ceiling_n1190` is retained for compatibility. The Opus benchmark is under `ridge_matched_n600`. Repeating the analysis requires the [source data](#reproducing).

## Rebuild the figures

The aggregate results are included. To regenerate all four figures and their JSON data, run these commands from the repository root in a Python environment.

```sh
python -m pip install matplotlib pandas
python paper/make_figures.py
```

This recreates the plots without participant records or model calls. For the underlying experiments, see [data access and reproduction](#reproducing) and [the original split limitation](#what-can-be-regenerated).

With Pandoc and WeasyPrint installed, rebuild the paper from the repository root after regenerating the figures.

```sh
cd paper
pandoc --from=markdown-tex_math_dollars --to=html5 --standalone --css=paper.css persona-behavior-gap.md -o persona-behavior-gap.html
weasyprint persona-behavior-gap.html persona-behavior-gap.pdf
```

## What is here

| Path | Contents |
|---|---|
| `paper/` | The paper (PDF and Markdown source), figures (PNG, SVG) and the exact plotted numbers (`figures/data/*.json`) |
| `experiments/hcp_validation/` | All analysis code |
| `experiments/hcp_validation/results/` | Aggregate results only: per-measure and per-family correlations, contrasts and intervals |
| `experiments/hcp_validation/LOG_EXCERPTS.md` | Work-log entries for the UCLA CNP plan and result, and the adapter version 1 cross-fit summary |
| `experiments/hcp_validation/DESIGN.md` | Historical design notes, superseded by the paper |
| `scripts/compute_hcp_fc.py` | HCP download and parcellation helpers used by the FC and task-map steps |

Per-person data and predictions are **not** included. HCP's open-access data use terms do not allow
redistribution of subject-level data. The Basel–Berlin and UCLA CNP data are not redistributed here either.

## What can be regenerated

The figures can be rebuilt from public aggregates. Exact reproduction of the HCP imaging analyses also depends on the original **development/sealed split**. The 762 development participants were those whose task maps had been downloaded at the time of a snapshot,
and the 236 held-out participants are the rest of the 998 with complete task maps. The split was set by download order,
not a seeded draw, and subject lists are not distributed, so it cannot be rebuilt exactly. The code reads it from
`results/task_decoded_n762.csv`, which is not included. These analyses depend on it:

- development-set trained models (Section 5.4; `summary_claude-haiku-4-5_n762.csv`)
- sealed confirmation, Figure 3 (`confirm.py`)
- in-scanner performance control, Figure 4 (`confounds.py`)
- resting-state control, decision signal and LLM-versus-performance analyses (`supplementary.py`)
- the brain adapters (`adapter.py`, `adapter1cv.py`, `adapter2.py`)
- the exploratory activation report (`brain_report.py`, not in the paper)

Sections 5.1–5.3 and the UCLA CNP replication do not use this split. The author reran all three
`supplementary.py` analyses and the version 1 adapter cross-fit summary on the original data on
2026-11-22 and reported an exact match. The three supplementary analyses print their results. The [work-log excerpts](experiments/hcp_validation/LOG_EXCERPTS.md) include the cross-fit summary. The public aggregates do not contain the participant-level predictions needed to recalculate bootstrap intervals.

## Reproducing

### Figure 1 (Section 5.1)

To repeat the experiment, you need the behavioral CSV and model access. You can skip imaging downloads.
[llm_arms](experiments/hcp_validation/llm_arms.py) skips requests only for matches in
`experiments/hcp_validation/results/llm_cache.jsonl`. Uncached prompts can incur API or GPU charges.

1. Register for HCP Young Adult open access at [db.humanconnectome.org](https://db.humanconnectome.org)
   and accept the data use terms. Save the behavioral CSV at
   `data/hcp/HCP_YA_subjects_2026_04_04_17_01_05.csv`, the path in [common.py](experiments/hcp_validation/common.py).
2. From the repository root, use Python 3.11 and run `python -m pip install -r requirements.txt`.
   Set `ANTHROPIC_API_KEY` for Claude. For open-weight models, see [Modal setup](#modal-setup).
3. Run [baselines](experiments/hcp_validation/baselines.py) once without flags, then generate and score
   predictions for each model. This example uses Haiku.

```sh
python -m experiments.hcp_validation.baselines
M=claude-haiku-4-5
python -m experiments.hcp_validation.llm_arms --model "$M" --arms demo neo shuffled
python -m experiments.hcp_validation.analyze --model "$M" \
  --arms ridge_demo ridge_demo_neo llm_demo llm_neo llm_shuffled
```

Repeat the last two commands with `M` set to `claude-sonnet-5`, `llama-3.3-70b`, `qwen2.5-32b`,
`mistral-small-24b` and `claude-opus-5`. For Opus only, append `--sample 600` to `llm_arms`.
This selects the first 600 eligible participants in file order with four resting-state runs recorded in the CSV.
The Opus ridge comparison restricts full-cohort out-of-fold predictions to these people. Section 5.3 uses
the same 600 for evaluation but trains ridge only on the other 590. The examples come from those 590.
Their percentile ranks use the full cohort, including test participants in the reference distribution.

The [model mapping](experiments/hcp_validation/llm_arms.py) specifies `meta-llama/Llama-3.3-70B-Instruct`,
`Qwen/Qwen2.5-32B-Instruct` and `mistralai/Mistral-Small-24B-Instruct-2501`. The [adapters](experiments/hcp_validation/adapter.py)
use `meta-llama/Llama-3.1-8B-Instruct`. Model names and prompts alone cannot guarantee identical outputs across runs.

[analyze](experiments/hcp_validation/analyze.py) writes `summary_M_n1190.csv` (`summary_M_n600.csv` for Opus)
under `experiments/hcp_validation/results/`. [Rebuild the figures](#rebuild-the-figures) after scoring all six models.

### Modal setup

For open-weight models, authenticate with [Modal](https://modal.com) using `modal token new`.
Create two Modal secrets holding a Hugging Face token. Use `huggingface` for Qwen, Mistral and the
Llama 3.1 8B adapters and `huggingface-llama33` for Llama 3.3 70B. Deploy the model app with
`modal deploy experiments/hcp_validation/oss_modal.py` (`hcp-validation-oss`). The weights volume
`hcp-validation-oss-weights` is created on first use.

### Other analyses

- **Replications.** Put Basel–Berlin Risk Study data in `data/bbrs/` in the layout `bbrs.py` reads.
  For UCLA CNP (OpenNeuro ds000030), put `participants.tsv` and `phenotype/` in `data/cnp/`.
  `cnp fetch` downloads the contrast maps.
- **HCP imaging (Section 5.4).** Check the [original split limitation](#what-can-be-regenerated) first.
  Set `HCP_ACCESS_KEY` and `HCP_SECRET_KEY` for the `hcp-openaccess` bucket. Use `compute_task_maps` for
  task fMRI. Only the resting-state control needs [compute_fc](experiments/hcp_validation/compute_fc.py),
  which estimates a download of 1.75 GB per uncached participant.
- **Adapters (Section 5.4).** Deploy `experiments/hcp_validation/adapter_modal.py` (`hcp-validation-adapter`)
  and `experiments/hcp_validation/adapter2_modal.py` (`hcp-validation-adapter2`) with `modal deploy`.
- **Exploratory report.** `brain_report.py` needs `atlas_cache/lh.Schaefer2018_400Parcels_7Networks_order.annot`
  and `atlas_cache/rh.Schaefer2018_400Parcels_7Networks_order.annot` from the CBIG Schaefer2018 release
  (FreeSurfer fsaverage labels). No script downloads them.

Prefix each analysis module below with `python -m experiments.hcp_validation.` and replace `M` with the model name.
Check the source before using `--help`. [confounds.py](experiments/hcp_validation/confounds.py) ignores it,
runs the analysis and can overwrite results.

| Paper | Commands | Output in `results/` |
|---|---|---|
| 5.1, Basel–Berlin | `bbrs run --model M`, then `bbrs analyze --model M` | `bbrs_per_target_M.csv` |
| 5.2 | `extensions probe --models claude-haiku-4-5 claude-sonnet-5 claude-opus-5` | `probe_*.csv` |
| 5.3, Fig. 2 | `extensions run --model claude-haiku-4-5`; `extensions run --model claude-sonnet-5 --arms anchors fewshot card`; then `extensions analyze --model M` (needs the 5.1 arms for M) | `ext_summary_M.csv`, `ext_per_target_M.csv` (paired contrasts printed only) |
| 5.4, task maps | `compute_task_maps`, then `baselines --task-h5 data/hcp/HCP_task_maps_Schaefer400.h5` | `task_decoded.csv`, `pred_baselines.csv` |
| 5.4, trained | Run `baselines --task-h5` with a development-only HDF5 file, then `analyze --arms ridge_demo ridge_demo_neo ridge_task ridge_demo_neo_plus_task` | `summary_claude-haiku-4-5_n762.csv` |
| 5.4, Fig. 3 | `confirm --models claude-sonnet-5 claude-haiku-4-5` (likewise the open models) | `confirmation_*.csv` |
| 5.4, Fig. 4 | `confounds` | `confounds_summary.csv` |
| 5.4, decision signal | `supplementary patience` | printed |
| 5.4, resting state | `compute_fc`, then `supplementary rest` | printed |
| 5.4, Qwen control | `llm_arms --model qwen2.5-32b --brain task --arms fc_profile`, then `supplementary llm` | printed |
| 5.4, CNP | `cnp fetch`, then `cnp analyze` | `cnp_replication.csv` |
| 5.4, adapters | `adapter run` / `analyze` (v1); `adapter1cv run` / `analyze` (v1 cross-fit, printed only); `adapter2 run` / `analyze` (v2) | `adapter_summary.csv`, `adapter2_summary.csv` |
| Figures | `python paper/make_figures.py` | `paper/figures/` |

Notes:

- `analyze` scores only the people common to every selected arm. Keep the explicit Figure 1 `--arms` list
  to avoid restricting the sample to participants with task maps.
- Each `baselines` run replaces `pred_baselines.csv`. With `--task-h5` it also replaces `task_decoded.csv`.
- Result file names carry the model name and n. The `_n762` summary contains ridge arms only; its model name is
  the script default.
- `confirm.py` always writes `confirmation.csv`. The committed `confirmation_claude.csv`, `confirmation_oss.csv`
  and `confirmation_llama33.csv` are that output from three runs, renamed by model group.
- The original holdout comparisons have already been reported. Repeating them on the same people would reuse the holdout. The confirmation files give the estimates and intervals but omit per-model counts after response filtering.

## Limitations

HCP includes twins and siblings. Restricted family IDs were unavailable for grouping splits or resampling.
Related participants can inflate predictive scores and make participant-level intervals too narrow.
The intervals condition on fixed predictions and are unadjusted for multiple comparisons. The task results
concern one-time lab measures, mostly cognitive, in a sample of healthy young US adults.

The [historical design notes](experiments/hcp_validation/DESIGN.md) describe changes made after early analyses
and three planned imaging comparisons. The notes lack an external timestamp. The imaging holdout is part of HCP
and its exact split is unavailable. Other HCP analyses were exploratory. Some conditions used only a subset
of models. Section 7 of the paper gives the full limitations.

The code has not undergone a full independent audit. Three analyses were reconstructed in [supplementary.py](experiments/hcp_validation/supplementary.py) from the original runs. The prompts retain their original spelling to preserve cache keys.

## Acknowledgements

Data were provided by the Human Connectome Project, WU-Minn Consortium (Principal Investigators: David Van
Essen and Kamil Ugurbil; 1U54MH091657), funded by the 16 NIH Institutes and Centers that support the NIH
Blueprint for Neuroscience Research, and by the McDonnell Center for Systems Neuroscience at Washington
University.

## License

Code: MIT (see `LICENSE`). The paper and figures: © 2026 Raj Thaker, all rights reserved until a final version
is posted.
