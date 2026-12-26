# What does a language model need to know about a person to predict what they do?

**Raj Thaker** · working paper, not peer reviewed · November 2026 · [PDF](paper/persona-behavior-gap.pdf)

Given a person's Big Five personality scores, can a language model predict how that person will perform on a task?

I tested six models on data from the Human Connectome Project. Across 16 self-report measures, the models' predictions correlated with the answers people gave (**mean Pearson r = 0.38–0.49**). Across 11 behavioral measures, the same models scored **0.02–0.09**. A ridge regression using the same inputs scored 0.49 and 0.17, respectively, on the full sample.

![Predictions for questionnaire responses and measured behavior across six models, with bootstrap intervals](paper/figures/fig1_say_vs_do.png)

Five models were evaluated on 1,190 adults. The Opus 5 run used 600. [Figure data and intervals](paper/figures/data/fig1_say_vs_do.json) · [Paper in Markdown](paper/persona-behavior-gap.md)

## What helped?

Three short cognitive tests closed more of the behavioral prediction gap than 16 additional questionnaires. Profiles decoded from task fMRI also helped four of five models in a held-out group of 236 people. Nearly all that signal was available from how well people performed the tasks in the scanner.

## Rebuild the figures

The aggregate results are included. To regenerate all four figures and their JSON data, run these commands from the repository root in a Python environment.

```sh
python -m pip install matplotlib pandas
python paper/make_figures.py
```

This recreates the plots without participant records or model calls. For the underlying experiments, see [data access and reproduction](#reproducing) and [the original split limitation](#what-can-be-regenerated).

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

With your own HCP access, the code regenerates every analysis except one input: the **development/sealed
split**. The 762 development people were those whose task maps had been downloaded at the time of a snapshot,
and the 236 sealed people are the rest of the 998 with complete task maps. The split was set by download order,
not a seeded draw, and subject lists are not distributed, so it cannot be rebuilt exactly. The code reads it from
`results/task_decoded_n762.csv`, which is not included. These analyses depend on it:

- development-set trained models (Section 5.4; `summary_claude-haiku-4-5_n762.csv`)
- sealed confirmation, Figure 3 (`confirm.py`)
- in-scanner performance control, Figure 4 (`confounds.py`)
- resting-state control, decision signal and LLM-versus-performance analyses (`supplementary.py`)
- the brain adapters (`adapter.py`, `adapter1cv.py`, `adapter2.py`)
- the exploratory activation report (`brain_report.py`, not in the paper)

Everything else, including Sections 5.1–5.3 and the UCLA CNP replication, does not use the split. All three
`supplementary.py` analyses and the adapter version 1 cross-fit summary were rerun on the original data on
2026-11-22 and reproduce the reported numbers exactly.

## Reproducing

1. **Data access.** Register for HCP Young Adult open access at
   [db.humanconnectome.org](https://db.humanconnectome.org), accept the data use terms, and create AWS
   credentials for the `hcp-openaccess` bucket. Save the behavioral CSV as
   `data/hcp/HCP_YA_subjects_2026_04_04_17_01_05.csv`; that path is hard-coded as `CSV_PATH` in
   `experiments/hcp_validation/common.py`. For the replications, obtain the Basel–Berlin Risk Study data (into
   `data/bbrs/`, in the folder layout `bbrs.py` reads) and UCLA CNP, OpenNeuro ds000030 (`participants.tsv` and
   `phenotype/` into `data/cnp/`; `cnp.py fetch` downloads the contrast maps).
2. **Environment.** Python 3.11; `pip install -r requirements.txt`. Copy `.env.example` to `.env` and fill in
   your own keys (`ANTHROPIC_API_KEY`, `HCP_ACCESS_KEY`, `HCP_SECRET_KEY`).
3. **Modal.** Open-weights models and adapters run on [Modal](https://modal.com) (authenticate with
   `modal token new`). Create two secrets holding a Hugging Face token: `huggingface` (Qwen, Mistral and the
   Llama 3.1 8B adapters) and `huggingface-llama33` (Llama 3.3 70B). Deploy the apps with
   `modal deploy experiments/hcp_validation/oss_modal.py` (app `hcp-validation-oss`), `adapter_modal.py`
   (`hcp-validation-adapter`) and `adapter2_modal.py` (`hcp-validation-adapter2`). The weights volume
   `hcp-validation-oss-weights` is created on first use.
4. **Atlas files.** `brain_report.py` needs `atlas_cache/lh.Schaefer2018_400Parcels_7Networks_order.annot` and
   `atlas_cache/rh.Schaefer2018_400Parcels_7Networks_order.annot` (the FreeSurfer fsaverage labels from the CBIG
   Schaefer2018 release); no script downloads them. The other atlases download themselves.

LLM calls are cached in `results/llm_cache.jsonl`, so reruns are free. Each analysis module takes `--help`. Model
names: `claude-opus-5`, `claude-sonnet-5`, `claude-haiku-4-5`, `llama-3.3-70b`, `qwen2.5-32b`,
`mistral-small-24b`. Prefix every module with `python -m experiments.hcp_validation.`

| Paper | Commands | Output in `results/` |
|---|---|---|
| Inputs | `compute_task_maps`; `compute_fc` (resting state); `baselines --task-h5 data/hcp/HCP_task_maps_Schaefer400.h5` | brain features, ridge baselines |
| 5.1, Fig. 1 | `llm_arms --model M --arms demo neo shuffled` (Opus: add `--sample 600`), then `analyze --model M --arms ridge_demo ridge_demo_neo llm_demo llm_neo llm_shuffled` | `summary_M_n1190.csv` (`_n600` for Opus) |
| 5.1, Basel–Berlin | `bbrs run --model M`, then `bbrs analyze --model M` | `bbrs_per_target_M.csv` |
| 5.2 | `extensions probe --models claude-haiku-4-5 claude-sonnet-5 claude-opus-5` | `probe_*.csv` |
| 5.3, Fig. 2 | `extensions run --model claude-haiku-4-5`; `extensions run --model claude-sonnet-5 --arms anchors fewshot card`; then `extensions analyze --model M` (needs the 5.1 arms for M) | `ext_summary_M.csv` |
| 5.4, trained | `analyze --model claude-haiku-4-5` after `baselines --task-h5` on the development set | `summary_claude-haiku-4-5_n762.csv` |
| 5.4, Fig. 3 | `confirm --models claude-sonnet-5 claude-haiku-4-5` (likewise the open models) | `confirmation_*.csv` |
| 5.4, Fig. 4 | `confounds` | `confounds_summary.csv` |
| 5.4, controls | `supplementary 'patience'`, `supplementary 'rest'`; `llm_arms --model qwen2.5-32b --brain task --arms fc_profile`, then `supplementary 'llm'` | printed |
| 5.4, CNP | `cnp fetch`, then `cnp analyze` | `cnp_replication.csv` |
| 5.4, adapters | `adapter run` / `analyze` (v1); `adapter1cv run` / `analyze` (v1 cross-fit, printed only); `adapter2 run` / `analyze` (v2) | `adapter_summary.csv`, `adapter2_summary.csv` |
| Figures | `python paper/make_figures.py` | `paper/figures/` |

Notes:

- `analyze` scores only the people common to every arm it reads. Once `baselines --task-h5` has run, calling
  `analyze` without `--arms` restricts to the 998 people with task maps, so pass the `--arms` list shown above
  to get the n = 1,190 numbers.
- Result file names carry the model name and n. The `_n762` summary contains ridge arms only; its model name is
  the script default.
- `confirm.py` always writes `confirmation.csv`. The committed `confirmation_claude.csv`, `confirmation_oss.csv`
  and `confirmation_llama33.csv` are that output from three runs, renamed by model group.
- The sealed confirmation is meant to be run once, and it has already been run for the results reported here.

## Limitations

HCP contains twins and siblings, and family IDs are restricted, so cross-validation folds are not
family-aware; this inflates the trained brain results most. "Behavior" means lab tasks measured once. One main
dataset of healthy young US adults. Several design choices were made after early looks at development data
(disclosed in the paper); the key brain result was confirmed on a sealed set, and the other analyses are
exploratory. The development/sealed split is not distributed (see above). Some arms ran on a subset of models.
Full list in Section 7 of the paper.

## AI assistance

The code, the analyses and much of the paper text were produced with substantial AI assistance (Claude Code), directed and reviewed by the author. The code has not been independently reviewed. Three analyses
whose original runs were not saved as scripts were re-implemented in `supplementary.py`; they reproduce the
reported numbers exactly. Prompt and measure text sent to the models keeps its original British spelling,
because changing it would change the prompts and their cache keys.

## Future work on the code

These were left alone so that no reported number could move:

- Rename the adapter scripts (`adapter.py`, `adapter1cv.py`, `adapter2.py`) to `adapter_v1.py`,
  `adapter_v1_crossfit.py` and `adapter_v2.py`, and share one Modal training core between `adapter_modal.py`
  and `adapter2_modal.py`.
- Move `col_r` (four copies), the ridge alpha grids and the HCP S3 helpers into `common.py`, and drop the
  `sys.path` import of `scripts/compute_hcp_fc.py`.
- Rename the `fc_*` arms, which are also used for task maps (`--brain task`).
- Tag `confirm.py` output by model; save the adapter version 1 cross-fit summary to a file; use one bootstrap
  count everywhere (now 2,000, except 500 and 1,000 in the adapter analyses).
- Pin the vLLM version and the CBIG atlas download; add smoke tests on synthetic data.

## Acknowledgements

Data were provided by the Human Connectome Project, WU-Minn Consortium (Principal Investigators: David Van
Essen and Kamil Ugurbil; 1U54MH091657), funded by the 16 NIH Institutes and Centers that support the NIH
Blueprint for Neuroscience Research, and by the McDonnell Center for Systems Neuroscience at Washington
University.

## License

Code: MIT (see `LICENSE`). The paper and figures: © 2026 Raj Thaker, all rights reserved until a final version
is posted.
