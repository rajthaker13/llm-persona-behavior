"""Check Figure 1 against the published CSV summaries. Python 3, no dependencies."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "hcp_validation" / "results"
FIGURE = ROOT / "paper" / "figures" / "data" / "fig1_say_vs_do.json"

# Keep the run names explicit. The Opus evaluation used a smaller sample.
RUNS = {
    "Claude Opus 5": ("claude-opus-5", 600),
    "Claude Sonnet 5": ("claude-sonnet-5", 1190),
    "Claude Haiku 4.5": ("claude-haiku-4-5", 1190),
    "Llama 3.3 70B": ("llama-3.3-70b", 1190),
    "Qwen 2.5 32B": ("qwen2.5-32b", 1190),
    "Mistral Small 24B": ("mistral-small-24b", 1190),
}


def check_cell(rows, arm, family, plotted):
    matches = [r for r in rows if r["arm"] == arm and r["family"] == family]
    if len(matches) != 1:
        raise ValueError(f"Expected one {arm}/{family} row, found {len(matches)}")
    row = matches[0]
    r, lo, hi = (float(row[k]) for k in ("mean_r", "ci_lo", "ci_hi"))
    if not -1 <= lo <= r <= hi <= 1:
        raise ValueError(f"Invalid interval for {arm}/{family}")
    values = dict(r=round(r, 3), lo=round(lo, 3), hi=round(hi, 3))
    if plotted != values:
        raise ValueError(f"{arm}/{family}: CSV {values} differs from figure {plotted}")
    return r


def main():
    figure = json.loads(FIGURE.read_text(encoding="utf-8"))
    models = figure["models"]
    if len(models) != len(RUNS) or {m["model"] for m in models} != set(RUNS):
        raise ValueError("Expected one entry for each of the six models")
    print(f"{'Model':<20} {'N':>5}  Self-report  Behavior")
    for model in models:
        name = model["model"]
        slug, n = RUNS[name]
        if model["n"] != n:
            raise ValueError(f"{name}: expected n={n}")
        with (RESULTS / f"summary_{slug}_n{n}.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        scores = []
        for family in ("self_report", "behaviour"):
            scores.append(check_cell(rows, "llm_neo", family, model[family]))
            check_cell(rows, "llm_shuffled", family, model["shuffled_" + family])
            if n == 1190:
                check_cell(rows, "ridge_demo_neo", family, figure["ridge_ceiling_n1190"][family])
        print(f"{name:<20} {n:>5}  {scores[0]:>11.3f}  {scores[1]:>8.3f}")
    print("Figure 1 matches the published summaries, including controls and intervals.")


if __name__ == "__main__":
    main()
