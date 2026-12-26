"""
Build the paper's figures from the saved result files.

Read estimates and intervals from experiments/hcp_validation/results/ and
save the values alongside the plots in figures/data/*.json. The Figure 1
JSON retains its original ridge_ceiling_n1190 key for downstream readers.

    python paper/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "hcp_validation" / "results"
OUT = Path(__file__).resolve().parent / "figures"
DATA = OUT / "data"
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

# Reference palette, light mode (validated: 3 slots pass all-pairs CVD + normal-vision floors).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE = "#ffffff"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"

plt.rcParams.update({
    "font.family": "Helvetica Neue",
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.linewidth": 1.0,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "svg.hashsalt": "persona-behavior-gap",
})


def summary(path: Path) -> pd.DataFrame:
    return pd.read_csv(path).set_index(["arm", "family"])


def cell(df: pd.DataFrame, arm: str, fam: str) -> dict:
    r = df.loc[(arm, fam)]
    return {"r": round(float(r.mean_r), 3), "lo": round(float(r.ci_lo), 3), "hi": round(float(r.ci_hi), 3)}


def save(fig: plt.Figure, name: str, payload: dict) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight")
    svg = OUT / f"{name}.svg"
    fig.savefig(svg, bbox_inches="tight", metadata={"Date": None})
    # Matplotlib adds trailing spaces to multiline path coordinates.
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    plt.close(fig)


def grid_x(ax: plt.Axes) -> None:
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def dot(ax, x, y, lo, hi, color, hollow=False):
    ax.plot([lo, hi], [y, y], color=color, linewidth=1.6, solid_capstyle="round", zorder=2)
    ax.scatter([x], [y], s=46, color=SURFACE if hollow else color, edgecolors=color if hollow else SURFACE,
               linewidths=1.6 if hollow else 1.4, zorder=3)


# ── Figure 1: self-report and lab task prediction ─────────────────────────────
MODELS = [
    ("Claude Opus 5", "summary_claude-opus-5_n600.csv"),
    ("Claude Sonnet 5", "summary_claude-sonnet-5_n1190.csv"),
    ("Claude Haiku 4.5", "summary_claude-haiku-4-5_n1190.csv"),
    ("Llama 3.3 70B", "summary_llama-3.3-70b_n1190.csv"),
    ("Qwen 2.5 32B", "summary_qwen2.5-32b_n1190.csv"),
    ("Mistral Small 24B", "summary_mistral-small-24b_n1190.csv"),
]
rows = []
for name, f in MODELS:
    s = summary(RES / f)
    rows.append({"model": name, "n": 600 if "opus" in f else 1190,
                 "self_report": cell(s, "llm_neo", "self_report"),
                 "behaviour": cell(s, "llm_neo", "behaviour"),
                 "shuffled_self_report": cell(s, "llm_shuffled", "self_report"),
                 "shuffled_behaviour": cell(s, "llm_shuffled", "behaviour")})
full = summary(RES / "summary_claude-sonnet-5_n1190.csv")
opus = summary(RES / "summary_claude-opus-5_n600.csv")
ridge = {f: cell(full, "ridge_demo_neo", f) for f in ("self_report", "behaviour")}
matched = {f: cell(opus, "ridge_demo_neo", f) for f in ridge}
opus_self, opus_task = matched["self_report"]["r"], matched["behaviour"]["r"]

fig, ax = plt.subplots(figsize=(6.4, 3.1))
grid_x(ax)
ys = list(range(len(rows)))[::-1]
for y, row in zip(ys, rows):
    for fam, color in (("self_report", BLUE), ("behaviour", ORANGE)):
        c = row[fam]
        dot(ax, c["r"], y, c["lo"], c["hi"], color)
for fam, color, label in (("self_report", BLUE, "Ridge (n = 1,190)\nself-report"),
                          ("behaviour", ORANGE, "Ridge (n = 1,190)\nlab tasks")):
    v = ridge[fam]["r"]
    ax.axvline(v, color=color, linewidth=1.2, linestyle=(0, (3, 2)), alpha=0.9, zorder=1)
    ax.text(v + 0.006, len(rows) - 0.35, label, fontsize=7.5, color=INK2, va="bottom", ha="left")
# Keep the original axis limits, row centers and data geometry for the animation.
ax.text(0.315, ys[0], f"Matched ridge (n = 600)\n{opus_task:.3f} tasks, {opus_self:.3f} self-report",
        ha="center", va="center", fontsize=7.5, color=INK2,
        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})
ax.set_yticks(ys, [r["model"] for r in rows])
ax.set_xlim(-0.02, 0.62)
ax.set_ylim(-0.6, len(rows) + 0.25)
ax.set_xlabel("Correlation with the person's real score (mean r across measures)")
ax.scatter([], [], s=46, color=BLUE, label="Self-report scales (16)")
ax.scatter([], [], s=46, color=ORANGE, label="Measured behavior (11)")
ax.legend(loc="lower right", fontsize=8, handletextpad=0.3, frameon=True, framealpha=1,
          edgecolor="none", facecolor=SURFACE)
save(fig, "fig1_say_vs_do", {
    "description": "HCP Young Adult. Inputs are age band, gender and Big Five scores. Mean Pearson r "
                   "across 16 self-report scales or 11 lab tasks, with 95% participant bootstrap intervals.",
    "models": rows, "ridge_ceiling_n1190": ridge, "ridge_matched_n600": matched,
    "note": f"Opus 5 was scored on 600 people. Its matched ridge benchmark is {opus_self:.3f} / "
            f"{opus_task:.3f} (self-report / lab tasks), using full-cohort out-of-fold predictions."})

# ── Figure 2: added information (lab tasks only, 600 test people) ─────────────
haiku = summary(RES / "ext_summary_claude-haiku-4-5.csv")
sonnet = summary(RES / "ext_summary_claude-sonnet-5.csv")
CONDS = [
    ("Demographics + Big Five", "llm_neo", "ridge_neo"),
    ("+ 16 self-report scales", "llm_selfreport", "ridge_selfreport"),
    ("+ 20 worked examples", "llm_fewshot", None),
    ("+ source correlations", "llm_card", None),
    ("+ 3 cognitive scores", "llm_anchors", "ridge_anchors"),
    ("+ 16 scales and 3 scores", "llm_selfreport_anchors", "ridge_selfreport_anchors"),
]
rows2 = []
for label, llm_arm, ridge_arm in CONDS:
    row = {"condition": label}
    for key, df in (("haiku_4_5", haiku), ("sonnet_5", sonnet)):
        row[key] = cell(df, llm_arm, "behaviour") if (llm_arm, "behaviour") in df.index else None
    row["ridge"] = cell(haiku, ridge_arm, "behaviour") if ridge_arm else None
    rows2.append(row)

fig, ax = plt.subplots(figsize=(6.4, 3.2))
grid_x(ax)
ys = list(range(len(rows2)))[::-1]
off = {"haiku_4_5": 0.2, "sonnet_5": 0.0, "ridge": -0.2}
col = {"haiku_4_5": BLUE, "sonnet_5": ORANGE, "ridge": AQUA}
for y, row in zip(ys, rows2):
    for key in ("haiku_4_5", "sonnet_5", "ridge"):
        c = row[key]
        if c:
            dot(ax, c["r"], y + off[key], c["lo"], c["hi"], col[key], hollow=(key == "ridge"))
ax.set_yticks(ys, [r["condition"] for r in rows2])
ax.set_xlim(-0.02, 0.42)
ax.set_xlabel("Mean r across 11 lab tasks (600 test participants)")
ax.scatter([], [], s=46, color=BLUE, label="Claude Haiku 4.5")
ax.scatter([], [], s=46, color=ORANGE, label="Claude Sonnet 5")
ax.scatter([], [], s=46, color=SURFACE, edgecolors=AQUA, linewidths=1.6, label="Ridge regression")
ax.legend(loc="upper right", fontsize=8, handletextpad=0.3)
save(fig, "fig2_what_closes_gap", {
    "description": "Each row adds information to age band, gender and Big Five separately. Mean r for 11 "
                   "lab tasks on 600 participants, with 95% bootstrap intervals. The source pool has 590 people. "
                   "Null indicates an untested arm or no corresponding ridge comparison.",
    "conditions": rows2})

# ── Figure 3: sealed confirmation, brain-decoded profile (236 people) ─────────
CONF = [
    ("Claude Sonnet 5", "confirmation_claude.csv", "LLM claude-sonnet-5"),
    ("Claude Haiku 4.5", "confirmation_claude.csv", "LLM claude-haiku-4-5"),
    ("Llama 3.3 70B", "confirmation_llama33.csv", "LLM llama-3.3-70b"),
    ("Mistral Small 24B", "confirmation_oss.csv", "LLM mistral-small-24b"),
    ("Qwen 2.5 32B", "confirmation_oss.csv", "LLM qwen2.5-32b"),
]
rows3 = []
for name, f, set_name in CONF:
    d = pd.read_csv(RES / f)
    d = d[(d["set"] == set_name) & (d["family"] == "behaviour")].set_index("arm")

    def c(arm):
        r = d.loc[arm]
        return {"r": round(float(r.mean_r), 3), "lo": round(float(r.ci_lo), 3), "hi": round(float(r.ci_hi), 3)}

    rows3.append({"model": name,
                  "own_profile": c("llm_task_profile"),
                  "another_persons_profile": c("llm_task_profile_shuffled"),
                  "personality": c("llm_neo"),
                  "own_vs_another": c("llm_task_profile - llm_task_profile_shuffled"),
                  "own_vs_personality": c("llm_task_profile - llm_neo")})

fig, ax = plt.subplots(figsize=(6.4, 2.7))
grid_x(ax)
ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)
ys = list(range(len(rows3)))[::-1]
for y, row in zip(ys, rows3):
    for key, color, o in (("own_vs_another", BLUE, 0.13), ("own_vs_personality", ORANGE, -0.13)):
        c = row[key]
        dot(ax, c["r"], y + o, c["lo"], c["hi"], color)
ax.set_yticks(ys, [r["model"] for r in rows3])
ax.set_xlim(-0.06, 0.30)
ax.set_xlabel("Difference in mean r across 11 lab tasks (95% CI)")
ax.scatter([], [], s=46, color=BLUE, label="Own vs shuffled decoded profile")
ax.scatter([], [], s=46, color=ORANGE, label="Own vs measured Big Five")
ax.legend(loc="lower right", fontsize=8, handletextpad=0.3)
save(fig, "fig3_sealed_brain_profile", {
    "description": "Task-map holdout (236 eligible). Age band and gender stay fixed. The decoded profile "
                   "contains Big Five and three cognitive scores. Contrasts compare it to a shuffled decoded "
                   "profile and to measured Big Five. Mean r over 11 lab tasks, paired 95% bootstrap intervals.",
    "models": rows3})

# ── Figure 4: what the brain adds beyond in-scanner performance (748 dev people) ─
cf = summary(RES / "confounds_summary.csv")
ARMS4 = [("Demographics + Big Five", "personality"), ("Task-fMRI maps alone", "brain"),
         ("Demographics + scanner scores", "scanner performance"),
         ("Demographics + scanner scores + maps", "scanner performance + brain")]
rows4 = [{"information": lab, **cell(cf, arm, "behaviour")} for lab, arm in ARMS4]
gain = cell(cf, "scanner performance + brain - scanner performance", "behaviour")

fig, ax = plt.subplots(figsize=(6.4, 2.2))
grid_x(ax)
ys = list(range(len(rows4)))[::-1]
for y, row in zip(ys, rows4):
    ax.barh(y, row["r"], height=0.42, color=BLUE, zorder=2)
    ax.plot([row["lo"], row["hi"]], [y, y], color=INK2, linewidth=1.0, zorder=3)
    ax.text(row["hi"] + 0.006, y, f'{row["r"]:.2f}', va="center", fontsize=8, color=INK)
ax.set_yticks(ys, [r["information"] for r in rows4])
ax.set_xlim(0, 0.42)
ax.set_xlabel("Mean r across 11 lab tasks (10-fold ridge, 95% CI)")
save(fig, "fig4_brain_vs_performance", {
    "description": "Development participants with complete in-scanner data (n=748). Scanner scores refer "
                   "to 16 measures from scanner tasks. Maps alone exclude demographics. Maps add "
                   f"{gain['r']:+.3f} [{gain['lo']:+.3f}, {gain['hi']:+.3f}] beyond demographics and performance.",
    "arms": rows4, "maps_beyond_performance": gain})

print("wrote", sorted(p.name for p in OUT.glob("*.png")))
