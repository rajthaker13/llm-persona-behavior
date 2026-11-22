"""
LLM arms: a zero-shot model predicts each real subject's scores from a profile.

Arms
----
demo                 age band and gender only
neo                  + measured NEO-FFI Big Five
shuffled             + another subject's measured Big Five (permutation control)
fc_neo               + Big Five decoded out-of-fold from the connectome
fc_profile           + Big Five and cognitive anchors, all decoded from the connectome
fc_profile_shuffled  + another subject's connectome-decoded profile (permutation control)
neo_fc_profile       + measured Big Five and connectome-decoded cognitive anchors

Prompts never say where a number came from, so arms differ only in the
information the numbers carry. The fc_* arms need baselines.py --fc-h5 first.

Usage
-----
    python -m experiments.hcp_validation.llm_arms --arms demo neo shuffled [--model claude-haiku-4-5]

Responses are cached in results/llm_cache.jsonl, so reruns cost nothing.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json

import anthropic
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from .common import (ANCHORS, ANCHOR_COLS, NEO_COLS, NEO_NAMES, RESULTS_DIR, ROOT,
                     TARGETS, TARGET_COLS, load_behaviour, percentile_rank)

SEED = 0
CACHE = RESULTS_DIR / "llm_cache.jsonl"
ARMS = ["demo", "neo", "shuffled", "fc_neo", "fc_profile", "fc_profile_shuffled", "neo_fc_profile"]

# Prompt text is kept exactly as run (British spelling); it is hashed into the cache keys.
SYSTEM = (
    "You estimate psychological and behavioural measurements for one real participant in the "
    "Human Connectome Project Young Adult study: about 1,200 healthy adults in the United States, "
    "aged 22 to 37. You are told what is known about the participant. For each measure, estimate "
    "the participant's percentile rank within that study sample, where 0 is the lowest score in "
    "the sample, 50 is the median and 100 is the highest. Move away from 50 only as far as the "
    "information about this participant justifies. Respond with a single JSON object mapping "
    "every measure key to a number, and nothing else."
)


def build_prompt(gender: str, age: str, traits: pd.Series | None, anchors: pd.Series | None) -> str:
    lines = ["Participant", f"- Gender: {'female' if gender == 'F' else 'male'}", f"- Age band: {age}"]
    if traits is not None:
        lines.append("- Big Five personality, as percentile rank within the study sample:")
        lines += [f"    {name}: {int(traits[col])}" for col, name in zip(NEO_COLS, NEO_NAMES)]
    if anchors is not None:
        lines.append("- Cognitive profile, as percentile rank within the study sample:")
        lines += [f"    {name}: {int(anchors[col])}" for col, name in ANCHORS.items()]
    lines += ["", "Measures to estimate (higher percentile = more of what is described)"]
    lines += [f"- {key}: {desc}" for key, (_, desc) in TARGETS.items()]
    return "\n".join(lines)


def parse(text: str, targets: list[str] = TARGET_COLS) -> dict[str, float] | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        return None
    try:
        data = json.loads(text[start:end + 1])
        return {k: float(np.clip(float(data[k]), 0, 100)) for k in targets}
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def load_cache() -> dict[str, dict[str, float]]:
    if not CACHE.exists():
        return {}
    return {r["key"]: r["pred"] for r in map(json.loads, CACHE.read_text().splitlines()) if r}


# Open-weights models served from Modal (see oss_modal.py): alias -> Hugging Face id.
OSS_MODELS = {
    "qwen2.5-32b": "Qwen/Qwen2.5-32B-Instruct",
    "mistral-small-24b": "mistralai/Mistral-Small-24B-Instruct-2501",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-3.3-70b": "meta-llama/Llama-3.3-70B-Instruct",
}
OSS_LARGE = {"llama-3.3-70b"}  # served by the two-GPU class
OSS_CHUNK = 300


def predict_modal(todo: dict[str, str], model: str, system: str, targets: list[str],
                  cache: dict[str, dict[str, float]]) -> None:
    """Send uncached prompts to the Modal-hosted model in chunks, caching as each returns."""
    # The app lives in the workspace that MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in .env
    # belong to; callers load .env before reaching here.
    import modal

    cls = "GeneratorLarge" if model in OSS_LARGE else "Generator"
    generator = modal.Cls.from_name("hcp-validation-oss", cls)(model=OSS_MODELS[model])
    items, failed = list(todo.items()), 0
    for i in range(0, len(items), OSS_CHUNK):
        chunk = items[i:i + OSS_CHUNK]
        convs = [[{"role": "system", "content": system}, {"role": "user", "content": p}] for _, p in chunk]
        texts = generator.generate.remote(convs)
        with CACHE.open("a") as fh:
            for (key, _), text in zip(chunk, texts):
                pred = parse(text, targets)
                if pred is None:
                    failed += 1
                    continue
                cache[key] = pred
                fh.write(json.dumps({"key": key, "model": model, "pred": pred}) + "\n")
        print(f"  {min(i + OSS_CHUNK, len(items))}/{len(items)} done, unparseable: {failed}", flush=True)


def request_kwargs(model: str) -> dict:
    """Haiku 4.5 takes temperature; newer models reject it and think by default."""
    if "haiku" in model:
        return {"temperature": 0}
    return {"thinking": {"type": "disabled"}}


async def predict_all(prompts: dict[str, str], model: str, concurrency: int,
                      system_extra: str | None = None,
                      targets: list[str] = TARGET_COLS,
                      system_base: str = SYSTEM) -> dict[str, dict[str, float]]:
    """
    Map prompt-hash -> predictions, calling the API only for uncached prompts.

    system_extra is appended to the system prompt as a cached block, for long
    shared context such as worked examples.
    """
    cache = load_cache()
    todo = {k: p for k, p in prompts.items() if k not in cache}
    print(f"  {len(prompts)} unique prompts, {len(todo)} to request", flush=True)
    if not todo:
        return cache
    if model in OSS_MODELS:
        full_system = system_base if not system_extra else f"{system_base}\n\n{system_extra}"
        predict_modal(todo, model, full_system, targets, cache)
        return cache

    sem = asyncio.Semaphore(concurrency)
    usage = {"in": 0, "out": 0, "cached": 0, "failed": 0}
    system: str | list = system_base
    if system_extra:
        system = [{"type": "text", "text": system_base},
                  {"type": "text", "text": system_extra, "cache_control": {"type": "ephemeral"}}]

    async with anthropic.AsyncAnthropic(max_retries=6) as client:
        async def one(key: str, prompt: str) -> None:
            async with sem:
                try:
                    resp = await client.messages.create(
                        model=model, max_tokens=2048, system=system,
                        messages=[{"role": "user", "content": prompt}], **request_kwargs(model),
                    )
                except anthropic.APIError as exc:
                    usage["failed"] += 1
                    print(f"  request failed: {type(exc).__name__}: {exc}", flush=True)
                    return
            usage["in"] += resp.usage.input_tokens
            usage["out"] += resp.usage.output_tokens
            usage["cached"] += resp.usage.cache_read_input_tokens or 0
            pred = parse("".join(b.text for b in resp.content if b.type == "text"), targets)
            if pred is None:
                usage["failed"] += 1
                return
            cache[key] = pred
            with CACHE.open("a") as fh:
                fh.write(json.dumps({"key": key, "model": model, "pred": pred}) + "\n")

        items = list(todo.items())
        if system_extra and items:  # write the cache once before fanning out
            await one(*items.pop(0))
        await asyncio.gather(*(one(k, p) for k, p in items))
    print(f"  tokens: {usage['in']:,} in / {usage['cached']:,} cached / {usage['out']:,} out, "
          f"failed: {usage['failed']}", flush=True)
    return cache


def shuffle_rows(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return df.iloc[rng.permutation(len(df))].set_axis(df.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["demo", "neo", "shuffled"], choices=ARMS)
    ap.add_argument("--model", default="claude-haiku-4-5")
    ap.add_argument("--sample", type=int, default=None, help="first N subjects that have FC-eligible scans")
    ap.add_argument("--fc-only", action="store_true", help="restrict every arm to subjects with brain data")
    ap.add_argument("--brain", default="fc", choices=["fc", "task"],
                    help="which decoded brain profile the fc_* arms use")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_behaviour()
    rng = np.random.default_rng(SEED)
    neo = percentile_rank(df[NEO_COLS])  # ranked within the full sample
    inputs: dict[str, tuple[pd.DataFrame | None, pd.DataFrame | None]] = {
        "demo": (None, None), "neo": (neo, None), "shuffled": (shuffle_rows(neo, rng), None),
    }

    fc_path = RESULTS_DIR / f"{args.brain}_decoded.csv"
    fc_subjects: list[str] = []
    if fc_path.exists():
        dec = pd.read_csv(fc_path, dtype={"subject": str}).set_index("subject")
        dec = percentile_rank(dec.loc[[s for s in dec.index if s in df.index]])
        shuf = shuffle_rows(dec, rng)
        fc_subjects = dec.index.tolist()
        inputs |= {
            "fc_neo": (dec[NEO_COLS], None),
            "fc_profile": (dec[NEO_COLS], dec[ANCHOR_COLS]),
            "fc_profile_shuffled": (shuf[NEO_COLS], shuf[ANCHOR_COLS]),
            "neo_fc_profile": (neo.loc[fc_subjects], dec[ANCHOR_COLS]),
        }

    subjects = fc_subjects if args.fc_only else df.index.tolist()
    if args.sample:
        # First N subjects with all four resting runs, in the order the FC download
        # processes them, so every arm of a sampled model covers the same people.
        eligible = set(df.index[df["3T_RS-fMRI_Count"] == 4])
        subjects = [s for s in subjects if s in eligible][:args.sample]

    rows = []
    for arm in args.arms:
        if arm not in inputs:
            raise SystemExit(f"Arm '{arm}' needs {fc_path}; run baselines.py --fc-h5 first.")
        traits, anchors = inputs[arm]
        has = lambda s: all(t is None or s in t.index for t in (traits, anchors))  # noqa: E731
        subj = [s for s in subjects if has(s)]
        print(f"Arm '{arm}' on {args.model}: {len(subj)} subjects", flush=True)
        prompts, key_of = {}, {}
        for s in subj:
            p = build_prompt(df.at[s, "Gender"], df.at[s, "Age"],
                             None if traits is None else traits.loc[s],
                             None if anchors is None else anchors.loc[s])
            k = hashlib.sha256(f"{args.model}\n{SYSTEM}\n{p}".encode()).hexdigest()
            prompts[k], key_of[s] = p, k
        preds = asyncio.run(predict_all(prompts, args.model, args.concurrency))
        for s in subj:
            if key_of[s] in preds:
                label = arm.replace("fc_", f"{args.brain}_") if args.brain != "fc" else arm
                rows += [{"subject": s, "target": t, "pred": v, "arm": f"llm_{label}"}
                         for t, v in preds[key_of[s]].items()]

    out = pd.DataFrame(rows)
    path = RESULTS_DIR / f"pred_llm_{args.model}.csv"
    if path.exists():
        old = pd.read_csv(path, dtype={"subject": str})
        out = pd.concat([old[~old["arm"].isin(out["arm"].unique())], out], ignore_index=True)
    out.to_csv(path, index=False)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
