"""
Residual brain adapter.

The frozen language model reads a text profile decoded from the scan, plus a few
soft tokens produced from the scan by a small trained network. The network's
output starts at zero, so training begins exactly at the text-only result and
any gain is what the soft tokens add beyond the words.

During training the measure being asked about is removed from the text profile,
so the soft tokens learn to supply what the profile lacks. That is the situation
at test time for a measure the adapter has never seen.

Deploy:
    modal deploy experiments/hcp_validation/adapter2_modal.py
Driven by experiments/hcp_validation/adapter2.py.
"""

import modal

app = modal.App("hcp-validation-adapter2")

weights = modal.Volume.from_name("hcp-validation-oss-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.46.3", "accelerate==1.1.1", "numpy<2",
                 "huggingface_hub[hf_transfer]", "sentencepiece", "protobuf")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/weights/hf"})
)

SYSTEM = (
    "You estimate measurements for one real participant in the Human Connectome Project Young Adult "
    "study: about 1,200 healthy adults in the United States aged 22 to 37. Answer with a single digit "
    "from 0 to 9 giving the tenth of the study sample the participant falls in on the measure, where "
    "0 is the lowest tenth and 9 is the highest tenth."
)
BRAIN = "<<BRAIN>>"


@app.function(
    gpu="A100-80GB",
    image=image,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/weights": weights},
    timeout=6 * 3600,
    max_containers=5,
)
def train_and_eval(payload: dict) -> dict:
    import time

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hp = payload["hyper"]
    torch.manual_seed(payload["seed"])
    rng = np.random.default_rng(payload["seed"])
    dev = torch.device("cuda")

    tok = AutoTokenizer.from_pretrained(payload["model_id"])
    llm = AutoModelForCausalLM.from_pretrained(payload["model_id"], torch_dtype=torch.bfloat16).to(dev)
    weights.commit()
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    embed = llm.get_input_embeddings()
    d_model = embed.weight.shape[1]
    emb_scale = embed.weight.float().std().item()

    digit_ids = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(x) == 1 for x in digit_ids), digit_ids
    digit_ids = torch.tensor([x[0] for x in digit_ids], device=dev)

    brain = torch.tensor(np.array(payload["brain"], dtype=np.float32), device=dev)
    deciles = np.array(payload["deciles"], dtype=np.int64)
    gender, age, measures = payload["gender"], payload["age"], payload["measures"]
    profile = np.array(payload["profile"], dtype=np.int64)  # (n_subjects, n_profile_items) percentiles
    profile_names, profile_measure = payload["profile_names"], payload["profile_measure"]
    k = hp["n_tokens"]

    class Adapter(nn.Module):
        def __init__(self, d_in: int) -> None:
            super().__init__()
            self.drop_in = nn.Dropout(hp["input_dropout"])
            self.net = nn.Sequential(nn.Linear(d_in, hp["hidden"]), nn.GELU(), nn.Dropout(0.1),
                                     nn.Linear(hp["hidden"], k * d_model))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(self.drop_in(x)).view(-1, k, d_model) * emb_scale

    adapter = Adapter(brain.shape[1]).to(dev)

    def encode(text: str) -> torch.Tensor:
        return torch.tensor(tok.encode(text, add_special_tokens=False), device=dev)

    def pieces(s: int, m: int, text_from: int | None, with_tokens: bool):
        who = f"Participant: {'female' if gender[s] == 'F' else 'male'}, age band {age[s]}."
        if text_from is not None:
            items = [f"{n} {profile[text_from, j]}" for j, n in enumerate(profile_names)
                     if profile_measure[j] != m]
            who += "\nEstimated percentile ranks within the study sample: " + "; ".join(items) + "."
        scan = f"\nBrain scan: {BRAIN}" if with_tokens else ""
        user = f"{who}{scan}\nMeasure: {measures[m]}\nWhich tenth of the sample (0 to 9)?"
        text = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        if not with_tokens:
            return encode(text), None
        pre, _, post = text.partition(BRAIN)
        return encode(pre), encode(post)

    def forward(items: list[tuple[int, int]], text_from: list, token_from: list) -> torch.Tensor:
        """items: (subject, measure). text_from / token_from: source subject per item, or None."""
        use_tokens = token_from[0] is not None
        tokens = adapter(brain[token_from]).to(torch.bfloat16) if use_tokens else None
        seqs = []
        for i, (s, m) in enumerate(items):
            pre, post = pieces(s, m, text_from[i], use_tokens)
            parts = [embed(pre)] + ([tokens[i], embed(post)] if use_tokens else [])
            seqs.append(torch.cat(parts))
        length = max(len(x) for x in seqs)
        x = torch.zeros(len(seqs), length, d_model, dtype=torch.bfloat16, device=dev)
        mask = torch.zeros(len(seqs), length, dtype=torch.long, device=dev)
        for i, sq in enumerate(seqs):
            x[i, length - len(sq):] = sq
            mask[i, length - len(sq):] = 1
        hidden = llm.model(inputs_embeds=x, attention_mask=mask).last_hidden_state[:, -1]
        return llm.lm_head(hidden)[:, digit_ids].float()

    grid = torch.arange(10, device=dev, dtype=torch.float32)

    @torch.no_grad()
    def predict(subjects: list[int], meas: list[int], text: str, tokens: str) -> np.ndarray:
        """text / tokens: 'own', 'other' or 'none'."""
        adapter.eval()
        perm = rng.permutation(len(subjects))
        other = {s: subjects[perm[i]] for i, s in enumerate(subjects)}
        pick = {"own": lambda s: s, "other": lambda s: other[s], "none": lambda s: None}
        out = np.full((len(subjects), len(measures)), np.nan, dtype=np.float32)
        items = [(i, s, m) for i, s in enumerate(subjects) for m in meas]
        for b in range(0, len(items), hp["eval_batch"]):
            chunk = items[b:b + hp["eval_batch"]]
            logits = forward([(s, m) for _, s, m in chunk],
                             [pick[text](s) for _, s, _ in chunk], [pick[tokens](s) for _, s, _ in chunk])
            e = (F.softmax(logits, dim=-1) * grid).sum(-1).cpu().numpy()
            for (i, _, m), v in zip(chunk, e):
                out[i, m] = v
        return out

    def mean_r(pred: np.ndarray, subjects: list[int], meas: list[int]) -> float:
        rs = []
        for m in meas:
            y, p = deciles[subjects, m], pred[:, m]
            ok = y >= 0
            if ok.sum() > 10 and p[ok].std() > 0:
                rs.append(np.corrcoef(p[ok], y[ok])[0, 1])
        return float(np.mean(rs)) if rs else 0.0

    train, val, test = payload["train_idx"], payload["val_idx"], payload["test_idx"]
    train_meas, all_meas = payload["train_measures"], list(range(len(measures)))
    examples = [(s, m) for s in train for m in train_meas if deciles[s, m] >= 0]
    opt = torch.optim.AdamW(adapter.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    per_epoch = len(examples) // hp["batch"]
    total = hp["epochs"] * per_epoch
    if hp.get("max_steps"):
        total = min(total, hp["max_steps"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=max(total, 2), pct_start=0.1)
    check_every = max(1, min(per_epoch, total) // hp["checks_per_epoch"])

    t0 = time.time()
    start = mean_r(predict(val, train_meas, "own", "none"), val, train_meas)
    log = [{"step": 0, "val_r_text_only": start}]
    print(log[-1], flush=True)
    best, best_state, step, running = start, None, 0, []
    while step < total:
        order = rng.permutation(len(examples))
        for b in range(0, len(order) - hp["batch"] + 1, hp["batch"]):
            adapter.train()
            items = [examples[i] for i in order[b:b + hp["batch"]]]
            who = [s for s, _ in items]
            logits = forward(items, who, who)
            y = torch.tensor([deciles[s, m] for s, m in items], device=dev, dtype=torch.float32)
            soft = F.softmax(-((grid[None] - y[:, None]) ** 2) / (2 * hp["label_sigma"] ** 2), dim=-1)
            loss = -(soft * F.log_softmax(logits, dim=-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
            sched.step()
            running.append(loss.item())
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{total} loss {np.mean(running[-50:]):.4f} "
                      f"elapsed {time.time() - t0:.0f}s", flush=True)
            if step % check_every == 0 or step >= total:
                v = mean_r(predict(val, train_meas, "own", "own"), val, train_meas)
                log.append({"step": step, "train_loss": float(np.mean(running[-check_every:])), "val_r": v})
                print(log[-1], flush=True)
                if v > best:
                    best = v
                    best_state = {n: t.detach().clone() for n, t in adapter.state_dict().items()}
            if step >= total:
                break
    if best_state is not None:
        adapter.load_state_dict(best_state)
    else:  # never beat text only on validation: report the untrained (zero) adapter
        for p in adapter.parameters():
            nn.init.zeros_(p)

    arms = {
        "no_brain": predict(test, all_meas, "none", "none"),
        "text": predict(test, all_meas, "own", "none"),
        "text_other": predict(test, all_meas, "other", "none"),
        "text_tokens": predict(test, all_meas, "own", "own"),
        "text_tokens_other": predict(test, all_meas, "own", "other"),
    }
    return {"arms": {a: p.tolist() for a, p in arms.items()}, "log": log, "best_val_r": best,
            "val_r_text_only": start, "adapter_kept": best_state is not None,
            "minutes": (time.time() - t0) / 60, "fold": payload.get("fold")}
