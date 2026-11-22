"""
Brain adapter: train a small network that turns a person's task-activation
features into a few soft tokens for a frozen open-weights language model.

The model is asked, in plain text, to place the person in a tenth of the sample
on a described measure. It answers with one digit, read from its next-token
logits, so a prediction is a single forward pass.

Deploy:
    modal deploy experiments/hcp_validation/adapter_modal.py
Driven by experiments/hcp_validation/adapter.py.
"""

import modal

app = modal.App("hcp-validation-adapter")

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
    timeout=5 * 3600,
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
    deciles = np.array(payload["deciles"], dtype=np.int64)  # (n_subjects, n_measures)
    gender, age, measures = payload["gender"], payload["age"], payload["measures"]
    k = hp["n_tokens"]

    class Adapter(nn.Module):
        def __init__(self, d_in: int) -> None:
            super().__init__()
            self.drop_in = nn.Dropout(hp["input_dropout"])
            self.net = nn.Sequential(nn.Linear(d_in, hp["hidden"]), nn.GELU(), nn.Dropout(0.1),
                                     nn.Linear(hp["hidden"], k * d_model))
            nn.init.normal_(self.net[-1].weight, std=1e-3)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(self.drop_in(x)).view(-1, k, d_model) * emb_scale

    adapter = Adapter(brain.shape[1]).to(dev)

    # ── Prompt pieces, tokenized once per distinct text ───────────────────────
    cache: dict[str, torch.Tensor] = {}

    def ids(text: str) -> torch.Tensor:
        if text not in cache:
            cache[text] = torch.tensor(tok.encode(text, add_special_tokens=False), device=dev)
        return cache[text]

    def pieces(s: int, m: int, profile: str | None, with_brain: bool) -> tuple[torch.Tensor, torch.Tensor]:
        who = f"Participant: {'female' if gender[s] == 'F' else 'male'}, age band {age[s]}."
        if profile is not None:
            who += "\n" + profile
        scan = f"\nBrain scan: {BRAIN}" if with_brain else ""
        user = f"{who}{scan}\nMeasure: {measures[m]}\nWhich tenth of the sample (0 to 9)?"
        text = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        pre, _, post = text.partition(BRAIN) if with_brain else (text, "", "")
        return ids(pre), ids(post)

    def forward(items: list[tuple[int, int]], brain_rows: torch.Tensor | None,
                profiles: dict | None = None) -> torch.Tensor:
        """Logits over the ten digits for each (subject, measure). brain_rows aligns with items."""
        tokens = adapter(brain_rows).to(torch.bfloat16) if brain_rows is not None else None
        seqs = []
        for i, (s, m) in enumerate(items):
            pre, post = pieces(s, m, None if profiles is None else profiles[str(s)], tokens is not None)
            parts = [embed(pre)]
            if tokens is not None:
                parts += [tokens[i], embed(post)]
            seqs.append(torch.cat(parts))
        length = max(len(x) for x in seqs)
        x = torch.zeros(len(seqs), length, d_model, dtype=torch.bfloat16, device=dev)
        mask = torch.zeros(len(seqs), length, dtype=torch.long, device=dev)
        for i, sq in enumerate(seqs):  # left-pad so the answer position is last for every row
            x[i, length - len(sq):] = sq
            mask[i, length - len(sq):] = 1
        hidden = llm.model(inputs_embeds=x, attention_mask=mask).last_hidden_state[:, -1]
        return llm.lm_head(hidden)[:, digit_ids].float()

    grid = torch.arange(10, device=dev, dtype=torch.float32)

    def expected(logits: torch.Tensor) -> torch.Tensor:
        return (F.softmax(logits, dim=-1) * grid).sum(-1)

    @torch.no_grad()
    def predict(subjects: list[int], meas: list[int], mode: str, profiles: dict | None = None) -> np.ndarray:
        adapter.eval()
        out = np.full((len(subjects), len(measures)), np.nan, dtype=np.float32)
        items = [(i, s, m) for i, s in enumerate(subjects) for m in meas]
        source = {s: s for s in subjects}
        if mode == "shuffled":
            perm = rng.permutation(len(subjects))
            source = {s: subjects[perm[i]] for i, s in enumerate(subjects)}
        for b in range(0, len(items), hp["eval_batch"]):
            chunk = items[b:b + hp["eval_batch"]]
            rows = brain[[source[s] for _, s, _ in chunk]] if mode in ("brain", "shuffled") else None
            e = expected(forward([(s, m) for _, s, m in chunk], rows, profiles)).cpu().numpy()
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
    total = hp["epochs"] * (len(examples) // hp["batch"])
    if hp.get("max_steps"):
        total = min(total, hp["max_steps"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=max(total, 2), pct_start=0.1)

    log, best, best_state, step, t0 = [], -1.0, None, 0, time.time()
    base = mean_r(predict(val, train_meas, "none"), val, train_meas)
    log.append({"step": 0, "val_r_no_brain": base})
    print(log[-1], flush=True)
    done = False
    for epoch in range(hp["epochs"]):
        order = rng.permutation(len(examples))
        adapter.train()
        running = []
        for b in range(0, len(order) - hp["batch"] + 1, hp["batch"]):
            items = [examples[i] for i in order[b:b + hp["batch"]]]
            logits = forward(items, brain[[s for s, _ in items]])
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
            if step >= total:
                done = True
                break
        v = mean_r(predict(val, train_meas, "brain"), val, train_meas)
        log.append({"epoch": epoch + 1, "step": step, "train_loss": float(np.mean(running)), "val_r": v})
        print(log[-1], flush=True)
        if v > best:
            best, best_state = v, {n: t.detach().clone() for n, t in adapter.state_dict().items()}
        if done:
            break
    if best_state is not None:
        adapter.load_state_dict(best_state)

    arms = {
        "adapter": predict(test, all_meas, "brain"),
        "adapter_shuffled": predict(test, all_meas, "shuffled"),
        "no_brain": predict(test, all_meas, "none"),
    }
    if payload.get("text_profiles"):
        arms["text_profile"] = predict(test, all_meas, "none", payload["text_profiles"])
    return {"arms": {a: p.tolist() for a, p in arms.items()}, "log": log, "best_val_r": best,
            "minutes": (time.time() - t0) / 60}
