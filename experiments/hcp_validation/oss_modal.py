"""
Open-weights model inference on Modal, for replication outside one vendor.

Deploy once:
    modal deploy experiments/hcp_validation/oss_modal.py

Then any experiment script accepts an open-weights alias as --model, e.g.
    python -m experiments.hcp_validation.llm_arms --model qwen2.5-32b --arms demo neo shuffled

Containers shut down two minutes after the last request, so idle cost is zero.
"""

import modal

app = modal.App("hcp-validation-oss")

weights = modal.Volume.from_name("hcp-validation-oss-weights", create_if_missing=True)
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/weights/hf"})
)


@app.cls(
    gpu="A100-80GB",
    image=image,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/weights": weights},
    timeout=3600,
    scaledown_window=120,
    max_containers=1,
)
class Generator:
    model: str = modal.parameter()

    @modal.enter()
    def load(self) -> None:
        from vllm import LLM

        self.llm = LLM(model=self.model, max_model_len=12_000, gpu_memory_utilization=0.92)
        weights.commit()

    @modal.method()
    def generate(self, conversations: list[list[dict]], max_tokens: int = 1024) -> list[str]:
        """Greedy decoding for a batch of chat conversations."""
        from vllm import SamplingParams

        outputs = self.llm.chat(conversations, SamplingParams(temperature=0.0, max_tokens=max_tokens))
        return [o.outputs[0].text for o in outputs]


@app.cls(
    gpu="A100-80GB:2",
    image=image,
    secrets=[modal.Secret.from_name("huggingface-llama33")],
    volumes={"/weights": weights},
    timeout=3600,
    scaledown_window=120,
    max_containers=1,
)
class GeneratorLarge:
    """Two-GPU variant for 70B-class models, using the token that has access to them."""

    model: str = modal.parameter()

    @modal.enter()
    def load(self) -> None:
        from vllm import LLM

        self.llm = LLM(model=self.model, max_model_len=6_000, gpu_memory_utilization=0.95,
                       tensor_parallel_size=2)
        weights.commit()

    @modal.method()
    def generate(self, conversations: list[list[dict]], max_tokens: int = 1024) -> list[str]:
        from vllm import SamplingParams

        outputs = self.llm.chat(conversations, SamplingParams(temperature=0.0, max_tokens=max_tokens))
        return [o.outputs[0].text for o in outputs]
