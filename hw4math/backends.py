"""Generation backends. All expose: generate(chats, n, temperature, max_tokens) -> list[list[str]].

* hf    - transformers, works on Kaggle T4 (default; fp32 on 2xT4 is the safe choice for Gemma 3)
* vllm  - much faster IF it works on your GPU; Gemma 3 + T4 + fp16 is known to give empty outputs
* dummy - no model, for testing the pipeline on CPU
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}


def resolve_model(name: str) -> str:
    return MODELS.get(name, name)  # short alias, HF id or local path (e.g. merged LoRA)


# ---- generation cache: lets an interrupted run continue where it stopped -------------
def cache_key(text, n, temperature, max_tokens) -> str:
    return hashlib.sha1(f"{text}|{n}|{temperature}|{max_tokens}".encode()).hexdigest()


def load_cache(path) -> dict:
    """Reads runs/cache/<name>.jsonl, plus the same file from any attached Kaggle input
    (e.g. the output of a previous notebook version added via Add Input)."""
    path = Path(path)
    files = [path]
    if Path("/kaggle/input").exists():
        files += sorted(Path("/kaggle/input").rglob(f"cache/{path.name}"))
    data = {}
    for f in files:
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    data[rec["key"]] = rec["out"]
                except (json.JSONDecodeError, KeyError):
                    pass  # a line cut off by a crash
    return data


def append_cache(path, items):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for k, o in items:
            f.write(json.dumps({"key": k, "out": o}, ensure_ascii=False) + "\n")


class HFBackend:
    def __init__(self, model: str, dtype: str = "float32", batch_size: int = 16, adapter: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        path = resolve_model(model)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        kw = dict(torch_dtype=torch_dtype, device_map="auto", attn_implementation="eager")
        n_gpu = torch.cuda.device_count()
        if n_gpu > 1:
            # leave room on GPU 0 for activations/KV cache; by default "auto" fills it almost completely
            total = [torch.cuda.get_device_properties(i).total_memory / 2**30 for i in range(n_gpu)]
            kw["max_memory"] = {i: f"{int(t * (0.55 if i == 0 else 0.85))}GiB" for i, t in enumerate(total)}
        try:
            self.model = AutoModelForCausalLM.from_pretrained(path, **kw)
        except (ValueError, KeyError):
            from transformers import Gemma3ForConditionalGeneration
            self.model = Gemma3ForConditionalGeneration.from_pretrained(path, **kw)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
            n_lora = sum(1 for n, _ in self.model.named_parameters() if "lora_A" in n)
            assert n_lora > 0, "LoRA adapter did not attach to any layer"
            print(f"LoRA adapter loaded into {n_lora} modules")
        self.model.eval()
        self.batch_size = batch_size
        eot = self.tok.convert_tokens_to_ids("<end_of_turn>")
        self.eos = [i for i in {self.tok.eos_token_id, eot} if i is not None]

    def _render(self, chat):
        return self.tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    def _gen_batch(self, batch_texts, n, temperature, max_tokens, top_p):
        """Generate for a list of prompts; on CUDA OOM free memory, split the batch in half and retry.
        The retry happens OUTSIDE the except block: inside it Python keeps the exception and the
        frames that hold the activations alive, so no memory would be freed."""
        import gc
        torch = self.torch
        enc = res = None
        try:
            enc = self.tok(batch_texts, return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            gen_kw = dict(max_new_tokens=max_tokens, eos_token_id=self.eos,
                          pad_token_id=self.tok.pad_token_id, num_return_sequences=n)
            if temperature > 0:
                gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p)
            else:
                gen_kw.update(do_sample=False, top_p=None, top_k=None)
            with torch.inference_mode():
                res = self.model.generate(**enc, **gen_kw)
            dec = self.tok.batch_decode(res[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            return [[s.strip() for s in dec[j * n:(j + 1) * n]] for j in range(len(batch_texts))]
        except torch.cuda.OutOfMemoryError:
            if len(batch_texts) == 1:
                raise
        enc = res = None
        gc.collect()
        torch.cuda.empty_cache()
        half = len(batch_texts) // 2
        print(f"\n  OOM on batch of {len(batch_texts)}, splitting", flush=True)
        return (self._gen_batch(batch_texts[:half], n, temperature, max_tokens, top_p)
                + self._gen_batch(batch_texts[half:], n, temperature, max_tokens, top_p))

    def generate(self, chats, n=1, temperature=0.0, max_tokens=512, top_p=0.95, seed=0, cache=None):
        torch = self.torch
        texts = [self._render(c) for c in chats]
        keys = [cache_key(t, n, temperature, max_tokens) for t in texts]
        cached = load_cache(cache) if cache else {}
        out: list[list[str]] = [cached.get(k) for k in keys]
        todo = [i for i in range(len(texts)) if out[i] is None]
        if cache and len(todo) < len(texts):
            print(f"  resumed {len(texts) - len(todo)}/{len(texts)} from cache")
        todo.sort(key=lambda i: len(texts[i]))  # similar lengths together -> less padding
        bs = max(1, self.batch_size // n)
        torch.manual_seed(seed)
        t0 = time.time()
        for b in range(0, len(todo), bs):
            idx = todo[b:b + bs]
            res = self._gen_batch([texts[i] for i in idx], n, temperature, max_tokens, top_p)
            for i, r in zip(idx, res):
                out[i] = r
            if cache:
                append_cache(cache, [(keys[i], out[i]) for i in idx])
            done = min(b + bs, len(todo))
            print(f"\r  {done}/{len(todo)} prompts, {time.time() - t0:.0f}s", end="", flush=True)
        print()
        return out


class VLLMBackend:
    def __init__(self, model: str, dtype: str = "float32", tp: int | None = None,
                 max_model_len: int = 4096, adapter: str | None = None):
        import torch
        from vllm import LLM

        tp = tp or torch.cuda.device_count()
        self.adapter = adapter
        self.llm = LLM(model=resolve_model(model), dtype=dtype, tensor_parallel_size=tp,
                       max_model_len=max_model_len, gpu_memory_utilization=0.90,
                       limit_mm_per_prompt={"image": 0}, enable_lora=bool(adapter), seed=0)

    def generate(self, chats, n=1, temperature=0.0, max_tokens=512, top_p=0.95, seed=0, cache=None):
        from vllm import SamplingParams
        sp = SamplingParams(n=n, temperature=temperature, top_p=top_p if temperature > 0 else 1.0,
                            max_tokens=max_tokens, seed=seed)
        kw = {}
        if self.adapter:
            from vllm.lora.request import LoRARequest
            kw["lora_request"] = LoRARequest("adapter", 1, self.adapter)
        res = self.llm.chat(chats, sp, use_tqdm=True, **kw)
        return [[o.text.strip() for o in r.outputs] for r in res]


class DummyBackend:
    """Returns canned answers - only to test parsing / scoring / submission on CPU."""

    def generate(self, chats, n=1, temperature=0.0, max_tokens=512, cache=None, **_):
        cached = load_cache(cache) if cache else {}
        keys = [cache_key(json.dumps(c, ensure_ascii=False), n, temperature, max_tokens) for c in chats]
        outs = []
        for k, c in zip(keys, chats):
            if k in cached:
                outs.append(cached[k])
                continue
            last = c[-1]["content"]
            if "```python" in last or "Python" in last:
                outs.append(["Додаємо.\n```python\nanswer = 2 + 2\n```"] * n)
            else:
                outs.append(["Крок 1: 2 + 2 = 4.\nВідповідь: 4"] * n)
            self.calls = getattr(self, "calls", 0) + 1
        if cache:
            append_cache(cache, [(k, o) for k, o in zip(keys, outs) if k not in cached])
        return outs


def load_backend(name: str, model: str = "mamay", **kw):
    if name == "hf":
        return HFBackend(model, **{k: v for k, v in kw.items() if k in ("dtype", "batch_size", "adapter")})
    if name == "vllm":
        return VLLMBackend(model, **{k: v for k, v in kw.items() if k in ("dtype", "tp", "adapter")})
    if name == "dummy":
        return DummyBackend()
    raise ValueError(name)


def hf_login():
    """Kaggle: add a secret HF_TOKEN (Add-ons -> Secrets). Gemma requires accepting its license on HF."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            token = None
    if token:
        from huggingface_hub import login
        login(token=token)
        print("Logged in to Hugging Face")
    else:
        print("No HF_TOKEN found - gated models (Gemma) will fail to download")
