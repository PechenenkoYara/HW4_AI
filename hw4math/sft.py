"""Fine-tuning data + LoRA SFT (self-distillation / rejection sampling).

Data: MamayLM's own CoT and PoT solutions for the 1220 train rows OUTSIDE the validation split,
kept only if the final answer equals the gold answer (for PoT: the executed code's answer).
Each kept solution becomes one chat (the same prompt we use at inference -> the model's solution).
No validation or test rows are used.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .combine import code_answers
from .prompts import STRATEGIES

ROOT = Path(__file__).resolve().parent.parent


def find_run(name: str) -> Path:
    """runs/<name>.jsonl here, or in an attached Kaggle input (previous notebook's Output)."""
    local = ROOT / "runs" / f"{name}.jsonl"
    if local.exists():
        return local
    if Path("/kaggle/input").exists():
        hits = sorted(Path("/kaggle/input").rglob(f"runs/{name}.jsonl"))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name}.jsonl not found in runs/ or /kaggle/input")


def build_sft_dataset(train: pd.DataFrame, model="mamay", split="trainpart",
                      out=ROOT / "runs" / "sft_data.jsonl") -> pd.DataFrame:
    gold = train.set_index("id")
    rows = []
    for strategy in ["cot", "pot"]:
        run = pd.read_json(find_run(f"{model}_{strategy}_n1_{split}"), lines=True, dtype=False)
        assert not run["id"].isin(pd.read_csv(ROOT / "splits" / "val_ids.csv", dtype=str)["id"]).any(), \
            "validation rows found in fine-tuning data"
        pred = code_answers(run) if strategy == "pot" else run["pred"]
        for (_, r), p in zip(run.iterrows(), pred):
            g = gold.loc[r["id"]]
            text = r["outputs"][0]
            ok = p is not None and p == g["answer"]
            if strategy == "cot":
                ok = ok and "Відповідь" in text  # drop truncated generations
            if ok:
                chat = STRATEGIES[strategy](g.to_dict() | {"id": r["id"]}, pool=None)
                chat.append({"role": "assistant", "content": text})
                rows.append({"id": r["id"], "skill": g["skill"], "strategy": strategy, "messages": chat})
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(out, orient="records", lines=True, force_ascii=False)
    print(f"{len(df)} SFT examples from {df['id'].nunique()} problems -> {out}")
    print(df.groupby("strategy").size().to_string())
    return df


MODEL_CARD = """---
base_model: {base}
library_name: peft
language: [uk]
tags: [lora, unsloth, math, ukrainian, gemma3]
---
# {repo}

LoRA adapter for **{base}** that solves grade-5 math word problems in Ukrainian
(UCU AI 2026, HW4: Ukrainian School Math with Small LLMs).

## Training data
Self-distillation (rejection sampling): the base model generated solutions for the {n_problems} train problems
outside our fixed validation split (two prompt styles: step-by-step reasoning (CoT) and a Python program
whose result we execute (PoT)). A solution was kept only if its final answer equals the reference answer.
{n_examples} examples in total ({by_strategy}). No validation or test problems were used.

## Training setup
Unsloth + TRL SFT, 4-bit base, LoRA r={r}, alpha={alpha}, dropout=0, attention+MLP projections,
lr={lr}, {epochs} epoch(s), effective batch size {bs}, max length {max_len}, loss on responses only.
Hardware: Kaggle T4.

## Validation accuracy (fixed 306-problem split from train.csv)
{val_table}

## Usage
Prompts are in the project repository (`hw4math/prompts.py`); the answer is the number after «Відповідь:»
(CoT) or the `answer` variable of the generated program (PoT).
"""


def write_model_card(path, base, repo, sft_df, cfg, val_table: str):
    by = ", ".join(f"{k}: {v}" for k, v in sft_df.groupby("strategy").size().items())
    text = MODEL_CARD.format(base=base, repo=repo, n_problems=sft_df["id"].nunique(),
                             n_examples=len(sft_df), by_strategy=by, val_table=val_table, **cfg)
    Path(path, "README.md").write_text(text, encoding="utf-8")
    return text
