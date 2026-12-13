"""Run one prompting experiment on the validation split or the test set.

CLI examples:
  python -m hw4math.run --model mamay --strategy cot --split val
  python -m hw4math.run --model mamay --strategy pot --split val --n 5 --temperature 0.7
  python -m hw4math.run --model mamay --strategy cot --split test      # -> submissions/*.csv
  python -m hw4math.run --backend dummy --strategy cot --split val     # CPU smoke test
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .answers import extract_answer, fix_format, is_canonical, majority_vote
from .data import get_split, load_all
from .prompts import MAX_TOKENS, STRATEGIES
from .tools import pot_answers

ROOT = Path(__file__).resolve().parent.parent


def predict(backend, df, strategy, pool=None, n=1, temperature=0.0, k=3,
            use_skill=True, format_fix=True, max_tokens=None, cache=None):
    build = STRATEGIES[strategy]
    chats = [build(row, pool=pool, k=k, use_skill=use_skill) for _, row in df.iterrows()]
    outs = backend.generate(chats, n=n, temperature=temperature,
                            max_tokens=max_tokens or MAX_TOKENS[strategy], cache=cache)
    flat = [o for sample in outs for o in sample]
    parsed = pot_answers(flat) if strategy == "pot" else [extract_answer(o) for o in flat]
    res = df[["id", "skill", "statement"]].copy()
    res["outputs"] = outs
    raw_preds, preds = [], []
    for i, (_, row) in enumerate(df.iterrows()):
        samples = parsed[i * n:(i + 1) * n]
        raw = majority_vote(samples)
        fixed = majority_vote([fix_format(p, row["statement"]) for p in samples])
        raw_preds.append(raw)
        preds.append(fixed if format_fix else raw)
    res["pred_raw"] = raw_preds
    res["pred"] = preds
    return res


def score(res: pd.DataFrame, gold: pd.DataFrame) -> dict:
    r = res.merge(gold[["id", "answer", "typical_errors"]], on="id")
    r["correct"] = r["pred"] == r["answer"]
    r["correct_raw"] = r["pred_raw"] == r["answer"]
    errs = r[~r["correct"]]

    def is_typical(row):
        try:
            return row["pred"] in {e["value"] for e in json.loads(row["typical_errors"] or "[]")}
        except json.JSONDecodeError:
            return False

    typical = errs.apply(is_typical, axis=1).sum() if len(errs) else 0
    return {
        "acc": r["correct"].mean(),
        "acc_no_format_fix": r["correct_raw"].mean(),
        "no_answer": r["pred"].isna().mean(),
        "errors_matching_typical_errors": typical / max(1, len(errs)),
        "per_skill": r.groupby("skill")["correct"].mean().sort_values(),
        "rows": r,
    }


def save_submission(res: pd.DataFrame, sample: pd.DataFrame, path: Path) -> pd.DataFrame:
    sub = sample[["id"]].merge(res[["id", "pred"]], on="id", how="left")
    sub["answer"] = sub["pred"].where(sub["pred"].notna(), "0")
    bad = ~sub["answer"].map(is_canonical)
    sub.loc[bad, "answer"] = "0"
    assert len(sub) == len(sample) and sub["id"].tolist() == sample["id"].tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    sub[["id", "answer"]].to_csv(path, index=False)
    print(f"Saved {path} ({len(sub)} rows, {int(res['pred'].isna().sum())} without an answer -> 0)")
    return sub


def run_experiment(backend, model_name, strategy, split="val", n=1, temperature=0.0, k=3,
                   use_skill=True, format_fix=True, limit=None, data_dir=None, tag="", skills=None):
    train, test, sample = load_all(data_dir)
    train_part, val = get_split(train)
    # "trainpart" = the 1220 train rows outside validation: used only to make fine-tuning data
    df = {"val": val, "test": test, "trainpart": train_part}[split]
    if skills:
        df = df[df["skill"].isin(skills)].reset_index(drop=True)
    if limit:
        df = df.head(limit)
    name = f"{model_name.split('/')[-1]}_{strategy}_n{n}{tag}_{split}"
    t0 = time.time()
    res = predict(backend, df, strategy, pool=train_part, n=n, temperature=temperature,
                  k=k, use_skill=use_skill, format_fix=format_fix,
                  cache=ROOT / "runs" / "cache" / f"{name}.jsonl")
    secs = time.time() - t0
    (ROOT / "runs").mkdir(exist_ok=True)
    res.to_json(ROOT / "runs" / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
    if split == "test":
        save_submission(res, sample, ROOT / "submissions" / f"{name}.csv")
        return {"name": name, "res": res}
    s = score(res, train)
    print(f"{name}: acc={s['acc']:.3f} (without format fix {s['acc_no_format_fix']:.3f}), "
          f"no answer={s['no_answer']:.3f}, {secs:.0f}s")
    row = {"name": name, "model": model_name, "strategy": strategy, "n": n, "temperature": temperature,
           "use_skill": use_skill, "n_rows": len(df), "acc": round(s["acc"], 4),
           "acc_no_format_fix": round(s["acc_no_format_fix"], 4), "no_answer": round(s["no_answer"], 4),
           "typical_err_share": round(s["errors_matching_typical_errors"], 4), "seconds": round(secs)}
    log = ROOT / "runs" / "results.csv"
    pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
    s["per_skill"].rename(name).to_csv(ROOT / "runs" / f"{name}_per_skill.csv")
    s["name"] = name
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm", "dummy"])
    ap.add_argument("--model", default="mamay", help="gemma | mamay | HF id | local path")
    ap.add_argument("--adapter", default=None, help="LoRA adapter path (after fine-tuning)")
    ap.add_argument("--strategy", default="cot", choices=list(STRATEGIES))
    ap.add_argument("--split", default="val", choices=["val", "test", "trainpart"])
    ap.add_argument("--tag", default="", help="suffix for run names, e.g. _lora")
    ap.add_argument("--skills", default=None, help="comma-separated skill codes to restrict to")
    ap.add_argument("--n", type=int, default=1, help=">1 = self-consistency (majority vote)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--k", type=int, default=3, help="few-shot demos")
    ap.add_argument("--no_skill", action="store_true", help="do not show the skill title in the prompt")
    ap.add_argument("--no_format_fix", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--data_dir", default=None)
    a = ap.parse_args()
    if a.n > 1 and a.temperature == 0:
        a.temperature = 0.7
    from .backends import hf_login, load_backend
    if a.backend != "dummy":
        hf_login()
    be = load_backend(a.backend, a.model, dtype=a.dtype, batch_size=a.batch_size, adapter=a.adapter)
    run_experiment(be, a.model, a.strategy, a.split, n=a.n, temperature=a.temperature, k=a.k,
                   use_skill=not a.no_skill, format_fix=not a.no_format_fix, limit=a.limit,
                   data_dir=a.data_dir, tag=a.tag, skills=a.skills.split(",") if a.skills else None)


if __name__ == "__main__":
    main()
