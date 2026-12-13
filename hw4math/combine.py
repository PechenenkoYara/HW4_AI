"""Per-skill routing between two strategies of the SAME model: CoT (text reasoning) and PoT
(the model writes Python, we execute it).

On validation the two are complementary: PoT is exact on arithmetic (column addition/subtraction,
long division, GCD/LCM, decimals) but misreads some word problems; CoT is the opposite.
For each skill we pick the strategy with the higher validation accuracy. Only validation
data (from train.csv) is used to choose; every answer still comes from the model.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .answers import fix_format
from .tools import extract_code, run_code

ROOT = Path(__file__).resolve().parent.parent


def load_run(name: str) -> pd.DataFrame:
    return pd.read_json(ROOT / "runs" / f"{name}.jsonl", lines=True, dtype=False)


def code_answers(pot: pd.DataFrame) -> pd.Series:
    """Answer from executing the model's code; None if there is no code or it crashed
    (no fallback to picking a number from the explanation text)."""
    out = []
    for outputs, statement in zip(pot["outputs"], pot["statement"]):
        code = extract_code(outputs[0])
        res = run_code(code) if code else None
        out.append(fix_format(res, statement) if isinstance(res, str) else None)
    return pd.Series(out, index=pot.index, dtype=object)


def _merge(cot, pot):
    m = cot[["id", "skill", "statement", "pred"]].rename(columns={"pred": "cot"})
    p = pot[["id"]].copy()
    p["code"] = code_answers(pot).values
    return m.merge(p, on="id", how="left")


def _pick(m, pot_skills):
    use_pot = m["skill"].isin(pot_skills) & m["code"].notna()
    return m["code"].where(use_pot, m["cot"])


def learn_routing(cot_val, pot_val, gold) -> tuple[set, pd.DataFrame]:
    m = _merge(cot_val, pot_val).merge(gold[["id", "answer"]], on="id")
    m["cot_ok"] = m["cot"] == m["answer"]
    m["pot_ok"] = m["code"].where(m["code"].notna(), m["cot"]) == m["answer"]
    table = m.groupby("skill")[["cot_ok", "pot_ok"]].mean()
    pot_skills = set(table.index[table["pot_ok"] > table["cot_ok"]])
    # honest estimate: each validation row is routed by a rule learned WITHOUT that row
    loo = []
    for i, row in m.iterrows():
        g = m[(m["skill"] == row["skill"]) & (m.index != i)]
        use = g["pot_ok"].mean() > g["cot_ok"].mean() and pd.notna(row["code"])
        loo.append((row["code"] if use else row["cot"]) == row["answer"])
    stats = {
        "cot": m["cot_ok"].mean(),
        "pot_code_else_cot": m["pot_ok"].mean(),
        "routed_in_sample": (_pick(m, pot_skills) == m["answer"]).mean(),
        "routed_leave_one_out": sum(loo) / len(loo),
    }
    print({k: round(v, 4) for k, v in stats.items()})
    print("skills -> PoT:", sorted(pot_skills))
    return pot_skills, table


def route_and_submit(model="mamay", gold=None, sample=None, out="submission.csv"):
    from .data import get_split, load_all
    from .run import save_submission
    train, _, sample_df = load_all()
    gold = train if gold is None else gold
    pot_skills, table = learn_routing(load_run(f"{model}_cot_n1_val"), load_run(f"{model}_pot_n1_val"), gold)
    table.round(3).to_csv(ROOT / "runs" / f"{model}_routing_table.csv")
    cot_t = load_run(f"{model}_cot_n1_test")
    pot_t = load_run(f"{model}_pot_n1_test")
    m = _merge(cot_t, pot_t)
    res = m[["id"]].copy()
    res["pred"] = _pick(m, pot_skills)
    n_pot = int((m["skill"].isin(pot_skills) & m["code"].notna()).sum())
    print(f"test: {n_pot} answers from PoT, {len(m) - n_pot} from CoT")
    save_submission(res, sample_df if sample is None else sample, ROOT / "submissions" / f"{model}_routed_test.csv")
    import shutil
    shutil.copy(ROOT / "submissions" / f"{model}_routed_test.csv", ROOT / out)
    print("submission.csv <- routed CoT/PoT")
    return pot_skills
