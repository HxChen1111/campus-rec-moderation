"""基线复现核对: 把 reports/supervised.json 里每一行配置逐个重跑一遍。

用途有两个:
  1. 报告 3.2 节那张「报告值 vs 本机复现」表, 每个数字都能由这个脚本重出;
  2. 答辩现场抽「逻辑回归为什么复现不出」时, 直接跑这一个命令就够。

复现口径与 reports/ 相同: ml/data.py 的 build_text_matrix(字符计数, 未归一化)、
train_test_split 按行切分 25%、seed=7、epochs=400。

用法:
  python3 experiments/a_baseline_repro.py
  python3 experiments/a_baseline_repro.py --json   # 只看汇总
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D                          # noqa: E402
import supervised as SV                   # noqa: E402
import train as T                         # noqa: E402
from experiments.runner import record      # noqa: E402

REPORT = os.path.join(ROOT, "reports", "supervised.json")


def build_kwargs(row):
    """把 reports 里一行配置翻译成构造参数。"""
    name = row["model"]
    if name == "logreg":
        return name, {"lr": row["lr"], "l2": row["l2"]}
    if name == "knn":
        return name, {"k": row["k"]}
    if name == "tree":
        return name, {"max_depth": row["max_depth"]}
    return name, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="只打印汇总行")
    args = ap.parse_args()

    with open(REPORT, encoding="utf-8") as f:
        rows = json.load(f)["results"]

    d = D.load_all("data")
    X, y, vocab, labels = D.build_text_matrix(d["texts"])
    tr, te = D.train_test_split(list(range(len(y))), 0.25, seed=7)

    out = []
    for row in rows:
        name, kw = build_kwargs(row)
        model = SV.MODELS[name](**kw).fit(X[tr], y[tr])
        got = T.metrics(y[te], model.predict(X[te]))
        diff = round(got["accuracy"] - row["accuracy"], 4)
        out.append({
            "model": name, "params": kw,
            "report_acc": row["accuracy"], "report_f1": row["macro_f1"],
            "ours_acc": got["accuracy"], "ours_f1": got["macro_f1"],
            "acc_diff": diff,
            "match": abs(got["accuracy"] - row["accuracy"]) < 1e-9,
        })
        if not args.json:
            flag = "✅" if out[-1]["match"] else "❌"
            print(f"{flag} {name:7s} {str(kw):28s} 报告 {row['accuracy']:.4f}/"
                  f"{row['macro_f1']:.4f}  实测 {got['accuracy']:.4f}/"
                  f"{got['macro_f1']:.4f}  差 {diff:+.4f}")

    ok = sum(1 for r in out if r["match"])
    bad = [r for r in out if not r["match"]]
    print(f"\n逐位一致 {ok}/{len(out)} 行；不一致 {len(bad)} 行："
          + ", ".join(f"{r['model']}{r['params']}" for r in bad))
    logreg = [r for r in out if r["model"] == "logreg"]
    if logreg:
        best_rep = max(logreg, key=lambda r: r["report_acc"])
        best_our = max(logreg, key=lambda r: r["ours_acc"])
        print("报告最优配置:", best_rep["params"], best_rep["report_acc"],
              "→ 实测", best_rep["ours_acc"])
        print("实测最优配置:", best_our["params"], best_our["ours_acc"],
              "（报告给的是", best_our["report_acc"], "）")

    record(name="supervised/baseline-repro",
           params={"split": "row", "test_ratio": 0.25, "seed": 7,
                   "feature": "char(raw count)", "epochs": 400},
           result={"rows": out,
                   "n_match": ok, "n_total": len(out)},
           seed=7,
           note="逐行重跑 reports/supervised.json 的配置, 支撑报告 3.2 节的复现表")


if __name__ == "__main__":
    main()