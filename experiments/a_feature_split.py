"""A 线实验: 文本特征空间 × 切分方式 的对照。

回答三个问题:
  1. BUG-05 修好之后, 原 docstring 声称的「词袋 + 二元特征」到底有没有用?
     四个特征空间: char(原实现) / char_bi(单字+双字) / binary / tfidf
  2. 按行随机切分 vs 按原文分组切分, 指标差多少?
     这是文本泄漏的直接量化 —— 121 篇原文摊在 900 行里, 按行切分等于背答案。
  3. 修完之后 logreg 的超参网格还能不能信?
     未归一化的字符计数上, lr/l2 网格给出的排序在复现时是乱的。

固定模型超参(只变特征与切分), 每个组合跑 3 个种子, 报 Macro-F1 与 Acc 的 mean±std。
结果落 experiments/runs/feature-split/<模式>-<切分>/。

用法:
  python experiments/a_feature_split.py
  python experiments/a_feature_split.py --seeds 7 --fast
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D              # noqa: E402
import supervised as SV       # noqa: E402
from experiments.runner import record  # noqa: E402

MODES = ["char", "char_bi", "binary", "tfidf"]
SPLITS = ["row", "group"]
MODEL_ORDER = ["logreg", "knn", "nb", "tree"]

# 固定超参: 取基线网格里各模型的最优或默认值, 目的是隔离特征与切分的影响
FIXED = [
    ("logreg", {"lr": 0.5, "l2": 0.01}),
    ("knn", {"k": 5}),
    ("nb", {}),
    ("tree", {"max_depth": 6}),
]


def metrics(y, p):
    acc = float((y == p).mean())
    f1s = []
    for c in sorted(set(y.tolist())):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return round(acc, 4), round(float(np.mean(f1s)), 4)


def _idx(texts, split, seed):
    if split == "row":
        return list(D.train_test_split(list(range(len(texts))), 0.25, seed=seed))
    tr, te = D.group_split(texts, 0.25, seed=seed)
    return list(tr), list(te)


def run_one(texts, mode, split, seeds):
    """一个 (特征, 切分) 组合, 跑完全部模型与种子。"""
    X, y, vocab, labels = D.build_text_matrix_v2(texts, mode=mode)
    rows = []
    for seed in seeds:
        tr, te = _idx(texts, split, seed)
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        for name, kw in FIXED:
            t0 = time.time()
            m = SV.MODELS[name](**kw).fit(Xtr, ytr)
            p = m.predict(Xte)
            acc, f1 = metrics(yte, p)
            rows.append({"mode": mode, "split": split, "seed": seed, "model": name,
                         "params": kw, "n_train": len(tr), "n_test": len(te),
                         "acc": acc, "macro_f1": f1, "sec": round(time.time() - t0, 2)})

    summary = {}
    for name, _ in FIXED:
        a = [r for r in rows if r["model"] == name]
        summary[name] = {
            "acc_mean": round(float(np.mean([r["acc"] for r in a])), 4),
            "acc_std": round(float(np.std([r["acc"] for r in a])), 4),
            "f1_mean": round(float(np.mean([r["macro_f1"] for r in a])), 4),
            "f1_std": round(float(np.std([r["macro_f1"] for r in a])), 4),
        }

    meta = {"n_features": int(X.shape[1]), "n_rows": int(X.shape[0]),
            "n_classes": len(labels), "labels": labels,
            "n_unique_texts": len(D.duplicate_groups(texts))}
    return rows, summary, meta


def run_agreement(texts, seeds):
    """同一模型、同一种子下, 不同特征空间给出的预测有多少条一模一样。

    若一致率接近 1.0, 说明换特征对结果毫无影响: 泄漏下模型在查表, 不是在学习。
    这是「为什么基线里几个模型指标完全相同」最直接的物证。
    """
    table = []
    for split in SPLITS:
        for model, kw in FIXED:
            pairs = {}
            for seed in seeds:
                tr, te = _idx(texts, split, seed)
                yte = None
                preds = {}
                for mode in MODES:
                    X, y, _, _ = D.build_text_matrix_v2(texts, mode=mode)
                    yte = y[te]
                    preds[mode] = SV.MODELS[model](**kw).fit(X[tr], y[tr]).predict(X[te])
                for other in MODES[1:]:
                    key = f"char_vs_{other}"
                    pairs.setdefault(key, []).append(float((preds["char"] == preds[other]).mean()))
                _ = yte
            for key, vals in pairs.items():
                table.append({"split": split, "model": model, "pair": key,
                              "agree_mean": round(float(np.mean(vals)), 4),
                              "agree_min": round(float(np.min(vals)), 4)})
    record(name="feature-split/agreement",
           params={"models": dict(FIXED), "seeds": seeds, "compare": "char vs 其余三种特征"},
           result={"table": table},
           seed=seeds[0],
           note="不同特征空间预测一致率, 支撑「泄漏下特征不影响结果」这一结论")
    return table


def run_logreg_stability(texts, seeds):
    """logreg 的 lr/l2 网格在「原始计数」与「行 L2 归一」两种特征下是否可信。

    背景: reports/supervised.md 里 logreg 那六行数字在本环境复现不出来,
    而 nb / knn / tree 逐位可复现。怀疑是全批量梯度下降在未归一化特征上
    数值敏感 —— 这里直接把 lr × l2 网格在两种特征下各跑一遍对照。
    """
    X, y, _, _ = D.build_text_matrix_v2(texts, mode="char")
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    table = []
    for tag, A in [("raw", X), ("l2row", Xn)]:
        for lr in (0.05, 0.2, 0.5):
            for l2 in (0.001, 0.01, 0.1):
                accs, f1s = [], []
                for seed in seeds:
                    tr, te = _idx(texts, "row", seed)
                    m = SV.LogisticRegression(lr=lr, l2=l2).fit(A[tr], y[tr])
                    acc, f1 = metrics(y[te], m.predict(A[te]))
                    accs.append(acc)
                    f1s.append(f1)
                table.append({
                    "norm": tag, "lr": lr, "l2": l2,
                    "acc_mean": round(float(np.mean(accs)), 4),
                    "acc_std": round(float(np.std(accs)), 4),
                    "f1_mean": round(float(np.mean(f1s)), 4),
                    "f1_std": round(float(np.std(f1s)), 4),
                })
    record(name="feature-split/logreg-stability",
           params={"grid": {"lr": [0.05, 0.2, 0.5], "l2": [0.001, 0.01, 0.1]},
                   "norm": ["raw", "l2row"], "split": "row", "seeds": seeds},
           result={"table": table},
           seed=seeds[0],
           note="logreg 超参网格在未归一化字符计数上数值不稳定, 支撑报告「可复现性」一节")
    return table


def _matrix(summary_by_mode, key="f1_mean", std_key="f1_std"):
    lines = ["| 模型 | " + " | ".join(MODES) + " |", "|---" * (len(MODES) + 1) + "|"]
    for model in MODEL_ORDER:
        cells = []
        for m in MODES:
            s = summary_by_mode.get(m, {}).get(model)
            cells.append(f"{s[key]:.4f} ± {s[std_key]:.4f}" if s else "—")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="7,17,27")
    ap.add_argument("--fast", action="store_true", help="只跑一个种子, 调试用")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.fast:
        seeds = seeds[:1]

    texts = D.load_all(os.path.join(ROOT, "data"))["texts"]
    summaries, metas = {}, {}

    for mode in MODES:
        summaries[mode] = {}
        for split in SPLITS:
            rows, summary, meta = run_one(texts, mode, split, seeds)
            summaries[mode][split] = summary
            metas[(mode, split)] = meta
            record(
                name=f"feature-split/{mode}-{split}",
                params={"mode": mode, "split": split, "models": dict(FIXED), "seeds": seeds},
                result={"summary": summary, **meta},
                seed=seeds[0],
                note=f"{mode} 特征 + {split} 切分, 支撑报告「特征与切分」一节",
            )

    stab = run_logreg_stability(texts, seeds)
    agr = run_agreement(texts, seeds)

    md = ["# 特征空间 × 切分方式 对照", "",
          f"- 种子: {seeds}",
          f"- 文本: 900 行 / {metas[(MODES[0], 'row')]['n_unique_texts']} 篇不同原文",
          f"- 类目: {metas[(MODES[0], 'row')]['labels']}",
          f"- 模型超参固定: {dict(FIXED)}", "",
          "## 一、按行随机切分（基线口径，测试集 25%，含文本泄漏）", ""]
    md += _matrix({m: summaries[m]["row"] for m in MODES})
    md += ["", "## 二、按原文分组切分（同一原文只落一侧，无泄漏）", ""]
    md += _matrix({m: summaries[m]["group"] for m in MODES})
    md += ["", "## 三、logreg 超参网格的数值稳定性（按行切分）", "",
           "| 特征处理 | lr | l2 | Acc 均值±标准差 | Macro-F1 均值±标准差 |",
           "|---|---|---|---|---|"]
    md += [f"| {r['norm']} | {r['lr']} | {r['l2']} | {r['acc_mean']} ± {r['acc_std']} | "
           f"{r['f1_mean']} ± {r['f1_std']} |" for r in stab]
    md += ["", "## 四、各组合的特征维度", "",
           "| 特征 | 维度 |", "|---|---|"] + \
          [f"| {m} | {metas[(m, 'row')]['n_features']} |" for m in MODES]
    md += ["", "## 五、换特征后预测是否变化（与 char 逐条比对）", "",
           "| 切分 | 模型 | char vs binary | char vs tfidf | char vs char_bi |",
           "|---|---|---|---|---|"]
    for split in SPLITS:
        for model in MODEL_ORDER:
            cells = []
            for pair in ("char_vs_binary", "char_vs_tfidf", "char_vs_char_bi"):
                hit = [r for r in agr if r["split"] == split and r["model"] == model and r["pair"] == pair]
                cells.append(f"{hit[0]['agree_mean']:.4f}" if hit else "—")
            md.append(f"| {split} | {model} | " + " | ".join(cells) + " |")

    out = os.path.join(ROOT, "experiments", "runs", "feature-split", "summary.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("\n".join(md))
    print(f"\n[summary] {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()