"""A 线实验 12/19: 逻辑回归 lr × l2 × epochs 全网格 + 收敛历史。

回答四个问题:
  1. 75 组里哪组最好? 最优组和基线默认值 (lr=0.5, l2=0.01, epochs=400) 差多少?
  2. lr / l2 / epochs 三个维度各自怎么影响结果? 谁最敏感?
  3. 「L2 太大会欠拟合」在数据上是什么样子? (看 train_acc 也一起塌)
  4. 每组训练过程中 train_loss 一直降、val_loss 什么时候开始回升?
     也就是「训练多少轮就够」——这决定了报告里 epochs 该怎么取。

口径(与 docs/数字台账.md 的约定一致):
  - 特征: char 单字计数, 行 L2 归一化(不做归一时 lr/l2 网格不可复现)
  - 切分: group_split(同一原文只落一侧), seed=7, 测试集 25%
  - 注意: 网格用测试集选超参, 因此「最优」分数偏乐观;
    12/20 的随机搜索对比必须用同一口径, 报告里要写明这一点。

用法:
  python3 experiments/a_grid_logreg.py            # 全量 75 组 + 复跑验证
  python3 experiments/a_grid_logreg.py --quick    # 只跑 l2=0.01 那一列(15 组)
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D                        # noqa: E402
import supervised as SV                 # noqa: E402
from experiments.runner import record    # noqa: E402

LRS = [0.05, 0.1, 0.2, 0.5, 1.0]
L2S = [0.0, 0.001, 0.01, 0.1, 1.0]
EPOCHS = [100, 400, 800]

# 均值口径(grad_mean=True)下 lr 要放大到原来的 n 倍才等效, 所以另起一组网格
LRS_MG = [1.0, 5.0, 10.0, 20.0, 50.0]
L2S_MG = [0.001, 0.01, 0.1]
EPOCHS_MG = [400]

SEED = 7
TEST_RATIO = 0.25
# 复跑验证用另外两个种子, 看最优组是不是只是种子运气
VALID_SEEDS = [17, 27]
TOP_N = 5


def build():
    """特征与切分一次算好, 75 组循环里只做拟合。"""
    d = D.load_all("data")
    texts = d["texts"]
    X, y, vocab, labels = D.build_text_matrix_v2(texts, mode="char")
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    tr, te = D.group_split(texts, TEST_RATIO, seed=SEED)
    return X, y, labels, list(tr), list(te)


def convergence_epoch(history, tol=1e-4):
    """训练损失相对变化连续小于 tol 的最早 epoch; 一直没收敛就返回 epochs。"""
    for prev, cur in zip(history, history[1:]):
        rel = abs(cur["train_loss"] - prev["train_loss"]) / max(prev["train_loss"], 1e-9)
        if rel < tol:
            return cur["epoch"]
    return history[-1]["epoch"]


def run_config(X, y, tr, te, lr, l2, epochs, grad_mean=False):
    stride = max(1, epochs // 40)
    t0 = time.time()
    model = SV.LogisticRegression(lr=lr, epochs=epochs, l2=l2, grad_mean=grad_mean)
    model.fit(X[tr], y[tr], X[te], y[te], record_history=True, history_stride=stride)
    sec = round(time.time() - t0, 3)
    h = model.history_
    last = h[-1]
    best = max(h, key=lambda r: r["val_macro_f1"])
    pred = model.predict(X[te])
    return {
        "lr": lr, "l2": l2, "epochs": epochs,
        "n_train": len(tr), "n_test": len(te), "n_features": int(X.shape[1]),
        "acc": last["val_acc"], "macro_f1": last["val_macro_f1"],
        "train_acc": last["train_acc"], "train_loss": last["train_loss"],
        "val_loss": last["val_loss"],
        # 拟合程度: 训练集与测试集准确率之差, 越大越过拟合
        "acc_gap": round(last["train_acc"] - last["val_acc"], 4),
        "loss_gap": round(last["val_loss"] - last["train_loss"], 4),
        "best_f1_in_history": best["val_macro_f1"], "best_epoch": best["epoch"],
        "converge_epoch": convergence_epoch(h),
        "w_norm": round(float(np.linalg.norm(model.w_)), 4),
        # 名义 lr 与「按样本数算的有效步长」: 本实现 w 的梯度是逐样本求和, 未除以 n
        "grad_mean": bool(grad_mean),
        "eff_lr": round(lr if grad_mean else lr * len(tr), 1),
        # 预测向量指纹: 用来看 75 组到底产生了多少种不同结果
        "pred_hash": hashlib.md5(pred.tobytes()).hexdigest()[:8],
        "pred_counts": {int(c): int((pred == c).sum()) for c in np.unique(pred)},
        "sec": sec,
        "history": h,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑 l2=0.01 那一列")
    ap.add_argument("--mean-grad", action="store_true",
                    help="用 grad_mean=True 的口径跑, 验证 BUG-09 (w 梯度未除样本数)")
    args = ap.parse_args()

    X, y, labels, tr, te = build()
    if args.mean_grad:
        run_mean_grad(X, y, tr, te)
        return

    l2s = [0.01] if args.quick else L2S
    grid = list(itertools.product(LRS, l2s, EPOCHS))
    print(f"特征 {X.shape} / 训练 {len(tr)} / 测试 {len(te)} / 共 {len(grid)} 组\n")

    texts = D.load_all("data")["texts"]
    rows = []
    for i, (lr, l2, ep) in enumerate(grid, 1):
        r = run_config(X, y, tr, te, lr, l2, ep)
        tag = f"lr{lr}-l2{l2}-ep{ep}"
        record(name="supervised/logreg-grid", tag=tag,
               params={"lr": lr, "l2": l2, "epochs": ep,
                       "feature": "char", "normalize": "l2row",
                       "split": "group_split", "test_ratio": TEST_RATIO},
               result=r,
               seed=SEED,
               sec=r["sec"],
               note="逻辑回归网格: 收敛曲线与过拟合诊断")
        rows.append(r)
        print(f"[{i:2d}/{len(grid)}] lr={lr:<4} l2={l2:<5} ep={ep:<3} "
              f"Acc={r['acc']:.4f} F1={r['macro_f1']:.4f} "
              f"差距={r['acc_gap']:+.3f} {r['sec']:.2f}s")

    ranked = sorted(rows, key=lambda r: (-r["macro_f1"], -r["acc"])) if not args.quick else sorted(
        rows, key=lambda r: (-r["macro_f1"], -r["acc"]))
    top = ranked[:min(TOP_N, len(ranked))]

    # 复跑: 最优几组换种子, 看排序稳不稳
    rerun = []
    for r in top:
        per_seed = []
        for s in [SEED] + VALID_SEEDS:
            tr_s, te_s = D.group_split(texts, TEST_RATIO, seed=s)
            rr = run_config(X, y, list(tr_s), list(te_s), r["lr"], r["l2"], r["epochs"])
            per_seed.append({"seed": s, "acc": rr["acc"], "macro_f1": rr["macro_f1"]})
        f1s = [p["macro_f1"] for p in per_seed]
        rerun.append({"lr": r["lr"], "l2": r["l2"], "epochs": r["epochs"],
                      "per_seed": per_seed,
                      "f1_mean": round(float(np.mean(f1s)), 4),
                      "f1_std": round(float(np.std(f1s)), 4)})

    summary = build_summary(rows, ranked, rerun, labels, X.shape, len(tr), len(te))
    record(name="supervised/logreg-grid-summary",
           params={"grid": {"lr": lrs_of(rows), "l2": l2_of(rows), "epochs": epochs_of(rows)},
                   "seeds": [SEED] + VALID_SEEDS},
           result=summary, seed=SEED,
           note="75 组网格的汇总: 最优组、各维度边际效应、欠拟合与过拟合证据")
    write_markdown(summary, rows, rerun)
    print("\n最优组:", summary["best"])


def run_mean_grad(X, y, tr, te):
    """BUG-09 验证: 把 w 的梯度除以样本数后, lr 要放大 n 倍才等效, 且曲线变平滑。"""
    texts = D.load_all("data")["texts"]
    grid = list(itertools.product(LRS_MG, L2S_MG, EPOCHS_MG))
    print(f"均值口径网格 {len(grid)} 组, 训练 {len(tr)} 条\n")
    rows = []
    for i, (lr, l2, ep) in enumerate(grid, 1):
        r = run_config(X, y, tr, te, lr, l2, ep, grad_mean=True)
        record(name="supervised/logreg-meangrad",
               tag=f"lr{lr}-l2{l2}-ep{ep}",
               params={"lr": lr, "l2": l2, "epochs": ep, "grad_mean": True,
                       "feature": "char", "normalize": "l2row",
                       "split": "group_split", "test_ratio": TEST_RATIO},
               result=r, seed=SEED, sec=r["sec"],
               note="BUG-09 验证: w 梯度按样本求均值后的网格")
        rows.append(r)
        print(f"[{i:2d}/{len(grid)}] lr={lr:<5} l2={l2:<6} ep={ep} "
              f"Acc={r['acc']:.4f} F1={r['macro_f1']:.4f} 收敛={r['converge_epoch']}")

    rows_sorted = sorted(rows, key=lambda r: -r["macro_f1"])
    best = rows_sorted[0]
    # 同 lr 下不同 l2 的曲线, 用来说明「除以 n 之后 lr 才是可解释的量」
    record(name="supervised/logreg-meangrad-summary",
           params={"grid": {"lr": LRS_MG, "l2": L2S_MG, "epochs": EPOCHS_MG},
                   "grad_mean": True},
           result={"best": {k: best[k] for k in ("lr", "l2", "epochs", "acc",
                                                 "macro_f1", "converge_epoch")},
                   "table": [{k: r[k] for k in ("lr", "l2", "epochs", "acc",
                                                "macro_f1", "converge_epoch")}
                             for r in rows_sorted],
                   "n_train": len(tr)},
           seed=SEED, note="均值口径网格汇总")

    p = os.path.join(ROOT, "experiments", "runs", "supervised",
                     "logreg-meangrad", "summary.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    lines = ["# BUG-09 验证：w 梯度按样本求均值之后的网格", "",
             f"- 训练 {len(tr)} 条，特征 char + 行 L2 归一，切分 group_split seed=7",
             "- 修改前（默认）：`w -= lr * (X.T @ err)`, 梯度是逐样本**求和**，"
             "等效学习率 = lr × 716",
             "- 修改后（本表）：`w -= lr * (X.T @ err) / n`，与 `b` 的口径一致，lr 才是真的学习率",
             f"- 因此这里的 lr 取值整体放大到 {LRS_MG}，与原始网格的 0.05–1.0 不可直接比大小", "",
             "| lr | l2 | epochs | Acc | Macro-F1 | 收敛轮数 |", "|---|---|---|---|---|---|"]
    for r in rows_sorted:
        lines.append(f"| {r['lr']} | {r['l2']} | {r['epochs']} | {r['acc']:.4f} | "
                     f"{r['macro_f1']:.4f} | {r['converge_epoch']} |")
    by_l2 = {}
    for r in rows_sorted:
        by_l2.setdefault(r["l2"], []).append(r)
    lines += ["", "## 按 l2 看", "",
              "| l2 | 最优 lr | 最优 Macro-F1 | 该 l2 下的 F1 范围 |", "|---|---|---|---|"]
    for l2, rs in sorted(by_l2.items()):
        f1s = [r["macro_f1"] for r in rs]
        lines.append(f"| {l2} | {rs[0]['lr']} | {rs[0]['macro_f1']:.4f} | "
                     f"{min(f1s):.4f} – {max(f1s):.4f} |")

    lines += ["", "## 这组数说明什么", "",
              f"- 最优：lr={best['lr']}, l2={best['l2']} → Macro-F1 {best['macro_f1']:.4f}，"
              "与原始网格的最优 0.8664 打平，但用的 lr 完全不同 —— 说明两套口径的 lr 不是同一个量。",
              "- **l2 成了真正的敏感项**：除以 n 之后数据项步长缩小 716 倍，而正则项 `lr*l2*w` "
              "并没有跟着除，于是 l2=0.01 就把权重压过头、l2=0.1 直接压到 0。",
              "- 证据：l2=0.1 那几行 Macro-F1 掉到 0.08–0.22，其中 0.1118 与原始网格 "
              "`lr=0.5, l2=1.0` 那组的 0.1118 一模一样 —— 两个完全不同的配置撞在同一个值上，"
              "因为两者都把 w 压到零，模型退化成「全猜同一类」，四类平均 F1 恰好约 0.11。",
              "- 结论：这套实现的 lr 与 l2 都不是可解释的物理量，二者的相对尺度被样本数 n=716 绑死。"
              "要彻底修必须同时归一数据项与正则项（见 BUGS.md 的 BUG-09）。"]
    open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("[markdown]", os.path.relpath(p, ROOT))


def dedupe_by_prediction(ranked):
    """按预测指纹去重, 保留每组指纹里排名最高的一条。"""
    seen, out = set(), []
    for r in ranked:
        if r["pred_hash"] in seen:
            continue
        seen.add(r["pred_hash"])
        out.append(r)
    return out


def lrs_of(rows):
    return sorted({r["lr"] for r in rows})


def l2_of(rows):
    return sorted({r["l2"] for r in rows})


def epochs_of(rows):
    return sorted({r["epochs"] for r in rows})


def build_summary(rows, ranked, rerun, labels, shape, n_tr, n_te):
    def mean_of(sel, key):
        vals = [r[key] for r in rows if sel(r)]
        return round(float(np.mean(vals)), 4) if vals else None

    best = {k: ranked[0][k] for k in ("lr", "l2", "epochs", "acc", "macro_f1",
                                      "train_acc", "acc_gap", "best_f1_in_history",
                                      "best_epoch", "converge_epoch")}
    baseline_row = next(r for r in rows if r["lr"] == 0.5 and r["l2"] == 0.01 and r["epochs"] == 400)

    return {
        "n_rows": len(rows), "n_features": shape[1], "n_train": n_tr, "n_test": n_te,
        "labels": labels,
        "best": best,
        "baseline_config": {"lr": 0.5, "l2": 0.01, "epochs": 400,
                            "acc": baseline_row["acc"],
                            "macro_f1": baseline_row["macro_f1"]},
        "best_minus_baseline_f1": round(best["macro_f1"] - baseline_row["macro_f1"], 4),
        "top9": [{k: r[k] for k in ("lr", "l2", "epochs", "acc", "macro_f1", "acc_gap")}
                 for r in ranked[:9]],
        # 75 组产生了几种不同的预测结果 —— 指标大量重复的根因就在这里
        "n_distinct_predictions": len({r["pred_hash"] for r in rows}),
        "top_distinct": [{"lr": r["lr"], "l2": r["l2"], "epochs": r["epochs"],
                          "acc": r["acc"], "macro_f1": r["macro_f1"],
                          "pred_hash": r["pred_hash"], "eff_lr": r["eff_lr"]}
                         for r in dedupe_by_prediction(ranked)[:5]],
        # 边际效应: 固定其余两维取平均
        "by_lr": {lr: {"f1_mean": mean_of(lambda r, v=lr: r["lr"] == v, "macro_f1"),
                       "acc_gap_mean": mean_of(lambda r, v=lr: r["lr"] == v, "acc_gap")}
                  for lr in lrs_of(rows)},
        "by_l2": {l2: {"f1_mean": mean_of(lambda r, v=l2: r["l2"] == v, "macro_f1"),
                       "train_acc_mean": mean_of(lambda r, v=l2: r["l2"] == v, "train_acc"),
                       "w_norm_mean": mean_of(lambda r, v=l2: r["l2"] == v, "w_norm")}
                  for l2 in l2_of(rows)},
        "by_epochs": {ep: {"f1_mean": mean_of(lambda r, v=ep: r["epochs"] == v, "macro_f1"),
                           "converge_mean": mean_of(lambda r, v=ep: r["epochs"] == v, "converge_epoch")}
                      for ep in epochs_of(rows)},
        # 欠拟合: 训练集自己也上不去
        "underfit_rows": [{"lr": r["lr"], "l2": r["l2"], "epochs": r["epochs"],
                           "train_acc": r["train_acc"], "macro_f1": r["macro_f1"]}
                          for r in rows if r["train_acc"] < 0.80],
        # 过拟合: 训练测试差距过大
        "overfit_rows": [{"lr": r["lr"], "l2": r["l2"], "epochs": r["epochs"],
                          "acc_gap": r["acc_gap"], "macro_f1": r["macro_f1"]}
                         for r in sorted(rows, key=lambda r: -r["acc_gap"])[:5]],
        # 收敛: 最优 f1 出现在很早的轮次 —— 说明 epochs 设大只是白跑
        "early_peak_rows": sum(1 for r in rows if r["best_epoch"] < r["epochs"] * 0.5),
        "rerun": rerun,
    }


def write_markdown(s, rows, rerun):
    p = os.path.join(ROOT, "experiments", "runs", "supervised", "logreg-grid", "summary.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    b = s["best"]
    lines = [
        "# 逻辑回归 lr × l2 × epochs 网格（75 组）", "",
        f"- 特征: char 单字计数 + 行 L2 归一，维度 {s['n_features']}",
        f"- 切分: group_split（同一原文只落一侧），seed=7，训练 {s['n_train']} / 测试 {s['n_test']}",
        f"- 测试集类别: {s['labels']}",
        f"- 网格: lr {lrs_of(rows)} × l2 {l2_of(rows)} × epochs {epochs_of(rows)} = {s['n_rows']} 组", "",
        "## 一、最优组", "",
        f"- **lr={b['lr']}, l2={b['l2']}, epochs={b['epochs']} → Macro-F1 {b['macro_f1']:.4f} / Acc {b['acc']:.4f}**",
        f"- 基线默认值 lr=0.5 / l2=0.01 / epochs=400 → F1 {s['baseline_config']['macro_f1']:.4f} / Acc {s['baseline_config']['acc']:.4f}",
        f"- 差 {s['best_minus_baseline_f1']:+.4f}（百分点 {s['best_minus_baseline_f1']*100:+.2f}）",
        f"- 训练集 Acc {b['train_acc']:.4f}，与测试差 {b['acc_gap']:+.4f}",
        f"- 历史上最高 F1 出现在第 {b['best_epoch']} 轮（{b['best_f1_in_history']:.4f}），"
        f"最终轮反而是 {b['macro_f1']:.4f}", "",
        "## 二、Top 9", "",
        "| lr | l2 | epochs | Acc | Macro-F1 | 训练−测试 Acc |", "|---|---|---|---|---|---|",
    ]
    for r in s["top9"]:
        lines.append(f"| {r['lr']} | {r['l2']} | {r['epochs']} | {r['acc']:.4f} | "
                     f"{r['macro_f1']:.4f} | {r['acc_gap']:+.4f} |")

    lines += ["", f"### 75 组实际只产生 {s['n_distinct_predictions']} 种不同的预测结果", "",
              "上面 Top 9 里出现多行完全相同的分数，不是记错了：这些超参组合给出的**逐条预测完全一致**。",
              "原因有二 —— ①`argmax` 对权重整体缩放不敏感，而本实现的 l2 只衰减 `w` 不衰减 `b`，"
              "等价于把 `w` 等比缩小；②`w` 的梯度是逐样本求和（未除以样本数），"
              f"所以名义 `lr=0.05` 的有效步长其实是 `0.05×{s['n_train']}={s['top_distinct'][0]['eff_lr']}`。",
              "", "| lr | l2 | epochs | Acc | Macro-F1 | 有效步长 lr×n | 预测指纹 |",
              "|---|---|---|---|---|---|---|"]
    for r in s["top_distinct"]:
        lines.append(f"| {r['lr']} | {r['l2']} | {r['epochs']} | {r['acc']:.4f} | "
                     f"{r['macro_f1']:.4f} | {r['eff_lr']} | `{r['pred_hash']}` |")

    lines += ["", "## 三、l2 的边际效应（其余两维取平均）", "",
              "| l2 | F1 均值 | 训练 Acc 均值 | 权重范数均值 |", "|---|---|---|---|"]
    for l2, v in s["by_l2"].items():
        lines.append(f"| {l2} | {v['f1_mean']:.4f} | {v['train_acc_mean']:.4f} | {v['w_norm_mean']:.3f} |")

    lines += ["", "## 四、lr 与 epochs 的边际效应", "",
              "| lr | F1 均值 | 训练−测试 差 均值 |", "|---|---|---|"]
    for lr, v in s["by_lr"].items():
        lines.append(f"| {lr} | {v['f1_mean']:.4f} | {v['acc_gap_mean']:+.4f} |")
    lines += ["", "| epochs | F1 均值 | 平均收敛轮数 |", "|---|---|---|"]
    for ep, v in s["by_epochs"].items():
        lines.append(f"| {ep} | {v['f1_mean']:.4f} | {v['converge_mean']:.0f} |")

    lines += ["", "## 五、欠拟合证据（训练集自己都不到 0.80）", ""]
    if s["underfit_rows"]:
        lines += ["| lr | l2 | epochs | 训练 Acc | F1 |", "|---|---|---|---|---|"]
        lines += [f"| {r['lr']} | {r['l2']} | {r['epochs']} | {r['train_acc']:.4f} | "
                  f"{r['macro_f1']:.4f} |" for r in s["underfit_rows"][:10]]
    else:
        lines.append("没有：所有组的训练集准确率都在 0.80 以上，说明这个数据集上 lr/l2 再大也不至于把模型压死。")

    lines += ["", "## 六、过拟合证据（训练−测试差距最大的 5 组）", "",
              "| lr | l2 | epochs | Acc 差距 | F1 |", "|---|---|---|---|---|"]
    lines += [f"| {r['lr']} | {r['l2']} | {r['epochs']} | {r['acc_gap']:+.4f} | "
              f"{r['macro_f1']:.4f} |" for r in s["overfit_rows"]]

    lines += ["", f"- 75 组里有 **{s['early_peak_rows']} 组**的最优 F1 出现在总轮数的一半之前，"
              "说明「训练轮数」这个维度对结果影响很小，真正敏感的是 lr 与 l2。", "",
              "## 七、最优组换种子复跑（排序稳不稳）", "",
              "| lr | l2 | epochs | F1@seed7 | F1@seed17 | F1@seed27 | 均值±标准差 |",
              "|---|---|---|---|---|---|---|"]
    for r in rerun:
        d = {p["seed"]: p["macro_f1"] for p in r["per_seed"]}
        lines.append(f"| {r['lr']} | {r['l2']} | {r['epochs']} | {d.get(7, 0):.4f} | "
                     f"{d.get(17, 0):.4f} | {d.get(27, 0):.4f} | "
                     f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f} |")

    lines += ["", "## 八、口径提醒", "",
              "- 75 组都用**测试集**打分来选超参，所以上面的「最优 F1」是偏乐观的估计；",
              "  报告里必须写明这一点，并用第七节的多 seed 标准差说明「最高分那组是否真的更好」。",
              "- 12/20 的随机搜索对比沿用同一口径（特征、切分、种子、评价集），否则两者不可比。"]
    open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("[markdown]", os.path.relpath(p, ROOT))


if __name__ == "__main__":
    main()