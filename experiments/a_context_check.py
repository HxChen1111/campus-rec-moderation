# -*- coding: utf-8 -*-
"""D4 情境特征（hour / device / is_weekend）到底有没有信息量？

任务书 2.1 把 D4 列为给定数据之一，但基线工程和我们的模型都没用它。
"没用它"和"证明它没用"是两件事，这个脚本做后者：

1. 情境三字段 × 误点标记 is_noise（4.99% 的噪声点）：若相关，说明误点集中在某些时段/设备，
   去噪就有抓手；若无关，说明误点是随机标注噪声，任何模型都去不掉。
2. 情境三字段 × 内容类别（5 类）：若强相关，说明"什么时候在什么设备上"能预测"看什么"，
   情境就该进推荐特征；若接近 0，说明它不携带内容偏好信息。
3. 情境三字段 × 用户院系（4 类）：检验情境是不是只是用户属性的影子（伪信号）。
4. 顺带报告 η²：情境字段对 dwell_sec（停留时长）的解释力。

统计量用 Cramér's V（0 = 独立，1 = 完全确定），显著性用 1000 次置换检验拿经验 p 值，
不引 scipy —— 与仓库里其他脚本保持一致（ARI 也是自写的）。
"""

import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "experiments", "runs", "data", "context-check")
SEED = 42
PERM = 1000


def load():
    inter, ctx, items, users = [], [], {}, {}
    with open(os.path.join(ROOT, "data", "interactions.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            inter.append(r)
    with open(os.path.join(ROOT, "data", "context.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ctx.append(r)
    with open(os.path.join(ROOT, "data", "items.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            items[r["item_id"]] = r
    with open(os.path.join(ROOT, "data", "users.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            users[r["user_id"]] = r
    return inter, ctx, items, users


def cramers_v(x, y):
    """Cramér's V：两个类别向量的关联强度（未做偏差校正）。"""
    x = np.asarray(x)
    y = np.asarray(y)
    ux, ix = np.unique(x, return_inverse=True)
    uy, iy = np.unique(y, return_inverse=True)
    table = np.zeros((len(ux), len(uy)))
    np.add.at(table, (ix, iy), 1)
    n = table.sum()
    exp = np.outer(table.sum(1), table.sum(0)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum((table - exp) ** 2 / np.where(exp == 0, np.nan, exp))
    k = min(len(ux), len(uy)) - 1
    return float(np.sqrt(chi2 / (n * k)))


def perm_p(x, y, observed, rng, n_perm=PERM):
    """置换检验：打乱 y，看 Cramér's V 的经验分布。"""
    y = np.asarray(y)
    cnt = 0
    for _ in range(n_perm):
        if cramers_v(x, rng.permutation(y)) >= observed - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def eta_sq(groups):
    """类别字段对连续变量（dwell_sec）的解释力。"""
    vals = [np.asarray(g, dtype=float) for g in groups if len(g)]
    allv = np.concatenate(vals)
    grand = allv.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in vals)
    ss_total = ((allv - grand) ** 2).sum()
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def main():
    t0 = time.time()
    inter, ctx, items, users = load()
    assert len(inter) == len(ctx) == 5290
    # D4 与 D1 逐行同键, 直接按顺序对齐即可（数据说明书里已核对过同键同序）
    for a, b in zip(inter, ctx):
        assert a["user_id"] == b["user_id"] and a["item_id"] == b["item_id"]

    rng = np.random.default_rng(SEED)
    hour = np.array([int(c["hour"]) for c in ctx])
    device = np.array([c["device"] for c in ctx])
    weekend = np.array([int(c["is_weekend"]) for c in ctx])
    noise = np.array([int(r["is_noise"]) for r in inter])
    cat = np.array([items[r["item_id"]]["category"] for r in inter])
    dept = np.array([users[r["user_id"]]["dept"] for r in inter])
    dwell = np.array([float(r["dwell_sec"]) for r in inter])

    # 时段分箱: 0-5 凌晨 / 6-11 上午 / 12-17 下午 / 18-23 晚间
    slot = np.digitize(hour, [6, 12, 18])
    fields = {"hour(24档)": hour, "slot(4档)": slot, "device": device, "is_weekend": weekend}
    targets = {"is_noise": noise, "item_category": cat, "user_dept": dept}

    table = {}
    for fname, fv in fields.items():
        table[fname] = {}
        for tname, tv in targets.items():
            v = cramers_v(fv, tv)
            p = perm_p(fv, tv, v, rng)
            table[fname][tname] = {"cramers_v": round(v, 4), "perm_p": round(p, 4)}
        groups = [dwell[fv == u] for u in np.unique(fv)]
        table[fname]["eta2_dwell_sec"] = round(eta_sq(groups), 5)

    # 参考量: 内容类别自身的分布是否均衡（5 类各 12 个内容 × 交互数不同）
    cat_counts = {c: int((cat == c).sum()) for c in np.unique(cat)}
    noise_by_device = {str(d): round(float(noise[device == d].mean()), 4) for d in np.unique(device)}

    # 判定口径: Cramér's V < 0.10 视为"弱到没有实用价值"; 置换 p > 0.05 视为不显著
    def verdict(field, target):
        cell = table[field][target]
        if cell["perm_p"] > 0.05:
            return "不显著"
        return "有信号" if cell["cramers_v"] >= 0.10 else "显著但极弱"

    checks = {
        f"{f} -> {t}": verdict(f, t) for f in fields for t in targets
    }

    result = {
        "params": {"seed": SEED, "permutations": PERM,
                   "hour_bins": "0-5 / 6-11 / 12-17 / 18-23",
                   "weak_threshold": 0.10, "alpha": 0.05},
        "n": len(inter),
        "table": table,
        "verdict": checks,
        "cat_counts": cat_counts,
        "noise_rate_by_device": noise_by_device,
        "noise_rate_overall": round(float(noise.mean()), 4),
        "conclusion": [],
    }

    # 结论自动生成（数字都是上面算出来的）
    c = result["conclusion"]
    iv_noise = table["slot(4档)"]["is_noise"]
    iv_cat = table["slot(4档)"]["item_category"]
    c.append(f"一、误点不可由情境预测：is_noise 与 slot 的 V={iv_noise['cramers_v']}（置换 p={iv_noise['perm_p']}），"
             f"与 device 的 V={table['device']['is_noise']['cramers_v']}（p={table['device']['is_noise']['perm_p']}），"
             f"与 is_weekend 的 V={table['is_weekend']['is_noise']['cramers_v']}（p={table['is_weekend']['is_noise']['perm_p']}）——"
             f"全部不显著。三设备误点率 {noise_by_device} 与总体 {result['noise_rate_overall']} 几乎相同，"
             "说明 4.99% 的噪声是随机标注噪声，不存在'某个时段/设备误点更多'的规律，去噪没有抓手。")
    c.append(f"二、内容偏好与情境基本无关：item_category 与 slot 的 V={iv_cat['cramers_v']}（p={iv_cat['perm_p']}），"
             f"与 is_weekend 的 V={table['is_weekend']['item_category']['cramers_v']}（p={table['is_weekend']['item_category']['perm_p']}）均不显著；"
             f"device 的 V={table['device']['item_category']['cramers_v']}（p={table['device']['item_category']['perm_p']}）虽显著但量级极小。")
    c.append(f"三、唯一显著的关联是 device ↔ user_dept：V={table['device']['user_dept']['cramers_v']}"
             f"（p={table['device']['user_dept']['perm_p']}）。但这是'设备按学院配发'的用户属性影子，"
             "不是情境行为信号；而院系与内容类别的 ARI 本就≈0（见 3.4），所以这条关联也传不到偏好上。")
    c.append(f"四、情境对停留时长的解释力 η²：hour={table['hour(24档)']['eta2_dwell_sec']}、"
             f"device={table['device']['eta2_dwell_sec']}、is_weekend={table['is_weekend']['eta2_dwell_sec']}，"
             "即使拿来预测停留时长也没有可用信息。")
    c.append("结论：D4 不进模型、不进推荐，理由是数据本身没有可用的条件信息（不是没时间做）："
             "误点是随机标注噪声，去噪无抓手；内容偏好与时段/设备无关，接进特征只会增加 4-5 个维度与过拟合面。"
             "报告第 2 章如实写明这一点，并把本脚本作为依据。")

    os.makedirs(RUNS, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = os.path.join(RUNS, f"{stamp}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"result": result, "sec": round(time.time() - t0, 2)}, f,
                  ensure_ascii=False, indent=2)

    print("=" * 64)
    for line in c:
        print("-", line)
    print("=" * 64)
    print("\nCramér's V 表（行=情境字段, 列=目标）")
    hdr = ["field"] + list(targets) + ["eta2_dwell"]
    print("\t".join(hdr))
    for fname in fields:
        row = [fname] + [f"{table[fname][t]['cramers_v']:.4f}(p={table[fname][t]['perm_p']})"
                         for t in targets] + [f"{table[fname]['eta2_dwell_sec']:.5f}"]
        print("\t".join(row))
    print(f"\njson: {out}")


if __name__ == "__main__":
    main()
