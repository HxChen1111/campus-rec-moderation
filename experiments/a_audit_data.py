"""D1/D3/D4 数据审计：把任务书里声称的规模与噪声比例逐条核对。

只在本地跑，不改 data/ 下任何文件；结果全部落 experiments/runs/data/audit-data/。

用法：python experiments/a_audit_data.py
"""
import csv
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.runner import record  # noqa: E402

DATA = os.path.join(ROOT, "data")


def read(name):
    with open(os.path.join(DATA, f"{name}.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(x):
    """占比，保留 4 位小数。"""
    return round(float(x), 4)


def dist(rows, key):
    return dict(Counter(r[key] for r in rows).most_common())


def audit_users(users):
    ages = np.array([int(u["age"]) for u in users])
    days = np.array([int(u["signup_day"]) for u in users])
    return {
        "n_users": len(users),
        "dept": dist(users, "dept"),
        "device": dist(users, "device"),
        "group_id": dist(users, "group_id"),
        "age": {"min": int(ages.min()), "max": int(ages.max()),
                "mean": round(float(ages.mean()), 2)},
        "signup_day": {"min": int(days.min()), "max": int(days.max())},
    }


def audit_items(items):
    owners = {it["owner_id"] for it in items}
    return {
        "n_items": len(items),
        "category": dist(items, "category"),
        "n_owners": len(owners),
        "title_dup": sum(1 for c in Counter(it["title"] for it in items).values() if c > 1),
    }


def audit_interactions(inter, n_users, n_items, users):
    pairs = {(r["user_id"], r["item_id"]) for r in inter}
    dwell = np.array([float(r["dwell_sec"]) for r in inter])
    # 注意：直接 Counter(interactions) 会漏掉零交互用户，必须从全量用户表出发
    per_user = Counter({u["user_id"]: 0 for u in users})
    per_user.update(r["user_id"] for r in inter)
    per_item = Counter(r["item_id"] for r in inter)
    noise = sum(1 for r in inter if r["is_noise"] == "1")
    cold = sum(1 for uid, c in per_user.items() if c < 3)  # 交互 < 3 条的用户
    return {
        "n_rows": len(inter),
        "n_unique_pairs": len(pairs),
        "duplicated_rows": len(inter) - len(pairs),
        "n_noise": noise,
        "noise_ratio": pct(noise / len(inter)),
        "action": dist(inter, "action"),
        "device": dist(inter, "device"),
        "dwell_sec": {"p50": round(float(np.percentile(dwell, 50)), 1),
                      "p90": round(float(np.percentile(dwell, 90)), 1),
                      "max": round(float(dwell.max()), 1)},
        "per_user": {"min": min(per_user.values()), "max": max(per_user.values()),
                     "mean": round(len(inter) / n_users, 2)},
        "per_item": {"min": min(per_item.values()), "max": max(per_item.values()),
                     "mean": round(len(inter) / n_items, 2)},
        "matrix_nnz": len(pairs),
        "matrix_cells": n_users * n_items,
        "density": pct(len(pairs) / (n_users * n_items)),
        "users_with_lt3_inter": cold,
    }


def audit_social(social, n_users):
    pairs = {(r["src"], r["dst"]) for r in social}
    reverse = sum(1 for r in social if (r["dst"], r["src"]) in pairs)
    weights = np.array([float(r["weight"]) for r in social])
    degree = Counter()
    for r in social:
        degree[r["src"]] += 1
        degree[r["dst"]] += 1
    deg = np.array(list(degree.values())) if degree else np.array([0])
    return {
        "n_edges": len(social),
        "n_unique_edges": len(pairs),
        "self_loops": sum(1 for r in social if r["src"] == r["dst"]),
        "reverse_edges": reverse,
        "is_stored_symmetric": reverse == len(social),
        "weight": {"min": round(float(weights.min()), 3),
                   "max": round(float(weights.max()), 3),
                   "mean": round(float(weights.mean()), 3)},
        "degree": {"n_nodes_with_edge": len(degree), "isolated": n_users - len(degree),
                   "min": int(deg.min()), "max": int(deg.max()),
                   "mean": round(float(deg.mean()), 2)},
    }


def audit_context(context, inter):
    same_len = len(context) == len(inter)
    aligned = same_len and all(
        a["user_id"] == b["user_id"] and a["item_id"] == b["item_id"]
        and a["hour"] == b["hour"] and a["device"] == b["device"]
        for a, b in zip(inter, context))
    return {
        "n_rows": len(context),
        "same_len_as_interactions": same_len,
        "row_aligned": aligned,
        "is_weekend_ratio": pct(sum(1 for r in context if r["is_weekend"] == "1") / len(context)),
        "hour_range": [min(int(r["hour"]) for r in context),
                       max(int(r["hour"]) for r in context)],
    }


def main():
    users = read("users")
    items = read("items")
    inter = read("interactions")
    social = read("social")
    context = read("context")

    res = {
        "users": audit_users(users),
        "items": audit_items(items),
        "interactions": audit_interactions(inter, len(users), len(items), users),
        "social": audit_social(social, len(users)),
        "context": audit_context(context, inter),
    }

    record("data/audit-data", params={"source": "data/*.csv"},
           result=res, seed=42, note="D1/D3/D4 规模与噪声比例核对")

    # 终端打印一份人看的摘要
    u, it, ia, so, cx = res["users"], res["items"], res["interactions"], res["social"], res["context"]
    print(f"用户 {u['n_users']}  内容 {it['n_items']}  交互 {ia['n_rows']}  社交边 {so['n_edges']}")
    print(f"唯一交互对 {ia['n_unique_pairs']}（重复行 {ia['duplicated_rows']}）")
    print(f"误点噪声 {ia['n_noise']} 条 = {ia['noise_ratio']:.2%}")
    print(f"矩阵非零 {ia['matrix_nnz']}/{ia['matrix_cells']} 稀疏度 {ia['density']:.2%}")
    print(f"交互<3 的用户 {ia['users_with_lt3_inter']} 人")
    print(f"社交 反向边 {so['reverse_edges']}  自环 {so['self_loops']}  孤立节点 {so['degree']['isolated']}  平均度 {so['degree']['mean']}")
    print(f"情境表行数 {cx['n_rows']}  与交互逐行对齐 {cx['row_aligned']}")
    print(f"类别分布 {it['category']}")


if __name__ == "__main__":
    main()