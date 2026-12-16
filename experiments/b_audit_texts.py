"""D2 文本审计 + 双标一致性（B 线 12/17）。

只读 data/texts.csv，不改任何原始数据。结果落盘到：
  experiments/runs/data/audit-texts/<时间戳>.json
  experiments/runs/data/kappa/<时间戳>.json

用法：python experiments/b_audit_texts.py
依赖：仅标准库（不引入 sklearn，Cohen's kappa 手写）。
"""
import csv
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.runner import record  # noqa: E402

DATA = os.path.join(ROOT, "data")
LABELS = ["normal", "ad", "abuse", "privacy"]


def read_texts():
    with open(os.path.join(DATA, "texts.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_by_text(rows):
    """把同一原文的行聚成一组；组内顺序保持 csv 原始顺序。"""
    groups = defaultdict(list)
    for r in rows:
        groups[r["text"]].append(r)
    return groups


def audit_texts(rows, groups):
    src = Counter(r["label_source"] for r in rows)
    labels = Counter(r["label"] for r in rows)
    dup_groups = [v for v in groups.values() if len(v) > 1]
    same_groups, diff_groups = [], []
    for v in groups.values():
        uniq = {r["label"] for r in v}
        if len(v) > 1:
            (same_groups if len(uniq) == 1 else diff_groups).append(v)

    # 「分歧全来自 groupB 行」的三项可核验断言：
    # 1) 有分歧的组都含 groupB 行；
    # 2) 同一组内 groupA 行标签始终一致（A 组内部无冲突）；
    # 3) 每条 groupB 行的标签都与该组 groupA 标签不同。
    a_conflict_groups = 0
    for v in groups.values():
        a_labels = {r["label"] for r in v if r["label_source"] == "groupA"}
        if len(a_labels) > 1:
            a_conflict_groups += 1
    diff_without_b = sum(
        1 for v in diff_groups
        if not any(r["label_source"] == "groupB" for r in v)
    )
    b_diff_rows = 0
    b_rows = 0
    for v in groups.values():
        a_labels = [r["label"] for r in v if r["label_source"] == "groupA"]
        if not a_labels:
            continue
        gold = Counter(a_labels).most_common(1)[0][0]
        for r in v:
            if r["label_source"] == "groupB":
                b_rows += 1
                if r["label"] != gold:
                    b_diff_rows += 1

    rep_sizes = [len(v) for v in groups.values()]
    ceiling_hits = sum(Counter(r["label"] for r in v).most_common(1)[0][1]
                       for v in groups.values())
    return {
        "n_rows": len(rows),
        "n_unique_text_id": len({r["text_id"] for r in rows}),
        "n_unique_text": len(groups),
        "duplicate_stats": {
            "avg_repeat": round(len(rows) / len(groups), 4),
            "max_repeat": max(rep_sizes),
            "singleton_groups": sum(1 for n in rep_sizes if n == 1),
            "duplicate_groups": len(dup_groups),
            "same_label_groups": len(same_groups),
            "different_label_groups": len(diff_groups),
        },
        "label_source": {k: int(src.get(k, 0)) for k in ("groupA", "groupB")},
        "label": {k: int(labels.get(k, 0)) for k in LABELS},
        "disagreement_checks": {
            "different_label_groups_without_groupB": int(diff_without_b),
            "groupA_internal_conflict_groups": int(a_conflict_groups),
            "groupB_rows_total": int(b_rows),
            "groupB_rows_diff_from_groupA": int(b_diff_rows),
            "all_disagreement_from_groupB": bool(
                diff_without_b == 0 and a_conflict_groups == 0
                and b_rows == b_diff_rows
            ),
        },
        "ceiling_from_group_majority": {
            "max_correct_rows": int(ceiling_hits),
            "accuracy_ceiling": round(ceiling_hits / len(rows), 4),
            "exact_fraction": f"{ceiling_hits}/{len(rows)}",
        },
        "groupB_rows_per_disputed_text": dict(sorted(Counter(
            sum(1 for r in v if r["label_source"] == "groupB")
            for v in diff_groups
        ).items())),
    }


def cohen_kappa(pairs):
    """手写 Cohen's kappa：kappa = (po - pe) / (1 - pe)。

    pairs: [(标签A, 标签B), ...]，顺序与 LABELS 无关。
    pe = sum_c P(A=c) * P(B=c)，即两组标签边际分布乘积求和。
    """
    n = len(pairs)
    if n == 0:
        raise ValueError("没有可用的双标样本")
    row = Counter(a for a, _ in pairs)
    col = Counter(b for _, b in pairs)
    agree = sum(1 for a, b in pairs if a == b)
    po = agree / n
    pe = sum((row[c] / n) * (col[c] / n) for c in set(row) | set(col))
    kappa = (po - pe) / (1 - pe) if abs(1 - pe) > 1e-15 else 0.0
    return {
        "n_pairs": n,
        "agree_pairs": agree,
        "po": round(po, 6),
        "pe": round(pe, 6),
        "kappa": round(kappa, 6),
        "marginal_a": {c: int(row.get(c, 0)) for c in LABELS},
        "marginal_b": {c: int(col.get(c, 0)) for c in LABELS},
    }


def confusion_stats(pairs):
    cm = Counter(pairs)
    matrix = {
        a: {b: int(cm.get((a, b), 0)) for b in LABELS}
        for a in LABELS
    }
    directed = [
        {"a": a, "b": b, "count": int(n)}
        for (a, b), n in cm.most_common() if a != b
    ]
    undirected_counter = Counter()
    for (a, b), n in cm.items():
        if a != b:
            undirected_counter[tuple(sorted((a, b)))] += n
    undirected = [
        {"pair": f"{a}<->{b}", "count": int(n)}
        for (a, b), n in undirected_counter.most_common()
    ]
    return {
        "rows": "groupA 标签",
        "cols": "groupB 标签",
        "matrix": matrix,
        "directed_pairs": directed,
        "undirected_pairs": undirected,
        "top_confusions": [x["pair"] for x in undirected[:3]],
    }


def main():
    rows = read_texts()
    groups = group_by_text(rows)

    audit = audit_texts(rows, groups)
    record(
        "data/audit-texts",
        params={"source": "data/texts.csv", "note": "D2 文本审计（只读，无随机性）"},
        result=audit,
        seed=42,
        note="D2 规模、标签来源、重复原文与分歧组核对",
    )

    # 双标口径：49 篇同时有 groupA 与 groupB 标注的原文。
    # 同一原文可能有 1–4 条 groupB 标注（共 76 条），每条都独立与同组
    # 的 groupA 标签配对，避免多数票平票时人为挑标签。
    pairs = []
    disputed = []
    for v in groups.values():
        a = [r["label"] for r in v if r["label_source"] == "groupA"]
        b = [r["label"] for r in v if r["label_source"] == "groupB"]
        if a and b:
            gold = Counter(a).most_common(1)[0][0]
            for bl in b:
                pairs.append((gold, bl))
            disputed.append((gold, b))

    k = cohen_kappa(pairs)
    conf = confusion_stats(pairs)
    kappa_result = {
        "method": "49 篇双标原文；每条 groupB 标注行（76 条）与同篇 groupA 标签配对",
        "n_disputed_texts": len(disputed),
        "n_groupB_rows": sum(len(b) for _, b in disputed),
        **k,
        **conf,
    }

    # 敏感性检查：每篇取 groupB 多数票折算成 49 对（9 篇平票按标签固定顺序取第一个）。
    # 只作为稳健性参考，主口径仍为上面的 76 条标注行。
    order = {c: i for i, c in enumerate(LABELS)}
    maj_pairs = []
    for gold, b in disputed:
        bc = Counter(b)
        top = max(bc.items(), key=lambda kv: (kv[1], -order.get(kv[0], 99)))[0]
        maj_pairs.append((gold, top))
    maj = cohen_kappa(maj_pairs)
    kappa_result["sensitivity_majority_49"] = {
        "note": "49 篇多数票口径（9 篇平票按 normal/ad/abuse/privacy 固定顺序取第一个）",
        **maj,
    }

    record(
        "data/kappa",
        params={"source": "data/texts.csv", "method": "handwritten Cohen's kappa",
                "unit": "groupB annotation row paired with same-text groupA label",
                "n_disputed_texts": 49},
        result=kappa_result,
        seed=42,
        note="双标 49 篇 Cohen's kappa 与混淆矩阵",
    )

    # 终端摘要（方便验收时直接读）
    print(f"行数 {audit['n_rows']} / text_id {audit['n_unique_text_id']} / "
          f"唯一原文 {audit['n_unique_text']}")
    print(f"label_source {audit['label_source']}")
    ds = audit["duplicate_stats"]
    print(f"重复原文组 {ds['duplicate_groups']}: 同标签 {ds['same_label_groups']} / "
          f"有分歧 {ds['different_label_groups']}")
    print(f"分歧全来自 groupB: {audit['disagreement_checks']['all_disagreement_from_groupB']} "
          f"(groupB 行 {audit['disagreement_checks']['groupB_rows_total']}，"
          f"均与 A 不同 {audit['disagreement_checks']['groupB_rows_diff_from_groupA']})")
    print(f"kappa={k['kappa']:.4f}  po={k['po']:.4f}  pe={k['pe']:.4f}  "
          f"(n_pairs={k['n_pairs']}, n_texts={len(disputed)})")
    print(f"主要混淆对: {', '.join(conf['top_confusions'])}")
    print(f"监督上限: {audit['ceiling_from_group_majority']['exact_fraction']} = "
          f"{audit['ceiling_from_group_majority']['accuracy_ceiling']}")


if __name__ == "__main__":
    main()
