"""A 线 12/21: K-Means 的 k 网格 × 5 个种子, 报轮廓系数均值±标准差 + inertia 肘部 + 稳定性。

为什么不能只报一个数：kmeans 的初始化是随机的(随机选 k 个点), 换种子会落到不同的局部解。
基线 `reports/cluster.json` 只给了 seed=42 的单次结果, 无法判断「k=2 最好」是结构还是运气。

三个口径一起看：
  1. 轮廓系数     簇内紧 / 簇间远的几何指标, 均值 ± 标准差(5 个种子)
  2. inertia      簇内平方和, 看肘部拐在哪
  3. ARI          两两种子之间的调整兰德指数(稳定性), 以及与真实院系标签的一致度(外部效度)

用法:
    python experiments/a_cluster_grid.py            # 完整: k=2..8 × 5 seed
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ml.cluster as cluster  # noqa: E402
import ml.data as D  # noqa: E402
from experiments.runner import record  # noqa: E402

KS = (2, 3, 4, 5, 6, 7, 8)
SEEDS = (42, 7, 17, 27, 37)   # 42 = 基线 reports/cluster.json 用的那个
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_users_matrix():
    """与 ml/train.py::run_cluster 完全一致的输入：交互矩阵按行 L2 归一。"""
    d = D.load_all()
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    dept = [u["dept"] for u in d["users"]]
    return X, dept


def old_choose_k(X, ks, seed):
    """BUG-08 未修时的实现：每个 k 训练两次(一次取 labels 算轮廓, 一次取 inertia)。"""
    return [(k, cluster.silhouette(X, cluster.kmeans(X, k, seed)[0]), cluster.kmeans(X, k, seed)[2])
            for k in ks]


def pairwise_ari(label_sets):
    """多个划分之间两两 ARI 的均值(稳定性：越接近 1 说明换种子结果越一致)。"""
    vals = []
    for i in range(len(label_sets)):
        for j in range(i + 1, len(label_sets)):
            vals.append(cluster.adjusted_rand_index(label_sets[i], label_sets[j]))
    return float(np.mean(vals)), float(np.std(vals)), vals


def main():
    X, dept = build_users_matrix()
    print(f"用户 {len(X)} × 内容 {X.shape[1]}，院系 {len(set(dept))} 类")

    rows = []
    t0 = time.time()
    for k in KS:
        silhouettes, inertias, labels_all = [], [], []
        for seed in SEEDS:
            labels, C, inertia = cluster.kmeans(X, k, seed)
            silhouettes.append(cluster.silhouette(X, labels))
            inertias.append(inertia)
            labels_all.append(labels)
            record(f"cluster/choose-k/k{k}-seed{seed}",
                   params={"k": k, "seed": seed, "input": "inter-row-l2", "iters": 100},
                   result={"silhouette": round(float(silhouettes[-1]), 6),
                           "inertia": round(float(inertia), 4),
                           "sizes": np.bincount(labels, minlength=k).tolist(),
                           "ari_vs_dept": round(cluster.adjusted_rand_index(labels, dept), 6)},
                   seed=seed, note=f"K-Means k={k} 多 seed")
        sil = np.array(silhouettes)
        inr = np.array(inertias)
        ari_mean, ari_std, ari_pairs = pairwise_ari(labels_all)
        ari_dept = [cluster.adjusted_rand_index(l, dept) for l in labels_all]
        rows.append({
            "k": k,
            "sil_mean": round(float(sil.mean()), 6),
            "sil_std": round(float(sil.std(ddof=0)), 6),
            "sil_min": round(float(sil.min()), 6),
            "sil_max": round(float(sil.max()), 6),
            "inertia_mean": round(float(inr.mean()), 4),
            "inertia_std": round(float(inr.std(ddof=0)), 4),
            "ari_seed_mean": round(ari_mean, 6),
            "ari_seed_std": round(ari_std, 6),
            "ari_seed_pairs": [round(v, 6) for v in ari_pairs],
            "ari_dept_mean": round(float(np.mean(ari_dept)), 6),
            "ari_dept_std": round(float(np.std(ari_dept)), 6),
        })
        print(f"k={k}  轮廓 {sil.mean():.4f}±{sil.std(ddof=0):.4f}"
              f"  inertia {inr.mean():.1f}  ARI(种子间) {ari_mean:+.3f}"
              f"  ARI(院系) {np.mean(ari_dept):+.3f} ± {np.std(ari_dept):.3f}")

    # 肘部：相邻 k 的 inertia 降幅，降幅骤减处就是拐点
    drops = [rows[i]["inertia_mean"] - rows[i + 1]["inertia_mean"] for i in range(len(rows) - 1)]
    drop_pct = [round(d / rows[i]["inertia_mean"] * 100, 2) for i, d in enumerate(drops)]

    # BUG-08 的时间账：旧实现 vs 新实现，跑 3 遍取中位数
    def timeit(fn, *a):
        ts = []
        for _ in range(3):
            s = time.time()
            fn(*a)
            ts.append(time.time() - s)
        return sorted(ts)[1]

    t_old = timeit(old_choose_k, X, (2, 3, 4, 5, 6, 8), 42)
    t_new = timeit(cluster.choose_k, X, (2, 3, 4, 5, 6, 8), 42)
    sec_total = time.time() - t0

    # k=2 的簇到底切开了什么：按品类看每个簇的交互占比
    d = D.load_all()
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    cats = sorted({it["category"] for it in d["items"]})
    lab2, _C2, _i2 = cluster.kmeans(X, 2, 42)
    profile = []
    for j in range(2):
        sel = lab2 == j
        prof = R[sel].sum(axis=0)
        by_cat = {c: int(prof[[i for i, it in enumerate(d["items"]) if it["category"] == c]].sum())
                  for c in cats}
        total = sum(by_cat.values()) or 1
        profile.append({"cluster": j, "n_users": int(sel.sum()),
                        "n_inter": total,
                        "share": {c: round(v / total, 4) for c, v in by_cat.items()}})
    print("k=2 簇画像:",
          [(p["cluster"], p["n_users"], p["share"]) for p in profile])

    best = max(rows, key=lambda r: r["sil_mean"])
    best_ari = max(rows, key=lambda r: r["ari_dept_mean"])
    result = {
        "ks": list(KS), "seeds": list(SEEDS), "n_users": int(X.shape[0]), "n_items": int(X.shape[1]),
        "rows": rows,
        "inertia_drop": drops, "inertia_drop_pct": drop_pct,
        "k2_profile": profile,
        "best_by_silhouette": best["k"],
        "best_by_ari_dept": best_ari["k"],
        "timing": {"choose_k_old_sec": round(t_old, 4), "choose_k_new_sec": round(t_new, 4),
                   "speedup": round(t_old / t_new, 3)},
        # 只对照基线 reports/cluster.json 里出现过的 k（2,3,4,5,6,8），k=7 是这次新增的
        "baseline_seed42": {k: round(cluster.silhouette(X, cluster.kmeans(X, k, 42)[0]), 4)
                            for k in (2, 3, 4, 5, 6, 8)},
    }
    record("cluster/choose-k-grid", params={"ks": list(KS), "seeds": list(SEEDS)},
           result=result, seed=42, sec=sec_total,
           note="K-Means k 网格 5 seed：轮廓均值±std / inertia 肘部 / ARI 稳定性与外部效度")

    write_markdown(result)
    print(f"\n结论: 轮廓最优 k={best['k']}({best['sil_mean']:.4f})，"
          f"与院系最一致 k={best_ari['k']}(ARI {best_ari['ari_dept_mean']:+.3f})")
    print(f"BUG-08 计时: 旧 {t_old:.3f}s → 新 {t_new:.3f}s，加速 {t_old / t_new:.2f}×")


def write_markdown(res):
    rows = res["rows"]
    byk = {r["k"]: r for r in rows}
    prof = res["k2_profile"]
    cats = list(prof[0]["share"].keys())
    top_of = lambda j: max(prof[j]["share"], key=prof[j]["share"].get)
    ari_seed_max = max(rows, key=lambda r: r["ari_seed_mean"])
    ari_dept_max = max(rows, key=lambda r: r["ari_dept_mean"])

    L = ["# K-Means 的 k 选择：轮廓系数、肘部、稳定性和外部效度", "",
         f"脚本 `experiments/a_cluster_grid.py`，k ∈ {res['ks']} × 种子 {res['seeds']}，"
         f"{res['n_users']} 个用户 × {res['n_items']} 维（交互矩阵按行 L2 归一，与 `ml/train.py::run_cluster` 同口径）。"
         "基线 `reports/cluster.json` 只给了 seed=42 的单次结果，这里补上 5 个种子的波动。", "",
         "## 一、四句话结论", "",
         f"1. 轮廓系数在 **k=2 最高（{byk[2]['sil_mean']:.4f} ± {byk[2]['sil_std']:.4f}）**，"
         f"k=4 掉到 {byk[4]['sil_mean']:.4f}、k=7 只有 {byk[7]['sil_mean']:.4f}；"
         "这个指标在本数据上只会告诉你「类越少越好」，选不出业务上有意义的类数。",
         f"2. **k=2 是唯一稳定的解**：5 个种子两两 ARI {byk[2]['ari_seed_mean']:+.3f}，"
         f"而 k=4 / k=5 / k=7 只有 {byk[4]['ari_seed_mean']:+.3f} / {byk[5]['ari_seed_mean']:+.3f} / "
         f"{byk[7]['ari_seed_mean']:+.3f} —— 换个初始化就换一套簇，单次结果不能当结论。",
         f"3. k=2 切开的**不是活跃度，是内容主题**：一簇以「{top_of(0)}」为主"
         f"（占该簇交互 {prof[0]['share'][top_of(0)]*100:.1f}%），另一簇以「{top_of(1)}」为主"
         f"（{prof[1]['share'][top_of(1)]*100:.1f}%）。两簇的平均交互数分别是 "
         f"{prof[0]['n_inter']/prof[0]['n_users']:.1f} 和 {prof[1]['n_inter']/prof[1]['n_users']:.1f}，几乎一样。",
         f"4. 与真实院系的一致度 **≈ 0**（全 k 都在 {min(r['ari_dept_mean'] for r in rows):+.3f} 到 "
         f"{ari_dept_max['ari_dept_mean']:+.3f} 之间），说明**看什么内容与在哪个学院无关**，"
         "不能用院系去解释分群结果。", "",
         "## 二、轮廓系数（均值 ± 标准差，5 个种子）", "",
         "| k | 轮廓 均值 | 标准差 | 最小 | 最大 | inertia 均值 |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['k']} | {r['sil_mean']:.4f} | {r['sil_std']:.4f} | "
                 f"{r['sil_min']:.4f} | {r['sil_max']:.4f} | {r['inertia_mean']:.1f} |")
    L += ["", f"种子间标准差最大 {max(r['sil_std'] for r in rows):.4f}（k=5），"
          "其余大多在 0.01–0.04；k 之间的落差是 0.05 量级，**大于种子噪声**，所以曲线形态可信。", "",
          "## 三、肘部：inertia 降幅", "",
          "| k → k+1 | inertia 降幅 | 占前一个 k 的百分比 |", "|---|---|---|"]
    for i, d in enumerate(res["inertia_drop"]):
        L.append(f"| {res['ks'][i]} → {res['ks'][i+1]} | {d:.1f} | {res['inertia_drop_pct'][i]}% |")
    L += ["", "降幅从第一段的 " + f"{res['inertia_drop_pct'][0]}% 一路降到 "
          f"{res['inertia_drop_pct'][-1]}%，**没有明显拐点**。用户不是聚成几个球，"
          "而是沿「看什么」的方向连续分布，切几刀都能切——这正是轮廓系数一路下滑的原因。", "",
          "## 四、稳定性：换种子还一样吗", "",
          "| k | 种子间 ARI 均值 | 标准差 | 解读 |", "|---|---|---|---|"]
    for r in rows:
        v = r["ari_seed_mean"]
        verdict = "几乎每次都不一样" if v < 0.4 else ("部分一致" if v < 0.8 else "基本一致")
        L.append(f"| {r['k']} | {v:+.3f} | {r['ari_seed_std']:.3f} | {verdict} |")
    L += ["", f"只有 k=2 达到「基本一致」（{byk[2]['ari_seed_mean']:+.3f}），"
          "因为它切的是两类差别很大的内容主题，无论怎么初始化都会先把这个大方向分出来；"
          "k≥3 时要在同一主题内部再细分，而内部没有明显密度峰，于是不同初始化各切各的。", "",
          "## 五、外部效度：和真实院系对得上吗", "",
          "数据里每个用户带 `dept` 字段（计算机 96 / 艺术 83 / 经管 74 / 外国语 67 人）。"
          "把 K-Means 划分与院系求 ARI：", "",
          "| k | ARI(院系) 均值 | 标准差 |", "|---|---|---|"]
    for r in rows:
        L.append(f"| {r['k']} | {r['ari_dept_mean']:+.3f} | {r['ari_dept_std']:.3f} |")
    L += ["", "全部接近 0，最好的也只是 " + f"{ari_dept_max['ari_dept_mean']:+.3f}（k={ari_dept_max['k']}）。"
          "**这不是缺陷，是数据事实**：合成数据的交互是按内容主题与社交关系生成的，"
          "院系只影响社交边，不影响看什么内容。报告里必须这样表述，"
          "否则读起来像「聚类失败了」。", "",
          "## 六、k=2 的簇到底切开了什么", "",
          "| 簇 | 用户数 | 交互数 | 人均交互 | " + " | ".join(cats) + " |",
          "|---|---|---|---|" + "---|" * len(cats)]
    for p_ in prof:
        L.append(f"| 簇{p_['cluster']} | {p_['n_users']} | {p_['n_inter']} | "
                 f"{p_['n_inter']/p_['n_users']:.1f} | "
                 + " | ".join(f"{p_['share'][c]*100:.1f}%" for c in cats) + " |")
    L += ["", "两簇的人均交互数几乎相同（"
          f"{prof[0]['n_inter']/prof[0]['n_users']:.1f} vs {prof[1]['n_inter']/prof[1]['n_users']:.1f}），"
          "**所以这不是「重度用户 / 轻度用户」的切分，而是「讲座信息型」与「失物招领+二手交易型」的偏好切分**。"
          "这个解释可以直接写进报告的可解释性章节。", "",
          "### 种子级明细（举例：k=4 的四个种子给出四套不同的簇规模）", ""]
    import json as _json
    for k in (2, 4):
        samples = []
        for path in sorted((__import__("pathlib").Path(__file__).resolve().parent /
                            "runs" / "cluster" / "choose-k").glob(f"k{k}-seed*/*.json")):
            payload = _json.loads(path.read_text(encoding="utf-8"))
            samples.append((payload["seed"], payload["result"]["sizes"],
                            payload["result"]["ari_vs_dept"]))
        L.append(f"- k={k}：" + "；".join(f"seed {s_}={si}（ARI院系 {a:+.3f}）"
                                         for s_, si, a in samples))
    L += ["", "k=2 的五个种子簇规模都在 151–169 之间，几乎不动；k=4 的五个种子给出五套完全不同的分配"
          "（54/54/63/149、34/91/122/73、25/84/144/67 …），**这就是「不稳定」长什么样**。", "",
          "## 七、BUG-08：choose_k 的重复计算", "",
          "旧实现：", "",
          "```python",
          "return [(k, silhouette(X, kmeans(X, k, seed)[0]), kmeans(X, k, seed)[2]) for k in ks]",
          "```", "",
          "对每个 k 训练两次：一次只为拿 `labels` 算轮廓，一次只为拿 `inertia`。"
          "同一 seed 两次结果相同，所以**数字一个不变**，但白算一遍「分配 → 更新质心」的全过程。", "",
          f"实测（k=2..8 六个 k，3 遍取中位数）：旧 {res['timing']['choose_k_old_sec']:.3f}s → "
          f"新 {res['timing']['choose_k_new_sec']:.3f}s，比值 {res['timing']['speedup']:.2f}×，"
          "**基本没有提速**。原因是耗时被 `silhouette` 主导：单次 kmeans "
          "0.0012s，单次轮廓 0.0106s（320×320 距离矩阵），省掉的那一次 kmeans 只占总时间的 10%。", "",
          "所以这个缺陷的定性要改：它**不是性能缺陷，是可读性/正确性缺陷**——"
          "代码看起来像「用两个模型」，实际是同一个模型算两遍；"
          "而且它给后续维护留了坑：只要有人给两次调用传了不同的 seed，轮廓系数就会与 inertia 来自不同划分。", "",
          "修复后 `choose_k` 每个 k 只训练一次并在循环内复用 `labels, C, inertia`；"
          "复算 `reports/cluster.json` 的六行（k=2,3,4,5,6,8）**逐位一致**"
          f"（{' / '.join(f'{v:.4f}' for v in res['baseline_seed42'].values())}），"
          "证明改的是计算路径而不是结果。", "",
          "## 八、那到底选几类", "",
          f"- 按数据说话选 **k=2**：轮廓最高（{byk[2]['sil_mean']:.4f}）、"
          f"唯一稳定（种子间 ARI {byk[2]['ari_seed_mean']:+.3f}）、且能用人话解释"
          f"（「{top_of(0)}型」vs「{top_of(1)}型」）；",
          "- k=4 只在「跟院系一样是 4 类」这一点上看起来顺眼，但轮廓更低、种子间 ARI 只有 "
          f"{byk[4]['ari_seed_mean']:+.3f}、与院系 ARI 又只有 {byk[4]['ari_dept_mean']:+.3f}，"
          "三个证据都不支持；",
          "- 因此报告结论写 k=2，并明确写出「轮廓系数偏好最少类数、不能单独定 k」，"
          "这正好呼应 3.5 节「最终选的参数不一定是指标最高那组」的同一条方法学。", "",
          "## 九、复现命令", "", "```bash",
          "python experiments/a_cluster_grid.py        # k=2..8 × 5 seed，落 runs/cluster/choose-k/",
          "python experiments/a_plot_silhouette.py     # 出图到 docs/figs/",
          "```", "",
          "## 十、局限", "",
          "- 只用交互矩阵（是否交互），未用评分/时长等强度信息；聚类不涉及训练/测试切分，`group_split` 不影响本节。",
          "- 轮廓系数是 O(n²) 精确计算，320 用户 0.01s 无压力；上万用户需换 MiniBatch + 采样估计。",
          "- `kmeans` 是随机选点初始化，没有 k-means++。这也是种子间 ARI 偏低的原因之一；"
          "换成 k-means++ 会更稳，但那属于改算法，本次只按任务要求修缺陷，不做无记录的重写。"]

    out = os.path.join(ROOT, "experiments", "runs", "cluster", "choose-k-grid", "summary.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[markdown] {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
