"""A 线 12/21: 把 K-Means 的 k 网格画成三张图(读 json, 不重新训练)。

    python experiments/a_plot_silhouette.py
    → docs/figs/fig_kmeans_silhouette.png   轮廓系数均值±标准差 + inertia 双轴
    → docs/figs/fig_kmeans_stability.png     种子间 ARI 与「与院系 ARI」
    → docs/figs/fig_kmeans_cluster_profile.png  k=2 两簇的品类构成
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "docs", "figs")
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "STHeiti", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def load_grid():
    paths = sorted(glob.glob(os.path.join(ROOT, "experiments", "runs", "cluster",
                                          "choose-k-grid", "*.json")))
    if not paths:
        sys.exit("没找到网格结果，先跑 python experiments/a_cluster_grid.py")
    return json.load(open(paths[-1], encoding="utf-8"))["result"]


def fig_silhouette(res):
    from matplotlib.lines import Line2D

    ks = res["ks"]
    sil = [r["sil_mean"] for r in res["rows"]]
    err = [r["sil_std"] for r in res["rows"]]
    inr = [r["inertia_mean"] for r in res["rows"]]

    fig, ax1 = plt.subplots(figsize=(7.4, 4.4))
    ax1.errorbar(ks, sil, yerr=err, marker="o", capsize=4, color="#1f77b4")
    ax1.set_xlabel("k（分群数）")
    ax1.set_ylabel("轮廓系数（5 seed 均值±标准差）", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.axhline(0, color="grey", lw=0.6, ls=":")
    ax1.set_ylim(-0.02, max(sil) * 1.45)
    best = int(np.argmax(sil))
    ax1.annotate(f"k={ks[best]} 最高 {sil[best]:.4f}（标准差 {err[best]:.4f}）",
                 xy=(ks[best], sil[best]),
                 xytext=(ks[best] + 1.2, sil[best] * 1.22),
                 arrowprops=dict(arrowstyle="->", color="#1f77b4"), color="#1f77b4", fontsize=9)

    ax2 = ax1.twinx()
    ax2.plot(ks, inr, marker="s", ls="--", color="#ff7f0e")
    ax2.set_ylabel("inertia（簇内平方和）", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")

    handles = [Line2D([], [], color="#1f77b4", marker="o", label="轮廓系数（均值±标准差）"),
               Line2D([], [], color="#ff7f0e", marker="s", ls="--", label="inertia（簇内平方和）")]
    ax1.legend(handles=handles, loc="upper right", fontsize=9)
    ax1.set_title("K-Means：k=2 轮廓最高，之后在 0.05–0.11 之间波动")
    fig.tight_layout()
    out = os.path.join(FIGS, "fig_kmeans_silhouette.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"[fig] {os.path.relpath(out, ROOT)}")


def fig_stability(res):
    ks = res["ks"]
    ari_seed = [r["ari_seed_mean"] for r in res["rows"]]
    ari_seed_std = [r["ari_seed_std"] for r in res["rows"]]
    ari_dept = [r["ari_dept_mean"] for r in res["rows"]]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.errorbar(ks, ari_seed, yerr=ari_seed_std, marker="o", capsize=4,
                color="#2ca02c", label="种子间 ARI（换初始化还一样吗）")
    ax.plot(ks, ari_dept, marker="^", ls="--", color="#d62728",
            label="与院系标签的 ARI（外部效度）")
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.axhspan(0.8, 1.0, color="#2ca02c", alpha=0.08)
    ax.text(2.05, 0.84, "基本一致（ARI ≥ 0.8）", color="#2ca02c", fontsize=9)
    ax.set_xlabel("k（分群数）")
    ax.set_ylabel("调整兰德指数 ARI")
    ax.set_ylim(-0.15, 1.05)
    ax.set_title("只有 k=2 稳定；与院系全部接近 0")
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    out = os.path.join(FIGS, "fig_kmeans_stability.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"[fig] {os.path.relpath(out, ROOT)}")


def fig_profile(res):
    prof = res["k2_profile"]
    cats = list(prof[0]["share"].keys())
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(cats))
    w = 0.38
    for i, p in enumerate(prof):
        vals = [p["share"][c] * 100 for c in cats]
        ax.bar(x + (i - 0.5) * w, vals, w, label=f"簇{p['cluster']}（{p['n_users']} 人，"
                                                f"人均 {p['n_inter']/p['n_users']:.1f} 次交互）")
        for xi, v in zip(x + (i - 0.5) * w, vals):
            ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("该簇交互占比 (%)")
    ax.set_ylim(0, 50)
    ax.set_title("k=2 切的是内容主题，不是活跃度")
    ax.legend(fontsize=9, loc="upper right", ncol=1, framealpha=0.95)
    fig.tight_layout()
    out = os.path.join(FIGS, "fig_kmeans_cluster_profile.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"[fig] {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    os.makedirs(FIGS, exist_ok=True)
    res = load_grid()
    fig_silhouette(res)
    fig_stability(res)
    fig_profile(res)
