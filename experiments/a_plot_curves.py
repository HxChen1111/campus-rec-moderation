"""把 logreg 网格的收敛历史画成图, 输出到 docs/figs/。

三张图:
  fig_logreg_convergence.png  固定 l2=0.01, 5 个 lr 的 train/val 损失曲线
  fig_logreg_grid_f1.png      lr × l2 的 Macro-F1 热力图(epochs=800)
  fig_logreg_epoch_slice.png  代表配置在 epochs=100/400/800 三个切点上的 F1

数据只从 experiments/runs/supervised/logreg-grid/ 里的 json 读, 不重新训练,
保证图和提交的实验结果严格对应。

用法: python3 experiments/a_plot_curves.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib import font_manager      # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "experiments", "runs", "supervised", "logreg-grid")
FIGS = os.path.join(ROOT, "docs", "figs")

# 中文标签用系统自带黑体, 缺字体时自动退化成英文标签
for _cand in ["PingFang SC", "Heiti SC", "STHeiti", "Arial Unicode MS"]:
    try:
        font_manager.findfont(_cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_cand]
        plt.rcParams["axes.unicode_minus"] = False
        CJK = True
        break
    except Exception:
        CJK = False
if not CJK:
    plt.rcParams["axes.unicode_minus"] = False


def t(cn, en):
    """有中文字体用中文, 没有就用英文, 避免图上出现方块。"""
    return cn if CJK else en


def load_runs():
    """每个 tag 目录取最新那份 json。"""
    out = {}
    for path in glob.glob(os.path.join(RUNS, "*", "*.json")):
        tag = os.path.basename(os.path.dirname(path))
        if tag.startswith("lr") is False:
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        key = (data["params"]["lr"], data["params"]["l2"], data["params"]["epochs"])
        if key not in out or path > out[key]["__path"]:
            data["__path"] = path
            out[key] = data
    return out


def fig_convergence(runs):
    """固定 l2=0.01, 看 5 个 lr 的收敛差异。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    colors = plt.cm.viridis([0.1, 0.3, 0.5, 0.7, 0.9])
    for (lr, l2, ep), data in sorted(runs.items()):
        if l2 != 0.01 or ep != 800:
            continue
        h = data["result"]["history"]
        e = [r["epoch"] for r in h]
        c = colors[[0.05, 0.1, 0.2, 0.5, 1.0].index(lr)]
        axes[0].plot(e, [r["train_loss"] for r in h], color=c, label=f"lr={lr}")
        axes[1].plot(e, [r["val_loss"] for r in h], color=c, label=f"lr={lr}")
    axes[0].set_title(t("训练损失", "train loss"))
    axes[1].set_title(t("测试损失", "val loss"))
    for ax in axes:
        ax.set_xlabel(t("训练轮数 epoch", "epoch"))
        ax.set_ylabel(t("交叉熵损失（对数轴）", "cross-entropy loss (log)"))
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.legend(title="l2=0.01", fontsize=8)
    fig.suptitle(t("逻辑回归收敛过程（l2=0.01，716 条训练样本）：lr≤0.2 平稳收敛，lr=0.5 与 1.0 剧烈震荡\n"
                   "根因：梯度按样本求和、未除以样本数，名义 lr 被放大 716 倍",
                   "Logistic regression convergence, l2=0.01 (gradient summed over 716 samples)"),
                 fontsize=10.5)
    fig.tight_layout()
    p = os.path.join(FIGS, "fig_logreg_convergence.png")
    fig.savefig(p, dpi=160)
    plt.close(fig)
    print("[fig]", os.path.relpath(p, ROOT))


def fig_grid_heatmap(runs):
    """lr × l2 的 Macro-F1 热力图，epochs=800。"""
    lrs = sorted({k[0] for k in runs})
    l2s = sorted({k[1] for k in runs})
    M = [[float("nan")] * len(l2s) for _ in lrs]
    for (lr, l2, ep), data in runs.items():
        if ep != 800:
            continue
        M[lrs.index(lr)][l2s.index(l2)] = data["result"]["macro_f1"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0.45, vmax=0.9, aspect="auto")
    ax.set_xticks(range(len(l2s)))
    ax.set_xticklabels([str(v) for v in l2s])
    ax.set_yticks(range(len(lrs)))
    ax.set_yticklabels([str(v) for v in lrs])
    ax.set_xlabel("l2")
    ax.set_ylabel(t("学习率 lr", "learning rate lr"))
    for i in range(len(lrs)):
        for j in range(len(l2s)):
            v = M[i][j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9)
    ax.set_title(t("Macro-F1 热力图（epochs=800）", "Macro-F1 grid (epochs=800)"))
    fig.colorbar(im, ax=ax, label="Macro-F1")
    fig.tight_layout()
    p = os.path.join(FIGS, "fig_logreg_grid_f1.png")
    fig.savefig(p, dpi=160)
    plt.close(fig)
    print("[fig]", os.path.relpath(p, ROOT))


def fig_epoch_slice(runs):
    """三个有代表性的配置在 100/400/800 轮上的 F1，说明「多训没用」。"""
    picks = [(0.05, 0.1), (0.5, 0.01), (1.0, 0.1)]
    eps = [100, 400, 800]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for lr, l2 in picks:
        ys = []
        for ep in eps:
            data = runs.get((lr, l2, ep))
            ys.append(data["result"]["macro_f1"] if data else float("nan"))
        ax.plot(eps, ys, marker="o", label=f"lr={lr}, l2={l2}")
    ax.set_xticks(eps)
    ax.set_xlabel(t("训练轮数 epoch", "epoch"))
    ax.set_ylabel("Macro-F1")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title(t("同一配置多训 8 倍轮数的收益（很小）", "Effect of epochs budget"))
    fig.tight_layout()
    p = os.path.join(FIGS, "fig_logreg_epoch_slice.png")
    fig.savefig(p, dpi=160)
    plt.close(fig)
    print("[fig]", os.path.relpath(p, ROOT))


def main():
    os.makedirs(FIGS, exist_ok=True)
    runs = load_runs()
    print(f"读到 {len(runs)} 组配置")
    if not runs:
        raise SystemExit("没有找到网格结果，先跑 experiments/a_grid_logreg.py")
    fig_convergence(runs)
    fig_grid_heatmap(runs)
    fig_epoch_slice(runs)


if __name__ == "__main__":
    main()