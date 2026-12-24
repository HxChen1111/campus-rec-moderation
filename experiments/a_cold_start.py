"""A 线实验: 冷启动四种兜底方案对比(任务书 3.2 最后一块, 12/24 卡)。

要回答一件事: 20 个冷启动用户(train 交互 < 3)的 P@10 只有 0.022, 换四种做法能救回多少?
并且解释清楚「为什么社交正则天然救不了冷启动」——这是本实验最该写进报告的一句判断。

四个方案(同一留出集、同一超参、各 5 个切分种子, 非冷用户一律用 SocialMF 不动):
  1. plain   纯 SocialMF(已修 BUG-01)
  2. init    社交传播初始化: 冷用户 P_i 直接设为社交邻居的加权均值(等价于把传播一次跑到位)
  3. popular 热度兜底: 冷用户改用 R_train 的列和排序(同一候选池, 仍排除已交互)
  4. mix     混合 0.5*社交 + 0.3*热度 + 0.2*类目, 三项各自 min-max 到 [0,1] 再加权

口径与 `ml/train.py::run_recommend` / `experiments/a_recommend.py` 一致:
按用户 8:2 留出, 候选池排除训练集已交互, k=10, 冷启动阈值 train 交互 < 3。
冷启动只有 20 人 × 10 位 = 200 格, 分辨率 0.005, 所以每个方案都报逐种子配对差, 不只报均值。

用法:
  python experiments/a_cold_start.py                    # 5 个种子, 约 30 秒
  python experiments/a_cold_start.py --seeds 42         # 单种子自查
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import recommend as RC                      # noqa: E402
from experiments.runner import record       # noqa: E402
from experiments.a_recommend import BASE, build, leave_out  # noqa: E402

COLD_MIN = 3          # train 交互少于 3 的用户算冷启动, 与 ml/recommend.py 一致
K = 10
MIX = {"social": 0.5, "popular": 0.3, "category": 0.2}


class SocialMFInitCold(RC.SocialMF):
    """方案 2: 训练前把冷用户的 P_i 设成社交邻居均值, 其余与 SocialMF 完全相同。

    为什么不是"再加一条正则": 社交正则每轮只按 lr*alpha 走一小步, 冷用户又没有交互梯度,
    40 轮下来向量仍旧停在随机初始化的邻域里。直接把邻居均值当初始值,
    等于把"传播"一次跑到收敛, 差别就在这里。
    """

    def __init__(self, cold_idx, **kw):
        super().__init__(**kw)
        self.cold_idx = list(cold_idx)

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))

        # 关键一步: 冷用户用邻居均值初始化(邻居全是随机初始值也行, 关键是同一个落点)
        for i in self.cold_idx:
            deg = W[i].sum()
            if deg > 0:
                self.P_[i] = (W[i][:, None] * self.P_).sum(axis=0) / deg

        D = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                if D[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] -= self.lr * self.alpha * diff
        return self


def _minmax(v, mask):
    """把 v 在 mask 指定的位置上 min-max 到 [0,1]; 全相等时返回全 0。"""
    out = np.zeros_like(v, dtype=float)
    vals = v[mask]
    if vals.size == 0:
        return out
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo < 1e-12:
        return out
    out[mask] = (vals - lo) / (hi - lo)
    return out


def cold_stats(Rtr, W, cold, cats, n_cat):
    """冷用户的社交度分布 + 邻居交互量, 用来支撑"正则为何失效"的论证。"""
    deg = W.sum(axis=1)                      # 社交权重行和 (归一化后的权值, 不是邻居个数)
    nbr = (W > 0).sum(axis=1)                # 真正的邻居个数
    inter = (Rtr > 0).sum(axis=1)
    cold_deg = deg[cold]
    cold_nbr = nbr[cold]
    cold_inter = inter[cold]
    # 每位冷用户的邻居人均交互数: 邻居本身越冷, 能传播的信息越少
    neigh_inter = []
    for i in cold:
        nb = np.where(W[i] > 0)[0]
        neigh_inter.append(float(inter[nb].mean()) if len(nb) else 0.0)
    shrink = float(BASE.get("lr", 0.01) * BASE["alpha"] * float(deg[cold].mean()))
    return {
        "n_cold": int(len(cold)),
        "deg_cold": [round(float(x), 3) for x in cold_deg],
        "deg_cold_mean": round(float(cold_deg.mean()), 3),
        "deg_all_mean": round(float(deg.mean()), 3),
        "deg_zero": int((cold_deg == 0).sum()),
        "deg_le1": int((cold_deg <= 1).sum()),
        "nbr_cold": [int(x) for x in cold_nbr],
        "nbr_cold_mean": round(float(cold_nbr.mean()), 3),
        "nbr_all_mean": round(float(nbr.mean()), 3),
        "nbr_zero": int((cold_nbr == 0).sum()),
        "reg_shrink_per_epoch": round(shrink, 5),
        "reg_shrink_after_epochs": round(1 - (1 - shrink) ** BASE["epochs"], 4),
        "inter_cold": [int(x) for x in cold_inter],
        "neigh_inter_mean": round(float(np.mean(neigh_inter)), 2),
        "neigh_inter_all_mean": round(float(inter.mean()), 2),
        # 正则项每轮对冷用户的实际步长上限: lr*alpha*sum_j W_ij*(P_i-P_j)
        "reg_chain_steps": int(len(cold)) * BASE["epochs"],
    }


def category_share(Rtr, W, i, cats, n_cat):
    """冷用户 i 的类目偏好: 社交邻居在训练集里各类目的占比; 无邻居则退回全局占比。"""
    base = Rtr[np.where(W[i] > 0)[0]] if (W[i] > 0).any() else Rtr
    tot = base.sum()
    if tot <= 0:
        return np.full(n_cat, 1.0 / n_cat)
    return np.array([base[:, cats == c].sum() for c in range(n_cat)], dtype=float) / tot


def run_seed(seed, R, W, cats, n_cat):
    Rtr, Rte = leave_out(R, BASE["ratio"], seed)
    cold = np.where((Rtr > 0).sum(axis=1) < COLD_MIN)[0]
    pop = Rtr.sum(axis=0).astype(float)

    # 方案 1: 纯 SocialMF
    plain = RC.SocialMF(k=BASE["k"], epochs=BASE["epochs"], lam=BASE["lam"],
                        alpha=BASE["alpha"], seed=BASE["model_seed"]).fit(Rtr, W)
    S1 = plain.score(Rtr)

    # 方案 2: 社交传播初始化
    init = SocialMFInitCold(cold_idx=cold, k=BASE["k"], epochs=BASE["epochs"],
                            lam=BASE["lam"], alpha=BASE["alpha"],
                            seed=BASE["model_seed"]).fit(Rtr, W)
    S2 = init.score(Rtr)

    # 方案 3: 热度兜底(只换冷用户那几行)
    S3 = S1.copy()
    S3[cold] = np.tile(pop, (len(cold), 1))

    # 方案 4: 混合(三项各自 min-max 到 [0,1] 再加权)
    S4 = S1.copy()
    for i in cold:
        mask = Rtr[i] == 0
        soc = _minmax(S1[i], mask)
        hot = _minmax(pop, mask)
        share = category_share(Rtr, W, i, cats, n_cat)
        cat = np.array([share[c] for c in cats], dtype=float)
        cat = _minmax(cat, mask) if (cat[mask].max() - cat[mask].min()) > 1e-12 else cat * 0
        S4[i] = MIX["social"] * soc + MIX["popular"] * hot + MIX["category"] * cat

    schemes = {"plain": S1, "init": S2, "popular": S3, "mix": S4}
    out = {}
    for name, S in schemes.items():
        cp, nc = RC.cold_start_users(Rtr, Rte, S, K)
        p = RC.precision_at_k(Rtr, Rte, S, K)
        out[name] = {"cold_p@10": round(float(cp), 4), "cold_hits": int(round(cp * nc * K)),
                     "cold_users": int(nc), "p@10_all": round(float(p), 4)}

    # 方案 2 与方案 1 的冷用户向量差: 初始化到底改了多少
    drift = []
    for i in cold:
        a, b = plain.P_[i], init.P_[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        drift.append(float(a @ b / (na * nb + 1e-12)))
    out["_cos_plain_vs_init"] = round(float(np.mean(drift)), 4)
    return out, cold, Rtr, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,7,17,27,37")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]

    d, R, W = build()
    cat_names = sorted({it.get("category", "") for it in d["items"]})
    cat_id = {c: n for n, c in enumerate(cat_names)}
    cats = np.array([cat_id[it.get("category", "")] for it in d["items"]])

    print(f"R = {R.shape}, 交互 {int(R.sum())}, 冷启动阈值 train 交互 < {COLD_MIN}")
    print(f"切分种子 {seeds}")

    t0 = time.time()
    rows, stats = [], None
    for seed in seeds:
        out, cold, Rtr, Wn = run_seed(seed, R, W, cats, len(cat_names))
        if stats is None:
            stats = cold_stats(Rtr, Wn, cold, cats, len(cat_names))
        rows.append(dict(seed=seed, **out))
        print(f"  seed {seed:>2}: " + "  ".join(
            f"{k} {out[k]['cold_p@10']:.4f}" for k in ("plain", "init", "popular", "mix")))

    names = ["plain", "init", "popular", "mix"]
    agg = {}
    for n in names:
        vals = np.array([r[n]["cold_p@10"] for r in rows])
        agg[n] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std()), 4),
                  "min": round(float(vals.min()), 4), "max": round(float(vals.max()), 4),
                  "hits_total": int(sum(r[n]["cold_hits"] for r in rows))}
    # 逐种子配对差(相对 plain), 比均值更有说服力: 冷启动只有 200 格, 分辨率 0.005
    for n in names[1:]:
        diffs = [round(r[n]["cold_p@10"] - r["plain"]["cold_p@10"], 4) for r in rows]
        agg[n]["paired_vs_plain"] = diffs
        agg[n]["wins"] = int(sum(1 for x in diffs if x > 0))
        agg[n]["ties"] = int(sum(1 for x in diffs if x == 0))

    sec = time.time() - t0
    print(f"\n均值(5 种子): " + "  ".join(f"{n} {agg[n]['mean']:.4f}±{agg[n]['std']:.4f}" for n in names))

    record(name="recommend/cold-start",
           params={"seeds": seeds, "k": K, "cold_min": COLD_MIN, **BASE, "mix": MIX,
                   "category_names": cat_names},
           result={"rows": rows, "summary": agg, "cold_stats": stats,
                   "note": "四方案只改冷用户行, 非冷用户一律 SocialMF, 因此 p@10_all 应四方案相同"},
           seed=seeds[0], sec=sec,
           note="冷启动四方案对比: 纯 SocialMF / 社交传播初始化 / 热度兜底 / 混合")
    print(f"用时 {sec:.1f}s")


if __name__ == "__main__":
    main()
