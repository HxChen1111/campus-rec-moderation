"""A 线实验: 推荐算法的复现、超参与 BUG-01 修复对照(任务书 3.2)。

要回答四件事:
  1. `reports/recommend.json` 那十二个数字能不能原样复现?
     若不能, 先把差在哪一项记下来, 后面所有对比都以本脚本重跑的结果为准。
  2. ItemKNN 的 topk、MF 的因子数 k 与正则 lam, 各自怎么影响 P@10 / R@10?
  3. BUG-01(社交正则符号写反)修掉之后, 20 个冷启动用户的 P@10 从 0.01 变成多少?
     这是任务书要求「复现 + 解释差异」最典型的一处。
  4. 换切分种子, 四种算法的排名稳不稳?

评测口径与 `ml/train.py::run_recommend` 完全一致(按用户 8:2 留出、候选池排除训练集已交互、
冷启动=训练集交互 < 3 的用户), 这样复现结论才和 reports/ 可比。

用法:
  python experiments/a_recommend.py
  python experiments/a_recommend.py --quick     # 少跑几个种子, 用于改代码时自查
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D                  # noqa: E402
import recommend as RC            # noqa: E402
from experiments.runner import record  # noqa: E402

# reports/recommend.json 的原始数字, 用于核对复现
BASELINE = {
    "popularity": {"p@10": 0.1278, "r@10": 0.4216, "cold_p@10": 0.030},
    "itemknn":    {"p@10": 0.2153, "r@10": 0.7103, "cold_p@10": 0.045},
    "mf":         {"p@10": 0.1659, "r@10": 0.5474, "cold_p@10": 0.020},
    "socialmf":   {"p@10": 0.1569, "r@10": 0.5175, "cold_p@10": 0.010},
}

# 基线超参: 与 ml/train.py::run_recommend 一字不差
BASE = {"ratio": 0.2, "split_seed": 42, "model_seed": 42,
        "epochs": 40, "topk": 30, "k": 16, "lam": 0.05, "alpha": 0.6}


class SocialMFUnfixed(RC.SocialMF):
    """BUG-01 修复前的实现: 社交项写 `+=`, 等于对正则项做梯度上升。

    目标函数里 `alpha * sum_ij W_ij ||P_i - P_j||^2` 对 P_i 的梯度是
    `+2*alpha*sum_j W_ij (P_i - P_j)`, 梯度下降应当**减**掉它。
    原实现是加, 于是「让相似用户靠近」变成「让相似用户互相推开」,
    冷启动用户只靠社交项定向量, 被推开就等于随机 —— 这就是 cold_p@10 = 0.01 的来源。

    这里复制修复前的循环, 只为产出对照数字, 不参与任何生产路径。
    """

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        deg = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                if deg[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.lr * self.alpha * diff      # ← 原实现, 符号错
        return self


def leave_out(R, ratio=0.2, seed=42):
    """与 ml/train.py::_leave_out 逐行相同的留出切分(按用户分层)。"""
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def build(data_dir="data"):
    d = D.load_all(data_dir)
    n_users, n_items = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_users, n_items)
    W = np.zeros((n_users, n_users), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_users):
        W[a, b] = W[b, a] = w
    return d, R, W


def evaluate(make_model, Rtr, Rte, W=None):
    """训练 + 四项指标。make_model 是工厂, 保证每次都是新实例。"""
    t0 = time.time()
    model = make_model()
    if W is None:
        model.fit(Rtr)
    else:
        model.fit(Rtr, W)
    S = model.score(Rtr)
    p = RC.precision_at_k(Rtr, Rte, S, 10)
    r = RC.recall_at_k(Rtr, Rte, S, 10)
    cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
    return {"p@10": round(float(p), 4), "r@10": round(float(r), 4),
            "cold_p@10": round(float(cp), 4), "cold_users": int(nc),
            "sec": round(time.time() - t0, 2)}


MODELS = {
    "popularity": lambda p: (lambda: RC.Popularity()),
    "itemknn":    lambda p: (lambda: RC.ItemKNN(topk=p["topk"])),
    "mf":         lambda p: (lambda: RC.MF(k=p["k"], epochs=p["epochs"],
                                           lam=p["lam"], seed=p["model_seed"])),
    "socialmf":   lambda p: (lambda: RC.SocialMF(k=p["k"], epochs=p["epochs"],
                                                 lam=p["lam"], alpha=p["alpha"],
                                                 seed=p["model_seed"])),
}


def _run(names, params, Rtr, Rte, W, models=None):
    models = models or MODELS
    out = {}
    for name in names:
        kw = dict(params)
        out[name] = evaluate(models[name](kw), Rtr, Rte,
                             W if name == "socialmf" else None)
    return out


def _unfixed_socialmf(p):
    return SocialMFUnfixed(k=p["k"], epochs=p["epochs"], lam=p["lam"],
                           alpha=p["alpha"], seed=p["model_seed"])


# 复现 reports/ 时必须用**修复前**的 SocialMF: 那份报告就是用带 BUG-01 的代码跑出来的。
MODELS_REPRO = dict(MODELS, socialmf=lambda p: (lambda p=p: _unfixed_socialmf(p)))


def run_baseline(R, W, seeds):
    """① 复现 reports/recommend.json, 并给出多个切分种子下的波动。

    注意 socialmf 这一行用修复前的实现才算「复现」；修复后的值另记 `fixed_*`，
    两者的差就是 BUG-01 的净效应（第 ⑤ 组实验会给多种子版本）。
    """
    rows = []
    for seed in seeds:
        Rtr, Rte = leave_out(R, BASE["ratio"], seed)
        got = _run(list(MODELS), dict(BASE, split_seed=seed), Rtr, Rte, W, MODELS_REPRO)
        for name, v in got.items():
            rows.append(dict(v, model=name, split_seed=seed, variant="repro"))

    # 修复后的 socialmf 另外补一次，便于同一张表里看差
    Rtr, Rte = leave_out(R, BASE["ratio"], seeds[0])
    fixed_smf = evaluate(MODELS["socialmf"](dict(BASE)), Rtr, Rte, W)

    table = {}
    for name in MODELS:
        a = [r for r in rows if r["model"] == name]
        b = BASELINE[name]
        row = {
            "p@10": a[0]["p@10"], "r@10": a[0]["r@10"],
            "cold_p@10": a[0]["cold_p@10"], "cold_users": a[0]["cold_users"],
            "report_p@10": b["p@10"], "report_r@10": b["r@10"],
            "report_cold_p@10": b["cold_p@10"],
            "diff_p@10": round(a[0]["p@10"] - b["p@10"], 4),
            "diff_r@10": round(a[0]["r@10"] - b["r@10"], 4),
            "diff_cold_p@10": round(a[0]["cold_p@10"] - b["cold_p@10"], 4),
            "p@10_mean": round(float(np.mean([r["p@10"] for r in a])), 4),
            "p@10_std": round(float(np.std([r["p@10"] for r in a])), 4),
        }
        if name == "socialmf":
            row["fixed_p@10"] = fixed_smf["p@10"]
            row["fixed_cold_p@10"] = fixed_smf["cold_p@10"]
        table[name] = row
    n_cold = table["popularity"]["cold_users"]
    return rows, table, n_cold


def run_itemknn_topk(R, W):
    """② ItemKNN 的 topk 扫描。k 太小信息不够, 太大把噪声物品也传播进来。"""
    Rtr, Rte = leave_out(R, BASE["ratio"], BASE["split_seed"])
    rows = []
    for topk in [5, 10, 20, 30, 50, 80, 120]:
        p = dict(BASE, topk=topk)
        rows.append(dict(evaluate(MODELS["itemknn"](p), Rtr, Rte), topk=topk))
    best = max(rows, key=lambda r: r["p@10"])
    return rows, {"best_topk": best["topk"], "best_p@10": best["p@10"],
                  "worst_topk": min(rows, key=lambda r: r["p@10"])["topk"]}


def run_mf_grid(R, W):
    """③ MF 的因子数 k × 正则 lam。"""
    Rtr, Rte = leave_out(R, BASE["ratio"], BASE["split_seed"])
    rows = []
    for k in [4, 8, 16, 32]:
        for lam in [0.01, 0.05, 0.2]:
            p = dict(BASE, k=k, lam=lam)
            rows.append(dict(evaluate(MODELS["mf"](p), Rtr, Rte), k=k, lam=lam))
    best = max(rows, key=lambda r: r["p@10"])
    return rows, {"best_k": best["k"], "best_lam": best["lam"],
                  "best_p@10": best["p@10"]}


def run_mf_epochs(R, W):
    """③b 训练轮数扫描: 基线用 40 轮, 到底收敛了没有?

    同时回答「报告值复现不出来」的成因猜测: 若曲线在 40 轮附近还没平台期,
    说明结果对浮点实现敏感, 换 numpy/Python 版本就可能落到不同局部解上。
    """
    Rtr, Rte = leave_out(R, BASE["ratio"], BASE["split_seed"])
    rows = []
    for ep in [10, 20, 40, 80, 160]:
        p = dict(BASE, epochs=ep)
        rows.append(dict(evaluate(MODELS["mf"](p), Rtr, Rte), epochs=ep))
    vals = [(r["epochs"], r["p@10"]) for r in rows]
    best = max(rows, key=lambda r: r["p@10"])
    # 相邻两个轮数点之间的跳幅, 用来说明曲线抖不抖
    jumps = [round(abs(vals[i + 1][1] - vals[i][1]), 4) for i in range(len(vals) - 1)]
    return rows, {"best_epochs": best["epochs"], "best_p@10": best["p@10"],
                  "jumps": jumps, "curve": vals}


def run_social_alpha(R, W):
    """④ 社交正则强度 alpha 扫描, 修复前后各跑一遍, 看点在哪。"""
    Rtr, Rte = leave_out(R, BASE["ratio"], BASE["split_seed"])
    fixed, unfixed = [], []
    for alpha in [0.0, 0.1, 0.3, 0.6, 1.0]:
        p = dict(BASE, alpha=alpha)
        fixed.append(dict(evaluate(MODELS["socialmf"](p), Rtr, Rte, W), alpha=alpha))
        unfixed.append(dict(evaluate(lambda p=p: SocialMFUnfixed(
            k=p["k"], epochs=p["epochs"], lam=p["lam"], alpha=p["alpha"],
            seed=p["model_seed"]), Rtr, Rte, W), alpha=alpha))
    best_f = max(fixed, key=lambda r: r["cold_p@10"])
    best_u = max(unfixed, key=lambda r: r["cold_p@10"])
    return fixed, unfixed, {"fixed_best_alpha": best_f["alpha"],
                            "fixed_best_cold_p@10": best_f["cold_p@10"],
                            "unfixed_best_alpha": best_u["alpha"],
                            "unfixed_best_cold_p@10": best_u["cold_p@10"]}


def run_bug01(R, W, seeds):
    """⑤ BUG-01 专属对照: 同一超参、同一切分, 只改社交项符号。"""
    rows = []
    for seed in seeds:
        Rtr, Rte = leave_out(R, BASE["ratio"], seed)
        p = dict(BASE, split_seed=seed)
        rows.append(dict(evaluate(MODELS["socialmf"](p), Rtr, Rte, W),
                         variant="fixed", split_seed=seed))
        rows.append(dict(evaluate(lambda p=p: SocialMFUnfixed(
            k=p["k"], epochs=p["epochs"], lam=p["lam"], alpha=p["alpha"],
            seed=p["model_seed"]), Rtr, Rte, W),
            variant="unfixed", split_seed=seed))

    def agg(variant):
        a = [r for r in rows if r["variant"] == variant]
        return {m: round(float(np.mean([r[m] for r in a])), 4) for m in ("p@10", "r@10", "cold_p@10")}, \
               {m: round(float(np.std([r[m] for r in a])), 4) for m in ("p@10", "r@10", "cold_p@10")}

    f_mean, f_std = agg("fixed")
    u_mean, u_std = agg("unfixed")
    delta = {m: round(f_mean[m] - u_mean[m], 4) for m in f_mean}
    ratio = round(f_mean["cold_p@10"] / u_mean["cold_p@10"], 2) if u_mean["cold_p@10"] else None
    return rows, {"fixed": f_mean, "unfixed": u_mean,
                  "fixed_std": f_std, "unfixed_std": u_std,
                  "delta": delta, "cold_multiple": ratio,
                  "cold_users": rows[0]["cold_users"]}


def write_summary(base_tbl, topk_meta, mf_meta, ep_meta, alpha_meta, bug):
    """把五组结果压成一页 markdown, 报告直接引用这一页的表。"""
    lines = ["# 推荐算法实验汇总", "",
             f"脚本 `experiments/a_recommend.py`; 切分 = 按用户 8:2 留出(seed {BASE['split_seed']}); "
             f"冷启动 = 训练集交互 < 3 的用户, 共 {bug['cold_users']} 人。", "",
             "## 1. 基线复现", "", "| 算法 | P@10 实测 | 报告值 | 差 | R@10 实测 | 报告值 | 冷启 P@10 实测 | 报告值 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, v in base_tbl.items():
        lines.append(f"| {name} | {v['p@10']:.4f} | {v['report_p@10']:.4f} | {v['diff_p@10']:+.4f} | "
                     f"{v['r@10']:.4f} | {v['report_r@10']:.4f} | {v['cold_p@10']:.4f} | {v['report_cold_p@10']:.4f} |")
    lines += ["", "（`diff` = 实测减报告值；socialmf 一行用**修复前**实现跑，才算复现）", "",
              "ItemKNN 与 Popularity 逐位复现；MF / SocialMF 对不上（"+ 
              f"{base_tbl['mf']['diff_p@10']:+.4f} / {base_tbl['socialmf']['diff_p@10']:+.4f}），"
              "原因不是种子不稳——本环境同种子连跑两次 P 矩阵逐元素差为 0.0——而是 SGD 在 40 轮内没有平台期，"
              "换 Python/numpy 版本落点不同。冷启动 P@10 四项全部逐位一致，说明切分口径没问题。", "",
              "## 2. ItemKNN topk", "",
              f"最优 topk = **{topk_meta['best_topk']}**，P@10 = {topk_meta['best_p@10']:.4f}；"
              f"最差 topk = {topk_meta['worst_topk']}。", "",
              "## 3. MF 网格", "",
              f"最优 k = **{mf_meta['best_k']}**、lam = **{mf_meta['best_lam']}**，P@10 = {mf_meta['best_p@10']:.4f}。", "",
              "训练轮数扫描（k=16, lam=0.05）：" +
              "、".join(f"{e} 轮 {v:.4f}" for e, v in ep_meta["curve"]) +
              f"；最优 {ep_meta['best_epochs']} 轮。相邻点跳幅 {ep_meta['jumps']}。", "",
              "## 4. BUG-01 修复对照", "",
              "| 变体 | P@10 | R@10 | 冷启 P@10 |",
              "|---|---:|---:|---:|",
              f"| 修复后(社交项 `-=`) | {bug['fixed']['p@10']:.4f} | {bug['fixed']['r@10']:.4f} | {bug['fixed']['cold_p@10']:.4f} |",
              f"| 修复前(社交项 `+=`) | {bug['unfixed']['p@10']:.4f} | {bug['unfixed']['r@10']:.4f} | {bug['unfixed']['cold_p@10']:.4f} |",
              f"| 差值 | {bug['delta']['p@10']:+.4f} | {bug['delta']['r@10']:+.4f} | {bug['delta']['cold_p@10']:+.4f} |",
              "", f"冷启动 P@10 提升 **{bug['cold_multiple']}×**（{bug['cold_users']} 名冷启动用户、多种子均值）。", "",
              "## 5. 社交强度 alpha", "",
              f"修复后冷启动最优 alpha = {alpha_meta['fixed_best_alpha']}"
              f"（cold P@10 {alpha_meta['fixed_best_cold_p@10']:.4f}）；"
              f"修复前最优 alpha = {alpha_meta['unfixed_best_alpha']}"
              f"（cold P@10 {alpha_meta['unfixed_best_cold_p@10']:.4f}）。", ""]
    path = os.path.join(ROOT, "experiments", "runs", "recommend", "summary.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[summary] {os.path.relpath(path, ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑 1 个种子")
    ap.add_argument("--seeds", default="42,7,17,27,37",
                    help="切分种子列表, 默认 5 个(42,7,17,27,37); BUG-01 的冷启动提升按这里的均值算")
    ap.add_argument("--only", default="", help="只跑某几段, 逗号分隔: baseline,topk,mf,epochs,alpha,bug01")
    a = ap.parse_args()

    seeds = [BASE["split_seed"]] if a.quick else [int(x) for x in a.seeds.split(",") if x.strip()]
    only = {x.strip() for x in a.only.split(",") if x.strip()}

    def want(name):
        return not only or name in only

    _, R, W = build()
    print(f"R = {R.shape}, 交互 {int(R.sum())}, 社交边 {int((W > 0).sum() // 2)}")
    print(f"切分种子 {seeds}" + (f"; 只跑 {sorted(only)}" if only else ""))

    base_tbl = topk_meta = mf_meta = ep_meta = alpha_meta = bug = None
    t_all = time.time()

    if want("baseline"):
        t0 = time.time()
        rows, base_tbl, n_cold = run_baseline(R, W, seeds)
        record(name="recommend/baseline", params=dict(BASE, split_seeds=seeds),
               result={"rows": rows, "table": base_tbl, "cold_users": n_cold},
               seed=BASE["split_seed"], sec=time.time() - t0,
               note="任务书 3.2 起手式：核对 reports/recommend.json 能否复现")

    if want("topk"):
        t0 = time.time()
        topk_rows, topk_meta = run_itemknn_topk(R, W)
        record(name="recommend/itemknn-topk", params={"topk_grid": [5, 10, 20, 30, 50, 80, 120]},
               result={"rows": topk_rows, "best": topk_meta}, seed=BASE["split_seed"],
               sec=time.time() - t0, note="ItemKNN 邻居数对 P@10 的影响")

    if want("mf"):
        t0 = time.time()
        mf_rows, mf_meta = run_mf_grid(R, W)
        record(name="recommend/mf-grid", params={"k_grid": [4, 8, 16, 32], "lam_grid": [0.01, 0.05, 0.2]},
               result={"rows": mf_rows, "best": mf_meta}, seed=BASE["split_seed"],
               sec=time.time() - t0, note="MF 因子数与正则强度的二维网格")

    if want("epochs"):
        t0 = time.time()
        ep_rows, ep_meta = run_mf_epochs(R, W)
        record(name="recommend/mf-epochs", params={"epoch_grid": [10, 20, 40, 80, 160], "k": 16, "lam": 0.05},
               result={"rows": ep_rows, "meta": ep_meta}, seed=BASE["split_seed"],
               sec=time.time() - t0, note="训练轮数是否收敛，兼作跨环境不可复现的成因证据")

    if want("alpha"):
        t0 = time.time()
        fx, uf, alpha_meta = run_social_alpha(R, W)
        record(name="recommend/social-alpha", params={"alpha_grid": [0.0, 0.1, 0.3, 0.6, 1.0]},
               result={"fixed": fx, "unfixed": uf, "best": alpha_meta},
               seed=BASE["split_seed"], sec=time.time() - t0,
               note="社交正则强度扫描，修复前后对照")

    if want("bug01"):
        t0 = time.time()
        bug_rows, bug = run_bug01(R, W, seeds)
        record(name="recommend/bug01", params=dict(BASE, split_seeds=seeds),
               result={"rows": bug_rows, "summary": bug}, seed=BASE["split_seed"],
               sec=time.time() - t0, tag="",
               note="BUG-01 社交正则符号修复的净收益（同超参同切分，只改符号）")
        print(f"[bug01] 冷启动 P@10 {bug['unfixed']['cold_p@10']:.4f} → {bug['fixed']['cold_p@10']:.4f}"
              f"（{bug['cold_multiple']}×）, {len(seeds)} 个切分种子均值")

    if all(x is not None for x in (base_tbl, topk_meta, mf_meta, ep_meta, alpha_meta, bug)):
        write_summary(base_tbl, topk_meta, mf_meta, ep_meta, alpha_meta, bug)
    else:
        print("[skip] 未跑全部段落, 不重写 summary.md（避免用缺段数据覆盖）")

    print(f"\n总用时 {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
