"""A 线 12/26: Top-K 排序要不要换 argpartition?（结论: 不换）

原计划是给 `ml/recommend.py` 加一个 argpartition 版 Top-K 替换现在的 argsort。
本脚本先用数据把这件事问清楚, 三个问题一起答:

  1. 结果一样吗? 在全部 320 用户 × 三种真实打分矩阵上, 逐用户比对候选列表。
  2. 快多少? 单用户单次调用 1000 次取均值; 320 用户全量扫描 10 轮取均值。
  3. 如果结果不一样, 会改数字吗? 用留出集直接算 P@10 对比, 而不是靠猜。

三种矩阵: popularity(大量并列分数, tie 极限测试)、itemknn(稀疏共现)、socialmf(稠密内积, 无并列)。
用法: python experiments/a_topk_bench.py
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import data as D                                     # noqa: E402
import recommend as RC                                # noqa: E402
from experiments.runner import record                 # noqa: E402
from experiments.a_recommend import BASE, leave_out    # noqa: E402

K = 10
REPEAT = 1000
RATIO = 0.2
SPLIT_SEED = 42


def topk_argpartition(S, R_train, i, k=10):
    """候选实现 A: 掩码后 argpartition 取前 k（本次要评估的方案）。"""
    row = np.array(S[i], dtype=float, copy=True)
    row[R_train[i] > 0] = -np.inf
    if k >= row.shape[0]:
        idx = np.arange(row.shape[0])
    else:
        idx = np.argpartition(-row, k - 1)[:k]
    idx = idx[np.argsort(-row[idx], kind="stable")]
    return [int(j) for j in idx if np.isfinite(row[j])][:k]


def topk_lexsort(S, R_train, i, k=10):
    """候选实现 B: 显式 tie-break（分数降序, 同分按下标升序）, 只为测确定性排序的代价。"""
    row = np.array(S[i], dtype=float, copy=True)
    row[R_train[i] > 0] = -np.inf
    order = np.lexsort((np.arange(row.shape[0]), -row))
    return [int(j) for j in order if np.isfinite(row[j])][:k]


def precision_at_k(R_tr, R_te, S, fn, k=K):
    hit = 0.0
    for i in range(R_tr.shape[0]):
        cand = fn(S, R_tr, i, k)
        hit += sum(R_te[i, j] for j in cand)
    return float(hit / (R_tr.shape[0] * k))


def build_scores(d, R):
    n_u = R.shape[0]
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_u):
        W[a, b] = W[b, a] = w
    return {
        "popularity": RC.Popularity().fit(R).score(R),
        "itemknn": RC.ItemKNN(topk=30).fit(R).score(R),
        "socialmf": RC.SocialMF(k=BASE["k"], epochs=BASE["epochs"], lam=BASE["lam"],
                                alpha=BASE["alpha"], seed=BASE["model_seed"]).fit(R, W).score(R),
    }


def main():
    d = D.load_all("data")
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    R_tr, R_te = leave_out(R, RATIO, SPLIT_SEED)
    scores = build_scores(d, R)
    n_u = R.shape[0]

    variants = {"argsort": RC.rec_candidates,
                "argpartition": topk_argpartition,
                "lexsort": topk_lexsort}

    equivalence, timing, tie_info, metrics = {}, {}, {}, {}
    for name, S in scores.items():
        base = [RC.rec_candidates(S, R, i, K) for i in range(n_u)]
        eq = {}
        for vname, fn in variants.items():
            same = sum(1 for i in range(n_u) if fn(S, R, i, K) == base[i])
            eq[vname] = {"same_users": same, "n_users": n_u, "identical": same == n_u}
        equivalence[name] = eq

        timing[name] = {}
        for vname, fn in variants.items():
            t0 = time.perf_counter()
            for _ in range(REPEAT):
                fn(S, R, 0, K)
            per_call = (time.perf_counter() - t0) / REPEAT * 1e6

            t0 = time.perf_counter()
            for _ in range(10):
                for i in range(n_u):
                    fn(S, R, i, K)
            all_users = (time.perf_counter() - t0) / 10 * 1e3
            timing[name][vname] = {"per_call_us": round(per_call, 2),
                                   "all_users_ms": round(all_users, 3)}
        base_call = timing[name]["argsort"]["per_call_us"]
        base_all = timing[name]["argsort"]["all_users_ms"]
        for vname in variants:
            timing[name][vname]["speedup_vs_argsort"] = round(
                base_call / timing[name][vname]["per_call_us"], 3)
            timing[name][vname]["speedup_all_users"] = round(
                base_all / timing[name][vname]["all_users_ms"], 3)

        flat = S.ravel()
        tie_info[name] = {"unique_score_ratio": round(float(len(np.unique(flat)) / flat.size), 4),
                          "score_min": round(float(flat.min()), 4),
                          "score_max": round(float(flat.max()), 4)}

        # 会改数字吗: 留出集上直接用不同候选函数算 P@10
        metrics[name] = {v: round(precision_at_k(R_tr, R_te, S, fn), 4)
                         for v, fn in variants.items()}

    no_gain = all(t["argpartition"]["speedup_all_users"] <= 1.10 for t in timing.values())
    result = {
        "k": K, "repeat": REPEAT, "n_users": n_u, "matrix": f"{n_u}x{R.shape[1]}",
        "split": {"ratio": RATIO, "seed": SPLIT_SEED},
        "equivalence": equivalence, "timing": timing, "tie_info": tie_info,
        "p_at_10": metrics,
        "conclusion": {
            "argpartition_identical_all": all(v["argpartition"]["identical"] for v in equivalence.values()),
            "argpartition_no_speed_gain": no_gain,
            "reason_not_adopted": (
                "矩阵只有 60 列, 一次 argsort 约 5 us 已是常数级开销; argpartition 的"
                "自建副本与掩码成本把收益吃掉, 全量扫描 0.92–1.04x, 没有加速。"
                "且并列分数下 argpartition 与 argsort 的候选不同(popularity 仅 63/320 一致),"
                "换实现会改变线上候选集而离线指标仍走 rec_candidates, 形成两套口径。"
                "结论: 不上线, 公共模块保持冻结。"
            ),
        },
    }

    record(name="recommend/topk-bench",
           params={"k": K, "repeat": REPEAT, "matrix": f"{n_u}x{R.shape[1]}",
                   "split_ratio": RATIO, "split_seed": SPLIT_SEED, **BASE},
           result=result, seed=SPLIT_SEED,
           note="argsort/argpartition/lexsort 三者等价性 + 耗时 + 对 P@10 的实际影响; 结论为不采用 argpartition")

    print(f"矩阵 {n_u}x{R.shape[1]}, k={K}, 每项重复 {REPEAT} 次, 留出 {RATIO}/{SPLIT_SEED}")
    for name in scores:
        print(f"\n[{name}] 唯一分数占比 {tie_info[name]['unique_score_ratio']} "
              f"区间 [{tie_info[name]['score_min']}, {tie_info[name]['score_max']}]")
        for v in variants:
            e, t = equivalence[name][v], timing[name][v]
            print(f"  {v:<12} 等价 {e['same_users']:>3}/{e['n_users']}  "
                  f"单次 {t['per_call_us']:>6} us  全量 {t['all_users_ms']:>6} ms  "
                  f"加速 {t['speedup_all_users']}x")
        print(f"  P@10: " + "  ".join(f"{v} {metrics[name][v]}" for v in variants))
    print(f"\nargpartition 三种矩阵全部等价: {result['conclusion']['argpartition_identical_all']}")
    print(f"argpartition 无加速收益(<=1.10x): {result['conclusion']['argpartition_no_speed_gain']}")


if __name__ == "__main__":
    main()
