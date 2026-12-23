"""12/23 B 线：线上线下推荐候选一致性校验（BUG-02 验收）。

做法：
1. 线上启动真实的 FastAPI 服务（uvicorn，随机空闲端口）；
2. 按与 app/main.py 相同的方式构建 ItemKNN(topk=30).fit(R).score(R)；
3. 固定种子抽 20 个用户，比对「离线 precision_at_k 的候选生成」与
   「GET /api/recommend?user_id=...&k=10 返回的 Top-10」；
4. 输出必须为 20/20，否则说明两条路径没有共用候选逻辑。

用法（先 `source .venv/bin/activate`）：
    python3 experiments/b_cand_consistency.py
"""
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import ml.data as D  # noqa: E402
import ml.recommend as RC  # noqa: E402
from experiments.runner import record  # noqa: E402

N_USERS = 20
K = 10
SEED = 42
TOPK = 30


def offline_candidates(S, R_train, i, k):
    """离线 precision_at_k 的候选生成；优先调用公共函数 rec_candidates。"""
    if hasattr(RC, "rec_candidates"):
        cand = RC.rec_candidates(S, R_train, i, k)
    else:
        # 与 precision_at_k 内联候选生成逐字一致的兜底（PR #1 合入前兼容 dev）
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
    return [int(j) for j in cand]


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fetch_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def wait_ready(base_url, proc, timeout=30):
    deadline = time.perf_counter() + timeout
    last_err = None
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise RuntimeError(
                f"服务提前退出（code={proc.returncode}）: {err.decode('utf-8', 'ignore')[-500:]}"
            )
        try:
            status, _ = fetch_json(base_url + "/api/stats", timeout=2)
            if status == 200:
                return
        except Exception as exc:  # 服务刚启动时连接被拒绝属正常
            last_err = exc
        time.sleep(0.2)
    raise RuntimeError(f"服务未在 {timeout}s 内就绪: {base_url} ({last_err})")


def main():
    t0 = time.perf_counter()
    data = D.load_all(os.path.join(ROOT, "data"))
    n_users, n_items = len(data["users"]), len(data["items"])
    R = D.build_matrix(data["inter"], n_users, n_items)

    # 与 app/main.py 启动时的 ItemKNN(topk=30).fit(R) 完全一致
    model = RC.ItemKNN(topk=TOPK).fit(R)
    S = model.score(R)

    idx_sample = sorted(random.Random(SEED).sample(range(n_users), N_USERS))
    user_ids = [data["users"][i]["user_id"] for i in idx_sample]

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "warning"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    details = []
    try:
        wait_ready(base_url, proc)
        for i, uid in zip(idx_sample, user_ids):
            offline = offline_candidates(S, R, i, K)
            status, payload = fetch_json(
                f"{base_url}/api/recommend?user_id={uid}&k={K}", timeout=10
            )
            online = [int(row["item_id"][1:]) - 1 for row in payload]
            matched = (status == 200 and online == offline)
            details.append({
                "user_id": uid,
                "matched": matched,
                "offline": offline,
                "online": online,
            })
            print(f"{uid}: {'一致' if matched else '不一致'}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    matched_n = sum(1 for d in details if d["matched"])
    total = len(details)
    sec = time.perf_counter() - t0
    print(f"线上线下候选一致性: {matched_n}/{total}")
    if matched_n != total:
        print("不一致明细:")
        for d in details:
            if not d["matched"]:
                print(d)

    record(
        "recommend/cand-consistency",
        params={
            "k": K,
            "users": N_USERS,
            "seed": SEED,
            "topk": TOPK,
            "shared_rec_candidates": hasattr(RC, "rec_candidates"),
        },
        result={
            "matched": matched_n,
            "total": total,
            "rate": matched_n / total if total else 0.0,
            "user_ids": user_ids,
            "mismatches": [d for d in details if not d["matched"]],
        },
        seed=SEED,
        sec=sec,
        note="BUG-02 验收：离线 precision_at_k 候选 vs 线上接口 Top-10，要求 20/20 一致",
    )
    return 0 if matched_n == total else 1


if __name__ == "__main__":
    sys.exit(main())