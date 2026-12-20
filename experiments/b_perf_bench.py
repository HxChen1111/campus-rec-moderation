"""推荐接口 P95 基线压测：urllib 顺序请求 200 次，前 20 次预热丢弃。

用法（先启动服务 python3 app/main.py）：
    python3 experiments/b_perf_bench.py --tag before
    python3 experiments/b_perf_bench.py --tag after

每次压测请使用新启动的服务进程：脚本给每个请求分配不同用户，
保证 200 次测量都走完 score/排序/explain/审计写入四段，而不是命中缓存。
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.runner import record  # noqa: E402

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
USER_LIMIT = 320
SEGMENTS = ("score", "sort", "explain", "audit")
HEADER_TO_SEGMENT = {
    "score": "x-perf-score-ms",
    "sort": "x-perf-sort-ms",
    "explain": "x-perf-explain-ms",
    "audit": "x-perf-audit-ms",
}


def fetch_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        status = resp.status
        headers = {k.lower(): v for k, v in resp.headers.items()}
        body = resp.read()
    return status, headers, json.loads(body.decode("utf-8"))


def wait_ready(base_url, timeout=30):
    deadline = time.perf_counter() + timeout
    last_err = None
    while time.perf_counter() < deadline:
        try:
            status, _, stats = fetch_json(base_url + "/api/stats", timeout=3)
            if status == 200:
                return stats
        except Exception as exc:  # 服务刚启动时连接被拒绝属正常，继续等
            last_err = exc
        time.sleep(0.2)
    raise RuntimeError(f"服务未在 {timeout}s 内就绪: {base_url} ({last_err})")


def percentile(values, p):
    vals = sorted(values)
    if not vals:
        return 0.0
    k = (len(vals) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def summarize(values):
    return {
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "p99_ms": percentile(values, 99),
        "mean_ms": sum(values) / len(values),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def bench_one(base_url, user_id, k):
    url = f"{base_url}/api/recommend?user_id={user_id}&k={k}"
    t0 = time.perf_counter()
    status, headers, body = fetch_json(url)
    client_ms = (time.perf_counter() - t0) * 1000.0
    if status != 200:
        raise RuntimeError(f"请求失败 {url}: HTTP {status}")
    if not isinstance(body, list):
        raise RuntimeError(f"响应格式异常 {url}: {type(body).__name__}")
    cache_state = headers.get("x-perf-cache")
    if cache_state != "miss":
        raise RuntimeError(
            f"{user_id} 未走完整四段计时（X-Perf-Cache={cache_state!r}）；"
            "请重启 app/main.py 后再跑本次压测"
        )
    segments = {}
    for name in SEGMENTS:
        raw = headers.get(HEADER_TO_SEGMENT[name])
        if raw is None:
            raise RuntimeError(
                f"响应缺少计时头 {HEADER_TO_SEGMENT[name]}，确认 app/main.py 已加埋点"
            )
        segments[name] = float(raw)
    total_raw = headers.get("x-perf-total-ms")
    server_ms = float(total_raw) if total_raw is not None else sum(segments.values())
    return client_ms, server_ms, segments


def main():
    parser = argparse.ArgumentParser(description="推荐接口 P95 压测")
    parser.add_argument("--tag", default="before", choices=("before", "after"),
                        help="before=P95 基线（优化前）；after=P95 优化后")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--n", type=int, default=200, help="正式测量请求数")
    parser.add_argument("--warmup", type=int, default=20, help="预热请求数，结果丢弃")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    if args.n <= 0 or args.warmup < 0:
        raise SystemExit("--n 必须 > 0，--warmup 必须 >= 0")
    if args.n + args.warmup > USER_LIMIT:
        raise SystemExit(
            f"n + warmup = {args.n + args.warmup} 超过用户数 {USER_LIMIT}，"
            "会让部分请求命中缓存"
        )

    started = time.perf_counter()
    stats = wait_ready(args.base_url)
    warm_sec = stats.get("warm_sec")

    # 预热与正式测量使用互不重叠的用户，保证两者都是缓存未命中的完整路径请求
    warmup_users = [f"u{i:04d}" for i in range(1, args.warmup + 1)]
    measure_users = [
        f"u{i:04d}" for i in range(args.warmup + 1, args.warmup + args.n + 1)
    ]

    for uid in warmup_users:
        bench_one(args.base_url, uid, args.k)

    client_ms = []
    server_ms = []
    seg_values = {name: [] for name in SEGMENTS}
    for uid in measure_users:
        c_ms, s_ms, segs = bench_one(args.base_url, uid, args.k)
        client_ms.append(c_ms)
        server_ms.append(s_ms)
        for name in SEGMENTS:
            seg_values[name].append(segs[name])

    elapsed = time.perf_counter() - started
    client_summary = summarize(client_ms)
    server_summary = summarize(server_ms)
    segment_summary = {name: summarize(seg_values[name]) for name in SEGMENTS}
    slowest = max(SEGMENTS, key=lambda name: segment_summary[name]["p95_ms"])

    params = {
        "variant": args.tag,
        "endpoint": "/api/recommend",
        "method": "GET urllib",
        "base_url": args.base_url,
        "user_id_template": "u00XX（u0001-u0320）",
        "k": args.k,
        "n_measured": args.n,
        "n_warmup_discarded": args.warmup,
        "warmup_users": f"u0001-u{args.warmup:04d}" if args.warmup else "",
        "measure_users": f"u{args.warmup + 1:04d}-u{args.warmup + args.n:04d}",
        "cache_policy": "所有请求使用互不重叠用户 => 全部为 cache miss 完整四段路径",
        "percentile_definition": "线性插值（与 numpy.percentile 默认一致），客户端耗时=urllib 请求往返",
        "segments": {
            "score": "ENGINE['rec'].score(R)",
            "sort": "argsort + 已交互过滤 + Top-K + items 映射",
            "explain": "循环构造推荐结果并调用 ENGINE['llm'].explain",
            "audit": "写入 ENGINE['cache'] 与 ENGINE['perf_audit']",
        },
    }
    result = {
        "p50_ms": client_summary["p50_ms"],
        "p95_ms": client_summary["p95_ms"],
        "p99_ms": client_summary["p99_ms"],
        "client_total": client_summary,
        "server_total": server_summary,
        "segments_ms": segment_summary,
        "slowest_segment_by_p95": slowest,
        "slowest_segment_p95_ms": segment_summary[slowest]["p95_ms"],
        "warmup": {
            "n_requests": args.warmup,
            "discarded": True,
            "warm_sec": warm_sec,
        },
        "cache_hits": 0,
        "cache_misses": args.n,
    }
    note = (
        "12/20 推荐接口 P95 基线（优化前）：200 次请求、前 20 次预热丢弃，"
        "记录客户端 P50/P95/P99 与服务端四段耗时，供 12/26 优化后对照"
        if args.tag == "before" else
        "12/26 推荐接口 P95 优化后测量：与 p95-before 对照"
    )
    out_path = record(
        f"perf/p95-{args.tag}",
        params=params,
        result=result,
        seed=42,
        sec=elapsed,
        note=note,
        tag="",
    )

    print(
        f"[bench {args.tag}] {args.n} 次测量（丢弃前 {args.warmup} 次预热）"
        f" 客户端 P50={client_summary['p50_ms']:.2f} ms "
        f"P95={client_summary['p95_ms']:.2f} ms "
        f"P99={client_summary['p99_ms']:.2f} ms"
    )
    for name in SEGMENTS:
        s = segment_summary[name]
        print(
            f"  段 {name:<7} P50={s['p50_ms']:.3f} ms "
            f"P95={s['p95_ms']:.3f} ms P99={s['p99_ms']:.3f} ms"
        )
    print(f"  最贵一段（按 P95）: {slowest} ({segment_summary[slowest]['p95_ms']:.3f} ms)")
    print(f"  预热 warm_sec: {warm_sec}；结果文件: {out_path}")


if __name__ == "__main__":
    main()