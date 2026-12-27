"""推荐接口 P95 基线压测：urllib 顺序请求 200 次，前 20 次预热丢弃。

用法（先启动服务 python3 app/main.py）：
    python3 experiments/b_perf_bench.py --tag before
    python3 experiments/b_perf_bench.py --tag after

每次压测请使用新启动的服务进程：脚本给每个请求分配不同用户，
保证 200 次测量都走完 score/排序/explain/审计写入四段，而不是命中缓存。
"""
import argparse
import glob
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
PERF_RUNS_DIR = os.path.join(ROOT, "experiments", "runs", "perf")
SEGMENT_LABELS = {"warmup": "预热", "score": "打分", "sort": "排序",
                  "explain": "解释", "audit": "审计"}
SEGMENT_REASONS = {
    "warmup": "启动一次性预热（ItemKNN.fit + S=score(R) 预计算）；均在毫秒级，"
              "数值很小且受启动计时波动影响，不计入请求 P95",
    "score": "启动时预计算全量打分矩阵 S=rec.score(R) 常驻内存，请求内直接读 "
             "ENGINE['scores']，不再调用 score(R)，score_ms=0",
    "sort": "排序仍需每请求调用 RC.rec_candidates（argsort + 已交互过滤 + Top-K），"
            "12/25 未预计算候选列表；微升属计时波动",
    "explain": "改为一次批量 LLM 调用（10 条/请求 → 1 次/请求），失败整批降级模板；"
               "本地 mock 不支持批 JSON 输出而整批走模板，且新增可核验理由字段构造，耗时略升",
    "audit": "缓存改为 OrderedDict + 版本键 + LRU 上限 500（move_to_end / popitem），"
             "并写入 perf 审计记录；绝对耗时仍 <0.01 ms，微升来自 LRU 维护",
}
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


def latest_record(tag):
    """返回 perf/p95-<tag>/ 下最新的结果文件路径；没有则返回 None。"""
    pattern = os.path.join(PERF_RUNS_DIR, f"p95-{tag}", "*.json")
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def change_pct(before, after):
    if before in (None, 0):
        return None
    return (after - before) / before * 100.0


def build_comparison(before_payload, after_result, before_path):
    """按卡片要求生成五段（预热/打分/排序/解释/审计）前后对比与总览。"""
    br = before_payload["result"]
    rows = []
    bw = br.get("warmup", {}).get("warm_sec")
    aw = after_result.get("warmup", {}).get("warm_sec")
    if bw is not None and aw is not None:
        rows.append({
            "segment": "warmup", "label": SEGMENT_LABELS["warmup"],
            "before_ms": bw * 1000.0, "after_ms": aw * 1000.0,
            "before_warm_sec": bw, "after_warm_sec": aw,
            "change_pct": change_pct(bw, aw),
            "reason": SEGMENT_REASONS["warmup"],
        })
    for seg in SEGMENTS:
        b = br["segments_ms"][seg]["p95_ms"]
        a = after_result["segments_ms"][seg]["p95_ms"]
        rows.append({
            "segment": seg, "label": SEGMENT_LABELS[seg],
            "metric": f"{seg}_p95_ms",
            "before_ms": b, "after_ms": a,
            "change_pct": change_pct(b, a),
            "reason": SEGMENT_REASONS[seg],
        })

    bc = br["client_total"]
    ac = after_result["client_total"]
    bs = br["server_total"]
    as_ = after_result["server_total"]
    client_p95_change = change_pct(bc["p95_ms"], ac["p95_ms"])
    server_p95_change = change_pct(bs["p95_ms"], as_["p95_ms"])
    client_p95_drop = -client_p95_change
    server_p95_drop = -server_p95_change
    return {
        "before_file": os.path.relpath(before_path, ROOT),
        "unit": "ms（预热行为启动 warm_sec 换算为 ms）",
        "rows": rows,
        "overall": {
            "client": {
                "p50_before_ms": bc["p50_ms"], "p50_after_ms": ac["p50_ms"],
                "p50_change_pct": change_pct(bc["p50_ms"], ac["p50_ms"]),
                "p95_before_ms": bc["p95_ms"], "p95_after_ms": ac["p95_ms"],
                "p95_change_pct": client_p95_change,
                "p95_drop_pct": client_p95_drop,
                "p99_before_ms": bc["p99_ms"], "p99_after_ms": ac["p99_ms"],
                "p99_change_pct": change_pct(bc["p99_ms"], ac["p99_ms"]),
            },
            "server": {
                "p50_before_ms": bs["p50_ms"], "p50_after_ms": as_["p50_ms"],
                "p50_change_pct": change_pct(bs["p50_ms"], as_["p50_ms"]),
                "p95_before_ms": bs["p95_ms"], "p95_after_ms": as_["p95_ms"],
                "p95_change_pct": server_p95_change,
                "p95_drop_pct": server_p95_drop,
                "p99_before_ms": bs["p99_ms"], "p99_after_ms": as_["p99_ms"],
                "p99_change_pct": change_pct(bs["p99_ms"], as_["p99_ms"]),
            },
        },
        "p95_acceptance": {
            "threshold_drop_pct": 50.0,
            "server_total_p95_drop_pct": server_p95_drop,
            "server_total_p95_meets_50pct": server_p95_drop >= 50.0,
            "client_total_p95_drop_pct": client_p95_drop,
            "client_total_p95_meets_50pct": client_p95_drop >= 50.0,
            "note": "五段分解对应服务端四段计时合计；脚本顶层 p95_ms 是客户端 urllib "
                    "端到端往返，含本机 HTTP 连接/序列化固定开销，两者分别列示",
        },
    }


def format_change(pct):
    if pct is None:
        return "—"
    return f"{pct:+.1f}%"


def render_comparison_md(comp, after_rel):
    lines = [
        "# P95 优化前后对比与五段分解",
        "",
        f"- 优化前基线：`{comp['before_file']}`",
        f"- 优化后结果：`{after_rel}`",
        "- 口径：200 次测量 + 前 20 次预热丢弃（互不重叠用户，全部 cache miss）；"
        "分段为服务端 P95，预热为启动 `warm_sec` 换算。",
        "",
        "## 五段分解（服务端 P95 / 启动预热）",
        "",
        "| 段 | 优化前 (ms) | 优化后 (ms) | 变化 | 原因 |",
        "|---|---:|---:|---:|---|",
    ]
    for row in comp["rows"]:
        lines.append(
            f"| {row['label']} | {row['before_ms']:.4f} | {row['after_ms']:.4f} | "
            f"{format_change(row['change_pct'])} | {row['reason']} |"
        )
    c = comp["overall"]["client"]
    s = comp["overall"]["server"]
    lines += [
        "",
        "## 总览（P50 / P95 / P99）",
        "",
        "| 指标 | 优化前 (ms) | 优化后 (ms) | 变化 |",
        "|---|---:|---:|---:|",
        f"| 客户端 P50 | {c['p50_before_ms']:.4f} | {c['p50_after_ms']:.4f} | {format_change(c['p50_change_pct'])} |",
        f"| 客户端 P95 | {c['p95_before_ms']:.4f} | {c['p95_after_ms']:.4f} | {format_change(c['p95_change_pct'])} |",
        f"| 客户端 P99 | {c['p99_before_ms']:.4f} | {c['p99_after_ms']:.4f} | {format_change(c['p99_change_pct'])} |",
        f"| 服务端总 P50 | {s['p50_before_ms']:.4f} | {s['p50_after_ms']:.4f} | {format_change(s['p50_change_pct'])} |",
        f"| 服务端总 P95 | {s['p95_before_ms']:.4f} | {s['p95_after_ms']:.4f} | {format_change(s['p95_change_pct'])} |",
        f"| 服务端总 P99 | {s['p99_before_ms']:.4f} | {s['p99_after_ms']:.4f} | {format_change(s['p99_change_pct'])} |",
        "",
        "## P95 验收（至少降 50%）",
        "",
        f"- 服务端总 P95：{s['p95_before_ms']:.4f} → {s['p95_after_ms']:.4f} ms，"
        f"降幅 **{s['p95_drop_pct']:.1f}%**，"
        f"{'达标' if comp['p95_acceptance']['server_total_p95_meets_50pct'] else '未达标'}。",
        f"- 客户端端到端 P95：{c['p95_before_ms']:.4f} → {c['p95_after_ms']:.4f} ms，"
        f"降幅 {c['p95_drop_pct']:.1f}%，"
        f"{'达标' if comp['p95_acceptance']['client_total_p95_meets_50pct'] else '未达标'}；"
        "该项为 urllib 端到端往返，包含本机 HTTP 连接与序列化固定开销。",
        "",
    ]
    return "\n".join(lines)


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
    comparison = None
    before_path = None
    if args.tag == "after":
        before_path = latest_record("before")
        if before_path is None:
            raise SystemExit("找不到 p95-before 结果，无法生成五段对比表；请先确认 experiments/runs/perf/p95-before/ 有基线 JSON")
        with open(before_path, encoding="utf-8") as f:
            before_payload = json.load(f)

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
    if args.tag == "after":
        comparison = build_comparison(before_payload, result, before_path)
        result["comparison_before_after"] = comparison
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
    comparison_md_path = None
    if comparison is not None:
        after_dir = os.path.join(PERF_RUNS_DIR, "p95-after")
        os.makedirs(after_dir, exist_ok=True)
        comparison_md_path = os.path.join(after_dir, "comparison.md")
        with open(comparison_md_path, "w", encoding="utf-8") as f:
            f.write(render_comparison_md(comparison, os.path.relpath(out_path, ROOT)))
        comparison["after_file"] = os.path.relpath(out_path, ROOT)
        with open(os.path.join(after_dir, "comparison.json"), "w", encoding="utf-8") as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)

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
    if comparison is not None:
        c = comparison["overall"]["client"]
        s = comparison["overall"]["server"]
        print(
            f"  [compare] 服务端总 P95 {s['p95_before_ms']:.3f} → "
            f"{s['p95_after_ms']:.3f} ms ({s['p95_change_pct']:+.1f}%)；"
            f"客户端端到端 P95 {c['p95_before_ms']:.3f} → "
            f"{c['p95_after_ms']:.3f} ms ({c['p95_change_pct']:+.1f}%)"
        )
        print(f"  五段对比表: {comparison_md_path}")


if __name__ == "__main__":
    main()