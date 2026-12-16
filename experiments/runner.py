"""统一实验记录器：让报告里的每个数字都能倒查到一份 json。

任务书硬约束：报告的每个数字必须能在仓库里找到对应脚本、随机种子与输出文件。
所有实验脚本统一走 record()，产物落到 experiments/runs/ 下并随仓库提交。

用法（在任意脚本里）：

    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from experiments.runner import record

    record("recommend/itemknn-topk30",
           params={"topk": 30},
           result={"p@10": 0.2153, "r@10": 0.7103},
           seed=42, note="基线复现")

产物：experiments/runs/recommend/itemknn-topk30/20261216-153012.json
"""
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = Path(__file__).resolve().parent / "runs"


def _git_sha():
    """当前提交号，保证结果与某次代码状态对应。"""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "nogit"


def _versions():
    v = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import numpy
        v["numpy"] = numpy.__version__
    except Exception:
        pass
    return v


def record(name, params=None, result=None, seed=42, sec=None, note="", tag=""):
    """把一次实验结果落盘，返回写出的文件路径。

    name    实验名，用「模块/实验」形式，如 "cluster/choose-k"
    params  参数字典，网格搜索时把整组参数都写进去
    result  结果字典，数字保留原始精度，别在记录层做四舍五入
    seed    随机种子，必填语义（默认 42，但要显式知道自己在用哪个）
    sec     耗时秒数，不传则自动记 None
    note    一句话说明这组结果用来支撑报告哪一节
    tag     可选标签，用于同一次实验的多个变体，如 "before" / "after"
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = RUNS / name / (tag or "")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "tag": tag,
        "note": note,
        "seed": seed,
        "params": params or {},
        "result": result if result is not None else {},
        "sec": round(sec, 3) if isinstance(sec, (int, float)) else sec,
        "git": _git_sha(),
        "time": datetime.now().isoformat(timespec="seconds"),
        "env": _versions(),
    }
    path = out_dir / f"{stamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[record] {name} -> {path.relative_to(ROOT)}")
    return path


class Timer:
    """with 语句计时，省得每个脚本都手写 time.time() 差值。"""

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.sec = round(time.time() - self.t0, 3)
        return False