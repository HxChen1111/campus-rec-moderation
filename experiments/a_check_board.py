"""看板日期顺序检查：谁的 ☑ 打在了「今天之后」，就报出来。

背景：任务书要求「两人账号交错提交不少于 40 次」，考的是两周里持续推进的过程。
一天只做一张卡是硬规矩（见 `docs/B线日程.md` 三条硬规矩），提前清空排期会让最后一周只剩零星提交。
这份脚本把那条规矩变成可执行的检查，而不是靠自觉。

规则：
  1. B 列：任何一格 ☑ 的日期 > 今天 → 违规（B 没有排期特批）。
  2. A 列：☑ 的日期 > 今天**且没写「提前完成」** → 违规（提前做可以，但必须留痕，否则看板在说谎）。
  3. 同一行两人都 ☑ 但日期在未来 → 一并报出。

用法：
    python experiments/a_check_board.py                       # 按系统当天检查
    python experiments/a_check_board.py --today 2026-12-18    # 指定「今天」，用来验检查器本身
退出码 0 = 无人超前；1 = 有超前。
"""
import argparse
import datetime as dt
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOARD = os.path.join(ROOT, "docs", "双方每日任务.md")
YEAR = 2026          # 本项目固定 2026 年 12 月，跨年不适用


def parse_rows(path):
    """从看板第七节的表格里抽 (日期, A任务, A状态, B任务, B状态)。"""
    rows = []
    pat = re.compile(r"^\|\s*(\d{2})/(\d{2})\s*\|(.+)$")
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            m = pat.match(line)
            if not m:
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) < 5:
                continue
            month, day = int(m.group(1)), int(m.group(2))
            rows.append({
                "date": dt.date(YEAR, month, day),
                "a_task": cells[1], "a_state": cells[2],
                "b_task": cells[3], "b_state": cells[4],
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--today", help="覆盖「今天」，格式 YYYY-MM-DD（只用于自测）")
    a = ap.parse_args()
    today = dt.date.fromisoformat(a.today) if a.today else dt.date.today()

    rows = parse_rows(BOARD)
    if not rows:
        sys.exit("没解析到看板表格，先看 docs/双方每日任务.md 第七节的表头是不是变了")

    print(f"看板共 {len(rows)} 行；判断基准日：{today.isoformat()}\n")
    print("| 日期 | A | B | 距今 |")
    print("|---|---|---|---|")
    for r in rows:
        gap = (r["date"] - today).days
        tag = "今天" if gap == 0 else (f"未来 {gap} 天" if gap > 0 else f"过去 {-gap} 天")
        print(f"| {r['date'].month}/{r['date'].day} | {r['a_state']} | {r['b_state']} | {tag} |")

    problems = []
    for r in rows:
        if r["date"] <= today:
            continue                      # 今天及以前，打了勾都合法
        d = f"{r['date'].month}/{r['date'].day}"
        if "☑" in r["b_state"]:
            problems.append(f"B 在 {d}（未来 {(r['date'] - today).days} 天）已打勾：{r['b_task']}")
        if "☑" in r["a_state"] and "提前完成" not in r["a_state"]:
            problems.append(f"A 在 {d} 已打勾但没标「提前完成」，看板与事实不符：{r['a_task']}")

    print()
    if problems:
        print(f"❌ 发现 {len(problems)} 处超前：")
        for p in problems:
            print(f"  - {p}")
        print("\n按 docs/B线日程.md「三条硬规矩」第 2 条：一天只做今天那一张卡，做完就停。")
        return 1
    print("✅ 没有任何一格打在今天之后，排期没有被提前消耗。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
