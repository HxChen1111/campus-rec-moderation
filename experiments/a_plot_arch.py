# -*- coding: utf-8 -*-
"""画模块图（报告 1.1）。左列=数据→特征→算法，中列=大模型/服务引擎/实验链路，右列=接口→前端。

几何按"先算格子再放字"的顺序写死，避免文本框互相压字；所有箭头走格间留白。
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figs", "fig_arch.png")

for fam in ["PingFang SC", "Heiti SC", "Songti SC", "Noto Sans CJK SC", "SimHei"]:
    if fam in {f.name for f in matplotlib.font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False

W, H = 14.4, 8.2
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

EDGE = "#565656"
FILL = {"data": "#eceae4", "feat": "#e6eef7", "algo": "#fde6e3",
        "llm": "#fde6e3", "srv": "#fff4d8", "api": "#dff0e6",
        "ui": "#e5eefc", "exp": "#f4e9f8", "note": "#f5f5f5"}

# 格子：(x, y, w, h)
C1, C2, C3 = 0.40, 5.05, 9.75
W1, W2, W3 = 4.05, 4.25, 4.25
R1, R2, R3 = 1.20, 3.20, 5.25
HGT = 1.62


def box(key, x, y, w, h, title, lines, fs_body=9.4, fs_title=11.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.10",
                                linewidth=1.0, edgecolor=EDGE,
                                facecolor=FILL[key], zorder=2))
    ax.text(x + 0.18, y + h - 0.22, title, fontsize=fs_title, fontweight="bold",
            va="top", ha="left", zorder=3, color="#1f1f1f")
    if lines:
        ax.text(x + 0.18, y + h - 0.62, "\n".join(lines), fontsize=fs_body,
                va="top", ha="left", linespacing=1.62, zorder=3, color="#222222")


def arrow(p1, p2, label="", rad=0.0, ls="-", both=False, lx=0.0, ly=0.0, fs=8.6):
    style = "<|-|>" if both else "-|>"
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=14,
                                 linewidth=1.15, linestyle=ls, color=EDGE, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((p1[0] + p2[0]) / 2 + lx, (p1[1] + p2[1]) / 2 + ly, label,
                fontsize=fs, color="#333333", ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92))


# ---------------- 左列：数据 → 特征 → 算法 ----------------
box("data", C1, R1, W1, HGT, "数据层   data/*.csv", [
    "D1 交互 5290 条（320 用户 × 60 内容）",
    "D2 文本 900 行 = 121 篇原文",
    "D3 社交 971 条边；D4 情境 5290"])

box("feat", C1, R2, W1, HGT, "特征与切分   ml/data.py", [
    "build_matrix → 0/1 隐式反馈 R",
    "char 特征 + 行 L2 归一（BUG-05）",
    "按原文分组切分 716 / 184"])

box("algo", C1, R3, W1, HGT, "算法层   ml/*.py（有监督/推荐/聚类）", [
    "有监督：LR / KNN / 高斯 NB / CART",
    "推荐：Popularity·ItemKNN·MF·SocialMF",
    "聚类：K-Means + 轮廓 / 种子间 ARI"], fs_title=10.4)

# ---------------- 中列 ----------------
box("llm", C2, R3, W2, HGT, "大模型   ml/llm_client.py", [
    "6 种后端统一协议（默认 mock）",
    "三级解析 + 1 次重试 → 显式 degraded",
    "证据窗口 + span 自证（BUG-03）"])

box("srv", C2, R2, W2, HGT, "服务引擎   app/main.py", [
    "启动预计算 S + 版本化缓存（BUG-07）",
    "解释批处理、分段计时",
    "warm_sec / cache_version 可查"])

box("exp", C2, R1, W2, HGT, "实验链路   experiments/", [
    "19 个脚本 a_*.py / b_*.py（直接 import ml/*）",
    "→ runs/<模块>/<实验>/<时间戳>.json",
    "→ docs/数字台账.md（134 条）"])

# ---------------- 右列 ----------------
box("api", C3, R2, W3, HGT, "HTTP 接口（6 个）", [
    "login · publish · recommend",
    "audit · stats · perf",
    "错误统一 {\"detail\"} + 4xx 语义"])

box("ui", C3, R3, W3, HGT, "前端四页面（单页）", [
    "登录 → 发布（拦截提示）",
    "推荐流（看理由）→ 审核记录（高亮证据）",
    "degraded 记录标灰，不伪装正常"])

box("note", C3, R1, W3, HGT, "验收口径", [
    "四页闭环 5 步（docs/联调记录.md）",
    "异常三件：后端不可用 / 解析失败 / 空列表",
    "现场抽验：脚本 → JSON → 台账 三方一致"])

# ---------------- 箭头（全部走格间留白） ----------------
arrow((C1 + W1 / 2, R1 + HGT), (C1 + W1 / 2, R2), "读 CSV", lx=0.62)
arrow((C1 + W1 / 2, R2 + HGT), (C1 + W1 / 2, R3), "X, y, R", lx=0.72)
arrow((C2 + W2 / 2, R3), (C2 + W2 / 2, R2 + HGT), "调用 moderate / explain", lx=1.5)
arrow((C2 + W2, R2 + HGT / 2), (C3, R2 + HGT / 2), "JSON", lx=-0.30, ly=0.22)
arrow((C3 + W3 / 2, R2 + HGT), (C3 + W3 / 2, R3), "fetch()", lx=0.62)
arrow((C2 + W2, R1 + 0.50), (C3, R1 + 0.50), "证据", ls="--", ly=0.24)

ax.text(7.2, 0.62,
        "答辩现场抽验路径：实验脚本 → JSON 产物 → 台账数字，三处一致（a_audit_numbers.py 输出 134/134）",
        fontsize=9.4, color="#3a3a3a", ha="center", va="center")
ax.text(7.2, 7.75,
        "图 1-1  系统模块与数据流（改造只发生在算法 / 大模型 / 服务三层，整体架构不变）",
        fontsize=12.2, fontweight="bold", ha="center", va="center", color="#1a1a1a")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print("saved ->", OUT)
