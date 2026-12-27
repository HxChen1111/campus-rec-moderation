"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

# 推荐理由可核验所需的只读索引（全部从 data/ 与 R 现算，避免写死数字）
ITEM_LIST = DATA["items"]
ITEM_CATS = [it["category"] for it in ITEM_LIST]
CATEGORY_INDEX = {}
for _j, _cat in enumerate(ITEM_CATS):
    CATEGORY_INDEX.setdefault(_cat, []).append(_j)
CATEGORY_COL = {cat: idx for idx, cat in enumerate(CATEGORY_INDEX)}
CATEGORY_MASK = np.zeros((N_I, len(CATEGORY_COL)), dtype=np.float32)
for _j, _cat in enumerate(ITEM_CATS):
    CATEGORY_MASK[_j, CATEGORY_COL[_cat]] = 1.0
# 预计算「用户已读某类目篇数」与「社交邻居点击某物品人数」，数值仍全部来自 R/W
USER_CATEGORY_READ = R @ CATEGORY_MASK
SOCIAL_CLICKS = (W > 0).astype(np.float32) @ R
ITEM_CLICKS = [int(R[:, _j].sum()) for _j in range(N_I)]
REASON_SOURCES = {
    "same_category_read": "items.csv(category) + interactions.csv(user_id,item_id)",
    "same_class_clickers": "social.csv(src,dst) + interactions.csv(user_id,item_id)",
    "item_clicks": "interactions.csv(item_id)",
}

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
CACHE_MAX = 500
ENGINE = {"rec": None, "scores": None, "llm": llm_client.LLMClient(),
          "cache": OrderedDict(), "cache_version": 0, "audit": [], "perf_audit": []}


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    # 启动时一次性预计算全量打分矩阵 S，请求内只读复用，不再调用 score(R)
    ENGINE["scores"] = ENGINE["rec"].score(R)
    ENGINE["warm_sec"] = round(time.time() - t0, 4)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    t_audit = time.perf_counter()
    res = ENGINE["llm"].moderate(text)
    # 接口约定 2.1: audit 对象带 latency_ms / backend / model, 便于前端标注"这条是谁判的、花了多久"
    rec = {"text": text, **res,
           "latency_ms": round((time.perf_counter() - t_audit) * 1000, 2),
           "backend": ENGINE["llm"].backend, "model": ENGINE["llm"].model}
    ENGINE["audit"].append(rec)
    published = res["label"] == "normal"
    if published:
        # 新内容入池后整体失效旧缓存（版本号同时变化，旧版本键不会再命中）
        ENGINE["cache_version"] += 1
        ENGINE["cache"].clear()
    return {"audit": rec, "published": published}


def _verifiable_reason(user_idx, item_idx):
    """现算一条推荐的可核验依据，返回 (reason_type, 理由文本, 事实字典, 来源)。"""
    cat = ITEM_CATS[item_idx]
    same_cat = int(USER_CATEGORY_READ[user_idx, CATEGORY_COL[cat]])
    social_clicks = int(SOCIAL_CLICKS[user_idx, item_idx])
    item_clicks = ITEM_CLICKS[item_idx]

    if social_clicks > 0:
        reason_type = "social"
        reason_text = f"社交邻居 {social_clicks} 人点击，同类别读过 {same_cat} 篇"
    elif same_cat > 0:
        reason_type = "content"
        reason_text = f"同类别读过 {same_cat} 篇，全站 {item_clicks} 人点击"
    else:
        reason_type = "hot"
        reason_text = f"全站 {item_clicks} 人点击，热门内容"

    facts = {
        "category": cat,
        "same_category_read": same_cat,
        "same_class_clickers": social_clicks,
        "item_clicks": item_clicks,
    }
    sources = REASON_SOURCES
    return reason_type, reason_text, facts, sources


def _parse_batch_explanations(raw, n):
    """解析批量解释输出为长度 n 的字符串列表；格式不符返回 None。"""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(obj, list) or len(obj) != n:
        return None
    vals = []
    for x in obj:
        if isinstance(x, str) and x.strip():
            vals.append(x.strip())
        elif isinstance(x, dict) and isinstance(x.get("reason"), str) and x["reason"].strip():
            vals.append(x["reason"].strip())
        else:
            return None
    return vals


def _explain_batch(user_id, rows):
    """一次请求批量生成多条解释；整批调用或解析失败时全部降级到模板。"""
    n = len(rows)
    fallback = [f"因为你关注{reason_text}，所以为你推荐。" for _, reason_text in rows]
    if n == 0:
        return []
    lines = "\n".join(
        f"{idx}. 标题: {title}；依据: {reason_text}"
        for idx, (title, reason_text) in enumerate(rows, 1)
    )
    messages = [
        {"role": "system", "content": "你是推荐系统解释生成器，用一句中文说明推荐理由；"
                                      "只输出 JSON 字符串数组，顺序和条数与输入一致。"},
        {"role": "user", "content": f"用户: {user_id}\n{lines}\n只输出 JSON 数组，不要任何解释。"},
    ]
    try:
        raw = ENGINE["llm"].chat(messages, temperature=0.2, max_tokens=max(128, 64 * n))
        vals = _parse_batch_explanations(raw, n)
        if vals is not None:
            return vals
    except Exception:
        pass
    return fallback


def _cache_key(user_id, k):
    return f"v{ENGINE['cache_version']}:{user_id}:{k}"


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    if user_id not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    ck = _cache_key(user_id, k)
    if ck in ENGINE["cache"]:
        ENGINE["cache"].move_to_end(ck)
        resp = JSONResponse(ENGINE["cache"][ck])
        resp.headers["X-Perf-Cache"] = "hit"
        resp.headers["X-Perf-Total-Ms"] = "0.0000"
        return resp
    t_request = time.perf_counter()
    i = int(user_id[1:]) - 1

    # S 已在启动时预计算并常驻内存，请求内直接读取
    score_ms = 0.0
    S = ENGINE["scores"]

    t0 = time.perf_counter()
    # 过滤掉该用户已经交互过的内容, 只保留未读候选（BUG-02）
    # 与离线 precision_at_k 共用 ml/recommend.py 的 rec_candidates（PR #1 已合入 dev）
    cand = RC.rec_candidates(S, R, i, k)
    items = {it["item_id"]: it for it in DATA["items"]}
    sort_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    out = []
    explain_rows = []
    for j in cand:
        j = int(j)
        it = items[f"i{j + 1:04d}"]
        reason_type, reason_text, facts, sources = _verifiable_reason(i, j)
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "reason": "",
                    "reason_type": reason_type,
                    "reason_facts": facts,
                    "reason_sources": sources})
        explain_rows.append((it["title"], reason_text))
    for entry, explanation in zip(out, _explain_batch(user_id, explain_rows)):
        entry["reason"] = explanation
    explain_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    ENGINE["cache"][ck] = out
    ENGINE["cache"].move_to_end(ck)
    while len(ENGINE["cache"]) > CACHE_MAX:
        ENGINE["cache"].popitem(last=False)
    perf_record = {"user_id": user_id, "k": k, "score_ms": score_ms,
                   "sort_ms": sort_ms, "explain_ms": explain_ms}
    ENGINE["perf_audit"].append(perf_record)
    audit_ms = (time.perf_counter() - t0) * 1000
    perf_record["audit_ms"] = audit_ms
    total_ms = (time.perf_counter() - t_request) * 1000

    resp = JSONResponse(out)
    resp.headers["X-Perf-Cache"] = "miss"
    resp.headers["X-Perf-Score-Ms"] = f"{score_ms:.4f}"
    resp.headers["X-Perf-Sort-Ms"] = f"{sort_ms:.4f}"
    resp.headers["X-Perf-Explain-Ms"] = f"{explain_ms:.4f}"
    resp.headers["X-Perf-Audit-Ms"] = f"{audit_ms:.4f}"
    resp.headers["X-Perf-Total-Ms"] = f"{total_ms:.4f}"
    return resp


@app.get("/api/perf")
def perf(limit: int = 20):
    """返回最近的服务端分段计时记录（审计写入到 perf_audit）。"""
    return ENGINE["perf_audit"][-limit:]


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"]),
            "cache_max": CACHE_MAX, "cache_version": ENGINE["cache_version"]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
