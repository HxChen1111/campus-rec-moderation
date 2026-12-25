"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import time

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
NEIGHBORS = [np.where(W[_u] > 0)[0].tolist() for _u in range(N_U)]
ITEM_CLICKS = [int(R[:, _j].sum()) for _j in range(N_I)]

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": {}, "audit": [],
          "perf_audit": []}


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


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
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    return {"audit": res, "published": res["label"] == "normal"}


def _verifiable_reason(user_idx, item_idx):
    """现算一条推荐的可核验依据，返回 (reason_type, 理由文本, 事实字典, 来源)。"""
    cat = ITEM_CATS[item_idx]
    same_cat = int(sum(R[user_idx, k] for k in CATEGORY_INDEX[cat]))
    social_clicks = int(sum(R[nb, item_idx] for nb in NEIGHBORS[user_idx]))
    item_clicks = ITEM_CLICKS[item_idx]

    if social_clicks > 0:
        reason_type = "social"
        reason_text = f"同班 {social_clicks} 人点击，同类别读过 {same_cat} 篇"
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
    sources = {
        "same_category_read": "items.csv(category) + interactions.csv(user_id,item_id)",
        "same_class_clickers": "social.csv(src,dst) + interactions.csv(user_id,item_id)",
        "item_clicks": "interactions.csv(item_id)",
    }
    return reason_type, reason_text, facts, sources


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    if user_id not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    ck = f"{user_id}:{k}"
    if ck in ENGINE["cache"]:
        resp = JSONResponse(ENGINE["cache"][ck])
        resp.headers["X-Perf-Cache"] = "hit"
        resp.headers["X-Perf-Total-Ms"] = "0.0000"
        return resp
    t_request = time.perf_counter()
    i = int(user_id[1:]) - 1

    t0 = time.perf_counter()
    S = ENGINE["rec"].score(R)
    score_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    # 过滤掉该用户已经交互过的内容, 只保留未读候选（BUG-02）
    # 与离线 precision_at_k 共用 ml/recommend.py 的 rec_candidates（PR #1 已合入 dev）
    cand = RC.rec_candidates(S, R, i, k)
    items = {it["item_id"]: it for it in DATA["items"]}
    sort_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    out = []
    for j in cand:
        j = int(j)
        it = items[f"i{j + 1:04d}"]
        reason_type, reason_text, facts, sources = _verifiable_reason(i, j)
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "reason": ENGINE["llm"].explain(user_id, it["title"], reason_text),
                    "reason_type": reason_type,
                    "reason_facts": facts,
                    "reason_sources": sources})
    explain_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    ENGINE["cache"][ck] = out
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
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"])}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
