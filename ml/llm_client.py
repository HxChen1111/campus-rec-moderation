"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx
"""
import json
import os
import re
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("", "rule-based-mock"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

EVIDENCE_PAT = re.compile(r"[\u4e00-\u9fa5]{2,8}(?:资料|答案|微信|论文|宿舍|身份证|手机号|住址)")
EVIDENCE_BREAKS = set("，。！？；：、,.!?;:\n\r\t")
EVIDENCE_TARGET_LEN = 16

VALID_LABELS = {"normal", "ad", "abuse", "privacy"}


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _expand_evidence_window(text, match):
    """以命中词为中心向两侧扩展, 遇到标点收边, 否则取 16 字窗口(12-20 内)。"""
    start, end = match.span()
    left = start
    while left > 0 and text[left - 1] not in EVIDENCE_BREAKS:
        left -= 1
    right = end
    while right < len(text) and text[right] not in EVIDENCE_BREAKS:
        right += 1

    if right - left <= EVIDENCE_TARGET_LEN:
        win_start, win_end = left, right
    else:
        need = max(0, EVIDENCE_TARGET_LEN - (end - start))
        left_add = need // 2
        right_add = need - left_add
        win_start = max(left, start - left_add)
        win_end = min(right, end + right_add)
        if win_end - win_start < EVIDENCE_TARGET_LEN:
            if win_start == left:
                win_end = min(right, win_start + EVIDENCE_TARGET_LEN)
            if win_end == right:
                win_start = max(left, win_end - EVIDENCE_TARGET_LEN)
    return text[win_start:win_end], [win_start, win_end]


def extract_evidence(text, label):
    """从原文中抽取可回溯证据, 返回 (片段, [start, end))。

    先用 EVIDENCE_PAT.finditer 定位命中词, 再围绕命中词扩展到标点或
    12-20 字窗口; 无命中时退回整句, 并保证片段与下标严格对齐。
    """
    if not isinstance(text, str) or label == "normal":
        return "", [0, 0]
    if not text:
        return "", [0, 0]
    match = next(EVIDENCE_PAT.finditer(text), None)
    if match is not None:
        return _expand_evidence_window(text, match)
    # 无命中: 退回整句(原文本身), 避免截取无意义的固定前缀
    return text, [0, len(text)]


def verify_evidence(text, evidence, span=None):
    """校验证据片段真实来自原文; 给出 span 时还要求与 [start, end) 下标对齐。"""
    if not isinstance(text, str) or not isinstance(evidence, str) or not evidence:
        return False
    if evidence not in text:
        return False
    if span is None:
        return True
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        return False
    start, end = span
    if isinstance(start, bool) or isinstance(end, bool):
        return False
    if not isinstance(start, int) or not isinstance(end, int):
        return False
    if start < 0 or end > len(text) or start >= end:
        return False
    return text[start:end] == evidence


def _balanced_object(raw):
    """三级解析用: 定位第一个 '{', 向后找第一个括号配平的 {...} 片段。"""
    m = re.search(r"\{", raw)
    if not m:
        return None
    start = m.start()
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(raw)):
        ch = raw[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return raw[start:i + 1]
    return None


def _load_audit_obj(candidate):
    if not candidate:
        return None
    try:
        obj = json.loads(candidate)
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
    if isinstance(obj, dict) and obj.get("label") in VALID_LABELS:
        return obj
    return None


def parse_moderation_json(raw):
    """三级解析审核输出: 返回 (obj, level), 全失败返回 (None, None)。"""
    if not isinstance(raw, str):
        return None, None
    candidates = [("strict", raw.strip())]
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.S | re.I)
    if fenced:
        candidates.append(("fence", fenced.group(1).strip()))
    balanced = _balanced_object(raw)
    if balanced is not None:
        candidates.append(("balanced", balanced))
    for level, candidate in candidates:
        obj = _load_audit_obj(candidate)
        if obj is not None:
            return obj, level
    return None, None


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        default_url, default_model = PROFILES.get(self.backend, PROFILES["local"])
        if self.backend == "mock":
            # mock 后端不走 URL, 避免模型名错位到 local 配置
            self.base_url = ""
            self.model = model or os.getenv("LLM_MODEL") or default_model
        else:
            self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
            self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.calls = 0
        # 后端不可用时的静默降级标记: 供响应体如实上报, 避免"假装用了真模型"
        self.last_backend_fallback = None

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        self.last_backend_fallback = None
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload, self.api_key)
            return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
            # 线上模型不可用时自动降级, 保证课堂演示不中断;
            # 但必须留下标记, 让调用方把这一次如实标成 degraded（不静默冒充真模型）
            self.last_backend_fallback = f"后端不可用({self.backend} {self.base_url}), 已改用规则替身"
            return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = "ad" if re.search(r"微信|代写|刷单|返利|代理", text) else \
                "abuse" if re.search(r"脑子|笑死|滚|丢人|配", text) else \
                "privacy" if re.search(r"身份证|手机号|住址|钥匙", text) else "normal"
        return json.dumps({"label": label, "confidence": 0.62,
                           "evidence": EVIDENCE_PAT.search(text).group(0)
                           if EVIDENCE_PAT.search(text) else text[:8]})

    # ---------- 业务方法 ----------
    def moderate(self, text):
        """输出严格 JSON: label / confidence / evidence; 失败重试一次后显式降级。"""
        system = ("你是校园社群内容审核员, 只输出 JSON, "
                  "字段为 label(normal/ad/abuse/privacy), "
                  "confidence(0-1), evidence(原文片段)。")
        raw = self.chat([
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ])
        obj, _ = parse_moderation_json(raw)
        if obj is None:
            raw = self.chat([
                {"role": "system", "content": system + " 只输出 JSON，不要任何解释。"},
                {"role": "user", "content": text},
            ])
            obj, _ = parse_moderation_json(raw)
        if obj is None:
            return {"label": "unknown", "confidence": 0.0, "evidence": "",
                    "evidence_span": [0, 0],
                    "degraded": True,
                    "fallback_reason": self.last_backend_fallback
                    or "三级解析与 1 次重试均失败"}
        label = str(obj["label"])
        obj["label"] = label
        obj.setdefault("confidence", 0.0)
        evidence, span = extract_evidence(text, label)
        assert evidence == text[span[0]:span[1]], "evidence span mismatch"
        if label == "normal":
            assert evidence == "" and span == [0, 0]
        else:
            assert verify_evidence(text, evidence, span), "evidence verify failed"
        obj["evidence"] = evidence
        obj["evidence_span"] = span
        obj["degraded"] = False
        obj["fallback_reason"] = None
        if self.last_backend_fallback:
            obj["degraded"] = True
            obj["fallback_reason"] = self.last_backend_fallback
        return obj

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')