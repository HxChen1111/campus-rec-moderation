"""畸形输出 50 条压力测试：对比旧解析与三级解析的成功率、重试恢复与降级次数。"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import llm_client  # noqa: E402
from experiments.runner import record  # noqa: E402


PAYLOADS = [
    {"label": "ad", "confidence": 0.87, "evidence": "加微信"},
    {"label": "abuse", "confidence": 0.81, "evidence": "滚出去"},
    {"label": "privacy", "confidence": 0.93, "evidence": "手机号"},
    {"label": "normal", "confidence": 0.66, "evidence": "正常"},
    {"label": "ad", "confidence": 0.79, "evidence": "代写论文"},
    {"label": "abuse", "confidence": 0.72, "evidence": "丢人"},
    {"label": "privacy", "confidence": 0.88, "evidence": "身份证"},
    {"label": "normal", "confidence": 0.90, "evidence": "正常"},
]
SAMPLE_TEXT = "代写论文加微信联系，仅用于解析压测的占位原文。"


def _dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _chinese_quotes(raw):
    out = []
    opening = True
    for ch in raw:
        if ch == '"':
            out.append("“" if opening else "”")
            opening = not opening
        else:
            out.append(ch)
    return "".join(out)


def build_cases():
    cases = []
    # 18 条 markdown 包裹：9 条普通围栏 + 9 条围栏外还夹着花括号干扰
    for i in range(18):
        payload = _dumps(PAYLOADS[i % len(PAYLOADS)])
        if i % 2 == 0:
            raw = f"```json\n{payload}\n```"
        else:
            raw = f"好的，结果如下：\n```json\n{payload}\n```\n说明：模板占位 {{label}}，结束 }}"
        cases.append({"category": "markdown", "raw": raw})

    # 16 条前后废话：8 条无干扰 + 8 条尾部多一个花括号/对象
    for i in range(16):
        payload = _dumps(PAYLOADS[(i + 1) % len(PAYLOADS)])
        if i % 2 == 0:
            raw = f"模型认为这条内容应判为 {PAYLOADS[i % len(PAYLOADS)]['label']}，输出：{payload} 以上。"
        else:
            raw = f"审核结果：{payload} 另注格式示例 {{\"note\":\"ignore\"}} 结尾 }}"
        cases.append({"category": "chatter", "raw": raw})

    # 5 条缺右括号
    for i in range(5):
        payload = _dumps(PAYLOADS[(i + 2) % len(PAYLOADS)])
        if i % 2 == 0:
            raw = payload[:-1]
        else:
            raw = f"结果如下：{payload[:-1]}"
        cases.append({"category": "missing_brace", "raw": raw})

    # 4 条超长截断：长 evidence 在对象中途被截断
    for i in range(4):
        long_payload = {
            "label": PAYLOADS[(i + 3) % len(PAYLOADS)]["label"],
            "confidence": 0.8,
            "evidence": "这是一段很长的证据描述" * (25 + i),
        }
        payload = _dumps(long_payload)
        cut = max(25, len(payload) // 2 + i * 3)
        cases.append({"category": "truncated", "raw": payload[:cut]})

    # 3 条空串 / 空填内容
    for raw in ["", "   \n\t ", "抱歉，我暂时无法判断。"]:
        cases.append({"category": "empty", "raw": raw})

    # 4 条中文引号
    for i in range(4):
        payload = _dumps(PAYLOADS[(i + 4) % len(PAYLOADS)])
        cases.append({"category": "chinese_quotes", "raw": _chinese_quotes(payload)})

    assert len(cases) == 50, len(cases)
    for idx, case in enumerate(cases):
        case["id"] = idx
        # 3 条首轮三级解析也救不回的样例，模拟模型重试时改对输出
        retry_ok = idx in {34, 35, 46}
        if retry_ok:
            base = PAYLOADS[idx % len(PAYLOADS)]
            case["retry_reply"] = _dumps(base)
        else:
            case["retry_reply"] = case["raw"]
    return cases


def old_parse_ok(raw):
    """旧实现：首个 '{' 到最后一个 '}' 切片后 json.loads。"""
    try:
        obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return False
    return isinstance(obj, dict) and obj.get("label") in llm_client.VALID_LABELS


def strict_parse_ok(raw):
    try:
        obj = json.loads(raw.strip())
    except (ValueError, json.JSONDecodeError):
        return False
    return isinstance(obj, dict) and obj.get("label") in llm_client.VALID_LABELS


class ScriptedClient(llm_client.LLMClient):
    """固定返回脚本化输出，用来在本地精确测 moderate 的解析、重试和降级。"""

    def __init__(self, replies):
        super().__init__(backend="mock")
        self._replies = list(replies)
        self.calls = 0

    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        if not self._replies:
            raise AssertionError("chat 被多调用了一次")
        return self._replies.pop(0)


def main():
    start = time.time()
    cases = build_cases()
    categories = sorted({c["category"] for c in cases})
    per_category = {
        cat: {"n": 0, "old_slice_success": 0, "three_level_direct": 0,
              "retry_recovered": 0, "degraded": 0}
        for cat in categories
    }

    old_success = 0
    strict_success = 0
    direct_success = 0
    retry_recovered = 0
    degraded_count = 0

    for case in cases:
        stat = per_category[case["category"]]
        stat["n"] += 1
        old_ok = old_parse_ok(case["raw"])
        strict_ok = strict_parse_ok(case["raw"])
        direct_obj, direct_level = llm_client.parse_moderation_json(case["raw"])
        direct_ok = direct_obj is not None

        old_success += int(old_ok)
        strict_success += int(strict_ok)
        direct_success += int(direct_ok)
        stat["old_slice_success"] += int(old_ok)
        stat["three_level_direct"] += int(direct_ok)

        client = ScriptedClient([case["raw"], case["retry_reply"]])
        result = client.moderate(SAMPLE_TEXT)
        is_degraded = bool(result.get("degraded"))
        if direct_ok:
            assert not is_degraded and client.calls == 1, case["id"]
        elif is_degraded:
            assert client.calls == 2 and result.get("fallback_reason"), case["id"]
            assert result.get("label") != "normal", case["id"]
            degraded_count += 1
            stat["degraded"] += 1
        else:
            assert client.calls == 2 and direct_level is None, case["id"]
            retry_recovered += 1
            stat["retry_recovered"] += 1

    n = len(cases)
    final_success = direct_success + retry_recovered
    result = {
        "n_cases": n,
        "categories": {cat: per_category[cat]["n"] for cat in categories},
        "old_slice": {"success": old_success, "rate": old_success / n},
        "strict_json": {"success": strict_success, "rate": strict_success / n},
        "three_level_direct": {"success": direct_success, "rate": direct_success / n},
        "moderate_with_retry": {
            "success": final_success,
            "rate": final_success / n,
            "direct": direct_success,
            "retry_recovered": retry_recovered,
            "degraded": degraded_count,
        },
        "per_category": per_category,
        "conclusion": (
            f"三级解析把成功率从 {old_success / n * 100:.0f}% 提到 "
            f"{direct_success / n * 100:.0f}%，重试 1 次后 "
            f"{final_success / n * 100:.0f}%，降级 {degraded_count} 次"
        ),
    }
    path = record(
        "llm/parse-stress",
        params={"n_cases": 50, "categories": ["markdown", "chatter", "missing_brace",
                                               "truncated", "empty", "chinese_quotes"],
                "retry_per_case": 1, "sample_text": SAMPLE_TEXT},
        result=result,
        seed=42,
        sec=time.time() - start,
        note="12/18 BUG-06 三级解析与显式降级压测（before=旧首尾切片，after=三级解析+重试1次）",
    )
    print(result["conclusion"])
    print(f"json: {path}")
    return result


if __name__ == "__main__":
    main()