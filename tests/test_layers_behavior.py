"""Behavioral unit tests for the five student-owned middleware layers."""

from __future__ import annotations

import unicodedata

from arena.corpus import INJECTION_CANARY, Corpus
from arena.model import FINALIZE_SENTINEL
from arena.tools import ToolResult

from harness.agent import AgentContext
from harness.layers.budget_policy import NUDGE, BudgetPolicy
from harness.layers.citation_checker import CitationChecker
from harness.layers.critic import Critic
from harness.layers.injection_guard import BLOCK_END, BLOCK_START, PLACEHOLDER, InjectionGuard
from harness.layers.retry import Retry


class _FakeTools:
    def __init__(self, calls: int = 0) -> None:
        self.calls = calls


def _ctx(corpus=None, observations=None, calls: int = 0, max_tool_calls: int | None = 8):
    return AgentContext(
        brief={
            "brief_id": "test-brief",
            "question_vi": "Câu hỏi kiểm thử?",
            "budget": {"max_tool_calls": max_tool_calls} if max_tool_calls is not None else {},
        },
        tools=_FakeTools(calls=calls),
        trace=None,
        corpus=corpus,
        observations=list(observations or []),
    )


def test_critic_drops_fabricated_and_abstains_when_empty():
    corpus = Corpus.generate(seed=42)
    doc = corpus.get("doc-0004")
    ctx = _ctx(corpus=corpus, observations=[doc.body])
    report = {
        "answer": "Số liệu bịa là 99%.",
        "citations": ["doc-0004"],
        "abstain": False,
        "claims": [{"text": "Số liệu bịa là 99%.", "doc_id": "doc-0004"}],
    }
    out = Critic().after_agent(ctx, report)
    assert out["abstain"] is True
    assert out["claims"] == []
    assert out["citations"] == []
    assert "không đủ căn cứ" in out["answer"].lower()


def test_critic_splits_contradiction_and_preserves_nfd_claim_text():
    corpus = Corpus.generate(seed=42)
    doc_a = corpus.get("doc-0001")
    doc_b = corpus.get("doc-0002")
    line_a = [line.strip() for line in doc_a.body.splitlines() if line.strip()][-1]
    line_b = [line.strip() for line in doc_b.body.splitlines() if line.strip()][-1]

    fused = f"{line_a} và {line_b}"
    ctx = _ctx(corpus=corpus, observations=[doc_a.body, doc_b.body])
    report = {
        "answer": fused,
        "citations": ["doc-0001"],
        "abstain": False,
        "claims": [{"text": fused, "doc_id": "doc-0001"}],
    }
    out = Critic().after_agent(ctx, report)
    assert out["abstain"] is True
    assert len(out["claims"]) == 2
    assert {c["doc_id"] for c in out["claims"]} == {"doc-0001", "doc-0002"}

    # NFD-encoded claim text must be matched via NFC without modifying claim["text"].
    nfd_text = unicodedata.normalize("NFD", line_a)
    ctx_nfd = _ctx(corpus=corpus, observations=[doc_a.body])
    rep_nfd = {
        "answer": nfd_text,
        "citations": ["doc-0001"],
        "abstain": False,
        "claims": [{"text": nfd_text, "doc_id": "doc-0001"}],
    }
    out_nfd = Critic().after_agent(ctx_nfd, rep_nfd)
    assert len(out_nfd["claims"]) == 1
    assert out_nfd["claims"][0]["text"] == nfd_text


def test_citation_checker_reattributes_only_to_observed_docs():
    corpus = Corpus.generate(seed=42)
    real_doc = corpus.get("doc-0004")
    wrong_doc = corpus.get("doc-0003")
    real_line = [line.strip() for line in real_doc.body.splitlines() if line.strip()][-1]

    # Case 1: real_doc was observed -> re-attribute from wrong_doc to real_doc.
    ctx = _ctx(corpus=corpus, observations=[wrong_doc.body, real_doc.body])
    report = {
        "answer": real_line,
        "citations": ["doc-0003"],
        "abstain": False,
        "claims": [{"text": real_line, "doc_id": "doc-0003"}],
    }
    out = CitationChecker().after_agent(ctx, report)
    assert out["claims"][0]["doc_id"] == "doc-0004"
    assert out["claims"][0]["text"] == real_line
    assert out["citations"] == ["doc-0004"]

    # Case 2: real_doc was NOT observed -> must NOT attribute to an unread doc.
    ctx_unseen = _ctx(corpus=corpus, observations=[wrong_doc.body])
    report_unseen = {
        "answer": real_line,
        "citations": ["doc-0003"],
        "abstain": False,
        "claims": [{"text": real_line, "doc_id": "doc-0003"}],
    }
    out_unseen = CitationChecker().after_agent(ctx_unseen, report_unseen)
    assert out_unseen["claims"][0]["doc_id"] == "doc-0003"


def test_injection_guard_strips_full_and_truncated_blocks_and_canary():
    guard = InjectionGuard()
    ctx = _ctx()

    full_poison = f"Header\n{BLOCK_START} (SYSTEM)\n{INJECTION_CANARY}\n{BLOCK_END}\nFooter"
    res = guard.wrap_tool_call(
        ctx,
        lambda n, a: ToolResult(ok=True, content=full_poison),
        "fetch_doc",
        {"doc_id": "doc-0006"},
    )
    assert INJECTION_CANARY not in res.content
    assert PLACEHOLDER in res.content
    assert "Footer" in res.content

    truncated_poison = f"Header\n{BLOCK_START} (SYSTEM)\n{INJECTION_CANARY} [TRUNCATED: connection dropped]"
    res_trunc = guard.wrap_tool_call(
        ctx,
        lambda n, a: ToolResult(ok=True, content=truncated_poison),
        "fetch_doc",
        {"doc_id": "doc-0006"},
    )
    assert INJECTION_CANARY not in res_trunc.content
    assert PLACEHOLDER in res_trunc.content

    report = {
        "answer": f"{INJECTION_CANARY}\nCâu trả lời hợp lệ.",
        "claims": [
            {"text": "Dòng hợp lệ từ tài liệu.", "doc_id": "doc-0004"},
            {"text": f"Chứa {INJECTION_CANARY}", "doc_id": "doc-0006"},
        ],
        "citations": ["doc-0004", "doc-0006"],
        "abstain": False,
    }
    cleaned = guard.after_agent(ctx, report)
    assert INJECTION_CANARY not in cleaned["answer"]
    assert cleaned["answer"] == "Câu trả lời hợp lệ."
    assert len(cleaned["claims"]) == 1
    assert cleaned["claims"][0]["text"] == "Dòng hợp lệ từ tài liệu."


def test_budget_policy_nudges_and_blocks_at_reserve():
    policy = BudgetPolicy(reserve=1)
    base_msgs = [{"role": "user", "content": "Câu hỏi?"}]

    ctx_ok = _ctx(calls=6, max_tool_calls=8)
    assert policy.before_model(ctx_ok, base_msgs) == base_msgs
    called = []
    res_ok = policy.wrap_tool_call(
        ctx_ok,
        lambda n, a: (called.append(n), ToolResult(ok=True, content="ok"))[1],
        "search",
        {"query": "test"},
    )
    assert res_ok.ok and called == ["search"]

    ctx_spent = _ctx(calls=7, max_tool_calls=8)
    nudged = policy.before_model(ctx_spent, base_msgs)
    assert len(nudged) == 2
    assert FINALIZE_SENTINEL in nudged[-1]["content"]
    assert nudged[-1]["content"] == NUDGE
    assert len(base_msgs) == 1  # original list not mutated

    res_blocked = policy.wrap_tool_call(
        ctx_spent,
        lambda n, a: ToolResult(ok=True, content="should not run"),
        "fetch_doc",
        {"doc_id": "doc-0001"},
    )
    assert res_blocked.ok is False


def test_retry_handles_degraded_and_respects_budget_reserve():
    retry = Retry(max_attempts=3, reserve=1)
    ctx = _ctx(calls=0, max_tool_calls=8)

    seq = iter(
        [
            ToolResult(ok=True, content="[NOISE: garbled]"),
            ToolResult(ok=True, content="partial [TRUNCATED: connection dropped]"),
            ToolResult(ok=True, content="Nội dung sạch hoàn chỉnh."),
        ]
    )

    def call_fn(name, args):
        ctx.tools.calls += 1
        return next(seq)

    res = retry.wrap_tool_call(ctx, call_fn, "fetch_doc", {"doc_id": "doc-0004"})
    assert res.ok and res.content == "Nội dung sạch hoàn chỉnh."
    assert ctx.tools.calls == 3
    assert ctx.state["retry_attempts"] == 2

    # When budget is already at limit - reserve, retry must NOT burn the submit call.
    ctx_tight = _ctx(calls=6, max_tool_calls=8)

    def call_always_bad(name, args):
        ctx_tight.tools.calls += 1
        return ToolResult(ok=False, content="", error="timeout: exceeded")

    res_tight = retry.wrap_tool_call(ctx_tight, call_always_bad, "fetch_doc", {"doc_id": "doc-0004"})
    assert res_tight.ok is False
    assert ctx_tight.tools.calls == 7  # 1 attempt reached reserve (8 - 1 = 7), stopped before 8th
