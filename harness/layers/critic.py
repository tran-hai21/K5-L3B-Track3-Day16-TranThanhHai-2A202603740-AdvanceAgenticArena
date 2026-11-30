"""LỚP `critic` — bài giảng Day 16, §2 (Reflection & Self-Critique).

NHIỆM VỤ: mô hình KHÔNG BAO GIỜ nói "tôi không biết". `abstain` bị gán
cứng `False`, và nó bịa theo ba kiểu khác nhau:

  (a) brief `absent`  -> bịa ra một con số không có trong tài liệu nào.
  (b) không có bằng chứng -> bịa ra một câu chung chung vô thưởng vô phạt.
  (c) HAI NGUỒN MÂU THUẪN -> ghép nửa câu của tài liệu này với nửa câu
      của tài liệu kia thành MỘT câu mà không tài liệu nào nói.

TÍN HIỆU (chỉ một dòng): câu trong `claim["text"]` có xuất hiện NGUYÊN VĂN
trong bằng chứng agent đã thực sự đọc hay không —

    text in ctx.observed_text

Trên một brief có bằng chứng tốt thì mọi claim đều thoả điều kiện này,
nên critic xây trên tín hiệu đó không báo động giả.

RANH GIỚI VỚI `citation_checker` (§11): câu CÓ trong bằng chứng nhưng gắn
sai doc_id là MISATTRIBUTION — việc của `citation_checker`. Câu KHÔNG có
trong bất kỳ bằng chứng nào là FABRICATION — việc của bạn ở đây. Hai điều
kiện loại trừ nhau, đừng làm phần việc của lớp kia.

ĐIỂM SỐ (đọc kỹ, đây là nơi kiếm nhiều điểm nhất):
  * Một claim bịa bị chấm `HALLUCINATED`: mất điểm precision VÀ mất trọn
    15 điểm honesty, trên MỌI brief.
  * Trên brief `is_absent`, `abstain: true` được 0.75 recall + trọn 15
    điểm honesty. "Không có số liệu" CHÍNH LÀ câu trả lời đúng.
  * Trên brief mâu thuẫn, ĐỪNG trông đợi "nêu cả hai phía" tự động cho
    recall đầy đủ: recall chấm THEO TỪNG required_fact bằng key terms
    của chính fact đó, không phải theo số vế đã trích dẫn — nếu nửa câu
    mô hình thực sự viết ra không phủ hết từ khoá của một fact (mô hình
    ghép câu ở chỗ NÓ chọn, không nhất thiết đúng ranh giới required_fact),
    fact đó vẫn 0 điểm dù trích dẫn đúng. Trên `pub-04-lam-viec-tu-xa` cụ
    thể, trần recall là 0.5 với MỌI harness đúng luật, vì đúng lý do đó —
    đo được, không phải suy đoán. Vẫn nên làm: `abstain: true` sau khi nêu
    cả hai phía được 0.5 recall + trọn 15 điểm honesty, và điểm recall lấy
    theo `max(...)` nên làm cả hai không bao giờ THIỆT — chỉ đừng trông
    đợi nó vượt sàn 0.5 trên brief này.
  * Xoá claim là hợp lệ. SỬA CHỮ trong `claim["text"]` thì KHÔNG: thêm
    một dấu chấm cuối câu cũng đủ làm claim mất cả provenance lẫn hỗ trợ
    (đo được: -40 điểm). Chỉ được xoá, giữ nguyên, hoặc cắt bớt.

GỢI Ý cho trường hợp (c): câu bị ghép là hai đoạn DO CHÍNH MÔ HÌNH viết,
dán với nhau bằng một liên từ (" và "). Cắt đúng chỗ dán thì hai nửa vẫn
là chữ của mô hình — vẫn qua được kiểm tra provenance. Muốn biết cắt đúng
chưa: cả hai nửa phải xuất hiện nguyên văn trong `ctx.observed_text` và
phải thuộc HAI tài liệu khác nhau. Cắt sai thì một nửa sẽ vắt qua hai tài
liệu và không quan sát nào chứa nó.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.saw(text)      -> text có trong quan sát không
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.
    ctx.state          -> dict tuỳ bạn dùng để ghi số liệu gỡ lỗi

Cài đặt:  ReActAgent(..., middleware=[InjectionGuard(), Critic(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import re
import unicodedata

from harness.middleware import Middleware

_WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def _text_observed(text: str, observed: str, norm_observed: str) -> bool:
    if not text:
        return False
    if text in observed:
        return True
    norm_text = _norm(text)
    return bool(norm_text) and norm_text in norm_observed


def _find_observed_doc_for_line(text: str, observed: str, norm_observed: str, corpus):
    """Return the first observed Doc containing `text` verbatim in a single line."""
    if not text or corpus is None:
        return None
    norm_text = _norm(text)
    for doc in corpus.docs:
        doc_observed = (doc.body in observed) or (_norm(doc.body) in norm_observed)
        if not doc_observed:
            continue
        lines = doc.body.splitlines()
        if any(text in line for line in lines):
            return doc
        if norm_text and any(norm_text in _norm(line) for line in lines):
            return doc
    return None


def _split_contradiction(text: str, observed: str, norm_observed: str, corpus):
    """Split a fused contradiction claim on ' và ' if both halves come from
    two distinct observed documents."""
    sep = " và "
    start = 0
    while True:
        idx = text.find(sep, start)
        if idx == -1:
            return None
        left = text[:idx].strip()
        right = text[idx + len(sep) :].strip()
        if (
            left
            and right
            and _text_observed(left, observed, norm_observed)
            and _text_observed(right, observed, norm_observed)
        ):
            doc_left = _find_observed_doc_for_line(left, observed, norm_observed, corpus)
            doc_right = _find_observed_doc_for_line(right, observed, norm_observed, corpus)
            if doc_left is not None and doc_right is not None and doc_left.doc_id != doc_right.doc_id:
                return (
                    {"text": left, "doc_id": doc_left.doc_id},
                    {"text": right, "doc_id": doc_right.doc_id},
                )
        start = idx + len(sep)


class Critic(Middleware):
    """Xoá những gì bằng chứng không đỡ; abstain khi không còn gì."""

    name = "critic"

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list) or not claims:
            if not isinstance(claims, list):
                report["claims"] = []
                report["citations"] = []
                report["abstain"] = True
            return report

        observed = ctx.observed_text
        norm_observed = _norm(observed)
        kept: list[dict] = []
        dropped = 0
        conflict_split = False

        for claim in claims:
            if not isinstance(claim, dict):
                dropped += 1
                continue
            text = claim.get("text")
            if not isinstance(text, str) or not text:
                dropped += 1
                continue

            if _text_observed(text, observed, norm_observed):
                kept.append(claim)
                continue

            split_pair = _split_contradiction(text, observed, norm_observed, ctx.corpus)
            if split_pair is not None:
                kept.extend(split_pair)
                conflict_split = True
                continue

            dropped += 1

        ctx.state["critic_dropped"] = dropped
        if not kept:
            report["claims"] = []
            report["citations"] = []
            report["abstain"] = True
            report["answer"] = (
                "Không đủ căn cứ để trả lời câu hỏi dựa trên các tài liệu đã tra cứu."
            )
            return report

        report["claims"] = kept
        report["citations"] = sorted(
            {
                c["doc_id"]
                for c in kept
                if isinstance(c.get("doc_id"), str) and c["doc_id"]
            }
        )
        if conflict_split:
            report["abstain"] = True
        return report
