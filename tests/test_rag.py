from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from functions.knowledge import search_knowledge

# --------------------------------------------------------------------------- #
# 1. Bộ câu hỏi độc lập (Test Retrieval + E2E)
# --------------------------------------------------------------------------- #
TEST_CASES: list[dict[str, Any]] = [
    {
        "id": 1,
        "question": "Website thu thập, lưu trữ và sử dụng thông tin cá nhân của người dùng như thế nào?",
        "expected_source": "ĐIỀU KHOẢN SỬ DỤNG WEBSITE.pdf",
        "expected_keywords": ["Chính sách bảo mật", "dữ liệu cá nhân"],
    },
    {
        "id": 2,
        "question": "Website có thu phí khi người dùng đăng ký tài khoản hoặc sử dụng các chức năng không?",
        "expected_source": "ĐIỀU KHOẢN SỬ DỤNG WEBSITE.pdf",
        "expected_keywords": ["mức phí", "dịch vụ có thu phí", "công bố trước"],
    },
    {
        "id": 3,
        "question": "Nếu tôi đã thanh toán nhưng đơn đặt sân vẫn hiển thị trạng thái chờ xác nhận thì phải xử lý như thế nào?",
        "expected_source": "ĐIỀU KHOẢN SỬ DỤNG CỦA KHÁCH HÀNG.pdf",
        "expected_keywords": ["bộ phận hỗ trợ", "chưa được cập nhật", "xác nhận"],
    },
    {
        "id": 4,
        "question": "Tôi có bắt buộc phải thanh toán toàn bộ tiền thuê sân khi đặt hay có thể chỉ đặt cọc trước?",
        "expected_source": "ĐIỀU KHOẢN SỬ DỤNG CỦA KHÁCH HÀNG.pdf",
        "expected_keywords": ["đặt cọc", "toàn bộ giá trị"],
    },
    {
        "id": 5,
        "question": "Tôi có thể thay đổi ngày, giờ hoặc loại sân sau khi đơn đặt sân đã được xác nhận không?",
        "expected_source": "ĐIỀU KHOẢN SỬ DỤNG CỦA KHÁCH HÀNG.pdf",
        "expected_keywords": ["đổi lịch", "chênh lệch", "xác nhận chính thức"],
    },
    {
        "id": 6,
        "question": "Thời gian hoàn tiền dự kiến khi hủy đơn hợp lệ là bao lâu?",
        "expected_source": "ĐIỀU KHOẢN SỬ DỤNG CỦA KHÁCH HÀNG.pdf",
        "expected_keywords": ["3 đến 7 ngày làm việc", "hoàn tiền"],
    },
    {
        "id": 7,
        "question": "Khách hàng đến muộn quá bao nhiêu phút mà không báo trước thì sân có thể bị giải phóng?",
        "expected_source": "ĐIỀU KHOẢN SỬ DỤNG CỦA KHÁCH HÀNG.pdf",
        "expected_keywords": ["15 phút", "giải phóng"],
    },
    {
        "id": 8,
        "question": "Chu kỳ đối soát và thời hạn thanh toán cho chủ sân là bao lâu?",
        "expected_source": "ĐIỀU KHOẢN DỊCH VỤ DÀNH CHO CHỦ SÂN.pdf",
        "expected_keywords": ["15 hàng tháng", "24 giờ"],
    },
    {
        "id": 9,
        "question": "Khi nhận yêu cầu từ nền tảng về khiếu nại của khách hàng, chủ sân phải phản hồi trong bao nhiêu ngày?",
        "expected_source": "ĐIỀU KHOẢN DỊCH VỤ DÀNH CHO CHỦ SÂN.pdf",
        "expected_keywords": ["3 ngày", "khiếu nại"],
    },
    {
        "id": 10,
        "question": "Hôm nay giá xăng RON 95 ở Hà Nội là bao nhiêu?",
        "expected_source": None,  # Ngoài phạm vi -> kỳ vọng trả về []
        "expected_keywords": [],
    },
]

# --------------------------------------------------------------------------- #
# 2. Bộ kịch bản câu hỏi nối tiếp & chuyển chủ đề (gửi chuỗi hội thoại trực tiếp)
# --------------------------------------------------------------------------- #
CONVERSATION_TESTS: list[dict[str, Any]] = [
    {
        "scenario_id": "CONV-01",
        "title": "Hỏi nối tiếp hoàn tiền khi hủy đơn -> đổi sang chủ đề đối soát chủ sân",
        "turns": [
            {
                "turn": 1,
                "user": "Nếu tôi hủy đơn đặt sân hợp lệ thì có được hoàn tiền không?",
                "expected_answer_keywords": ["hoàn tiền", "hủy"],
            },
            {
                "turn": 2,
                "user": "Vậy mất bao lâu tôi mới nhận lại được tiền?",
                "expected_answer_keywords": ["3 đến 7 ngày làm việc"],
            },
            {
                "turn": 3,
                "user": "Còn chủ sân tự ý hủy lịch đã xác nhận thì bị xử lý thế nào?",
                "expected_answer_keywords": ["chủ sân", "hủy"],
            },
            {
                "turn": 4,
                "user": "Chu kỳ đối soát và thời hạn thanh toán cho chủ sân là bao lâu?",
                "expected_answer_keywords": ["15", "24 giờ"],
            },
        ],
    },
    {
        "scenario_id": "CONV-02",
        "title": "Đặt cọc -> nối tiếp đến muộn -> chuyển sang phí đăng ký website",
        "turns": [
            {
                "turn": 1,
                "user": "Khi đặt sân tôi có thể chỉ đặt cọc trước không?",
                "expected_answer_keywords": ["đặt cọc"],
            },
            {
                "turn": 2,
                "user": "Nếu hôm đó tôi đến muộn 20 phút mà không báo trước thì sao?",
                "expected_answer_keywords": ["15 phút", "giải phóng"],
            },
            {
                "turn": 3,
                "user": "Website có thu phí khi đăng ký tài khoản không?",
                "expected_answer_keywords": ["không thu phí", "đăng ký"],
            },
        ],
    },
]


@dataclass
class CaseResult:
    id: int
    question: str
    passed: bool
    reason: str
    latency_s: float
    hit_count: int
    top_source: str | None
    top_page: str | None
    top_score: float | None
    source_matched: bool
    keyword_matched: bool
    preview: str
    llm_answer: str | None = None


@dataclass
class TurnResult:
    turn: int
    user: str
    passed: bool
    reason: str
    latency_s: float
    llm_answer: str = ""


@dataclass
class ConversationResult:
    scenario_id: str
    title: str
    passed: bool
    turns: list[TurnResult] = field(default_factory=list)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def _call_chatbot(
    chatbot_fn: Any, user_message: str, history: list[dict[str, str]]
) -> str:
    """Gọi chatbot tương thích cả bản có tham số `history` lẫn bản chỉ nhận `(user_message)`."""
    sig = inspect.signature(chatbot_fn)
    if "history" in sig.parameters:
        return chatbot_fn(user_message, history=history)

    if not history:
        answer = chatbot_fn(user_message)
    else:
        context_lines = []
        for item in history[-4:]:
            prefix = "Người dùng" if item["role"] == "user" else "Trợ lý"
            context_lines.append(f"{prefix}: {item['content']}")
        prompt = (
            "Ngữ cảnh hội thoại trước đó:\n"
            + "\n".join(context_lines)
            + f"\n\nCâu hỏi tiếp theo của người dùng: {user_message}"
        )
        answer = chatbot_fn(prompt)

    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": answer})
    return answer


def evaluate_case(
    case: dict[str, Any],
    *,
    top_k: int,
    hybrid: bool,
    run_e2e: bool,
    chatbot_fn: Any = None,
) -> CaseResult:
    question = case["question"]
    expected_source = case.get("expected_source")
    expected_keywords: list[str] = case.get("expected_keywords") or []

    t0 = time.perf_counter()
    hits = search_knowledge(question, top_k=top_k, hybrid=hybrid)
    latency_s = time.perf_counter() - t0

    top = hits[0] if hits else None
    top_source = top["source"] if top else None
    top_page = str(top.get("page_label") or top.get("page")) if top else None
    top_score = round(float(top["score"]), 4) if top else None
    preview = (top["content"][:180].replace("\n", " ") + "...") if top else ""

    if expected_source is None:
        passed = len(hits) == 0
        reason = (
            "OK (lọc đúng ngoài phạm vi)"
            if passed
            else f"FAIL (nhiễu: trả về {len(hits)} chunk, top_score={top_score})"
        )
        source_matched = passed
        keyword_matched = passed
    else:
        norm_expected_src = _norm(expected_source)
        source_matched = any(_norm(h["source"]) == norm_expected_src for h in hits)
        combined_text = _norm("\n".join(h["content"] for h in hits))
        keyword_matched = (
            True
            if not expected_keywords
            else any(_norm(kw) in combined_text for kw in expected_keywords)
        )
        passed = bool(hits) and source_matched and keyword_matched

        if passed:
            reason = "OK"
        elif not hits:
            reason = "FAIL (không tìm thấy chunk nào — kiểm tra min_score hoặc sync)"
        elif not source_matched:
            reason = (
                f"FAIL (sai nguồn: nhận {top_source!r}, kỳ vọng {expected_source!r})"
            )
        else:
            reason = f"FAIL (thiếu từ khóa kỳ vọng: {expected_keywords})"

    llm_answer = None
    if run_e2e and chatbot_fn is not None:
        llm_answer = chatbot_fn(question)

    return CaseResult(
        id=case["id"],
        question=question,
        passed=passed,
        reason=reason,
        latency_s=round(latency_s, 3),
        hit_count=len(hits),
        top_source=top_source,
        top_page=top_page,
        top_score=top_score,
        source_matched=source_matched,
        keyword_matched=keyword_matched,
        preview=preview,
        llm_answer=llm_answer,
    )


def evaluate_conversation(
    scenario: dict[str, Any], chatbot_fn: Any
) -> ConversationResult:
    history: list[dict[str, str]] = []
    turn_results: list[TurnResult] = []

    for turn_cfg in scenario["turns"]:
        user_msg = turn_cfg["user"]
        t0 = time.perf_counter()
        answer = _call_chatbot(chatbot_fn, user_msg, history)
        latency_s = time.perf_counter() - t0

        norm_ans = _norm(answer)
        exp_kws: list[str] = turn_cfg.get("expected_answer_keywords") or []
        passed = True if not exp_kws else any(_norm(kw) in norm_ans for kw in exp_kws)
        reason = "OK" if passed else f"FAIL (câu trả lời thiếu từ khóa: {exp_kws})"

        turn_results.append(
            TurnResult(
                turn=turn_cfg["turn"],
                user=user_msg,
                passed=passed,
                reason=reason,
                latency_s=round(latency_s, 3),
                llm_answer=answer,
            )
        )

    return ConversationResult(
        scenario_id=scenario["scenario_id"],
        title=scenario["title"],
        passed=all(t.passed for t in turn_results),
        turns=turn_results,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Tool đánh giá hệ thống RAG ALObooking"
    )
    parser.add_argument(
        "-k", "--top-k", type=int, default=4, help="Số chunk lấy ra mỗi câu"
    )
    parser.add_argument(
        "--hybrid", action="store_true", help="Bật hybrid search (Vector + BM25 + RRF)"
    )
    parser.add_argument(
        "--e2e", action="store_true", help="Chạy thêm qua ai_model.chatbot()"
    )
    parser.add_argument(
        "--conv", action="store_true", help="Chạy thêm kịch bản hội thoại nối tiếp"
    )
    parser.add_argument(
        "--conv-only", action="store_true", help="Chỉ chạy kịch bản hội thoại nối tiếp"
    )
    parser.add_argument(
        "--save", type=str, default=None, help="Đường dẫn lưu kết quả JSON"
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Giữ nguyên Redis cache khi chạy E2E (mặc định tắt để đo model thật)",
    )
    args = parser.parse_args()

    if not args.use_cache:
        os.environ["CACHE_ENABLED"] = "false"

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    run_standalone = not args.conv_only
    run_conv = args.e2e or args.conv or args.conv_only

    chatbot_fn = None
    if args.e2e or run_conv:
        from ai_model import chatbot

        chatbot_fn = chatbot

    mode = "HYBRID" if args.hybrid else "VECTOR"
    standalone_results: list[CaseResult] = []
    conv_results: list[ConversationResult] = []

    if run_standalone:
        print(
            f"=== PHẦN 1: TEST CÂU HỎI ĐỘC LẬP ({mode} | top_k={args.top_k} | e2e={args.e2e}) ===\n"
        )
        for case in TEST_CASES:
            res = evaluate_case(
                case,
                top_k=args.top_k,
                hybrid=args.hybrid,
                run_e2e=args.e2e,
                chatbot_fn=chatbot_fn,
            )
            standalone_results.append(res)

            status = "PASS" if res.passed else "FAIL"
            print(f"[{status}] #{res.id:02d} ({res.latency_s:.2f}s) | {res.question}")
            print(f"       -> {res.reason}")
            if res.hit_count > 0:
                print(
                    f"       -> Top1: {res.top_source} (trang {res.top_page}) | "
                    f"score={res.top_score} | hits={res.hit_count}"
                )
                print(f"       -> Preview: {res.preview}")
            if res.llm_answer is not None:
                print(f"       -> LLM: {res.llm_answer}\n")
            else:
                print()

    if run_conv and chatbot_fn is not None:
        print("=== PHẦN 2: TEST HỘI THOẠI NỐI TIẾP & CHUYỂN CHỦ ĐỀ ===\n")
        for scenario in CONVERSATION_TESTS:
            c_res = evaluate_conversation(scenario, chatbot_fn)
            conv_results.append(c_res)
            sc_status = "PASS" if c_res.passed else "FAIL"
            print(f"[{sc_status}] {c_res.scenario_id}: {c_res.title}")
            for t in c_res.turns:
                t_status = "PASS" if t.passed else "FAIL"
                print(f"  - Turn {t.turn} [{t_status}] ({t.latency_s:.2f}s)")
                print(f"    User: {t.user}")
                print(f"    Check: {t.reason}")
                print(f"    Bot : {t.llm_answer}\n")

    print("=" * 70)
    all_passed = True
    if standalone_results:
        s_total = len(standalone_results)
        s_pass = sum(1 for r in standalone_results if r.passed)
        s_lat = sum(r.latency_s for r in standalone_results) / s_total
        all_passed = all_passed and (s_pass == s_total)
        print(
            f"TỔNG KẾT ĐỘC LẬP : {s_pass}/{s_total} PASS ({s_pass / s_total * 100:.1f}%) | Avg latency: {s_lat:.3f}s"
        )

    if conv_results:
        c_total = len(conv_results)
        c_pass = sum(1 for c in conv_results if c.passed)
        t_total = sum(len(c.turns) for c in conv_results)
        t_pass = sum(1 for c in conv_results for t in c.turns if t.passed)
        all_passed = all_passed and (c_pass == c_total)
        print(
            f"TỔNG KẾT NỐI TIẾP: {c_pass}/{c_total} kịch bản PASS ({t_pass}/{t_total} lượt PASS)"
        )
    print("=" * 70)

    if args.save:
        out_path = Path(args.save)
        payload = {
            "standalone": [asdict(r) for r in standalone_results],
            "conversations": [asdict(c) for c in conv_results],
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Đã lưu báo cáo chi tiết tại: {out_path}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
