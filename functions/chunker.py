"""Chia tài liệu điều khoản thành chunk theo cấu trúc: Chương / Điều / Khoản / điểm.

Module này chỉ dùng thư viện chuẩn của Python nên có thể chạy và kiểm tra độc lập:

    python -m functions.chunker

Nguyên tắc chia chunk:
1. Chuẩn hóa Unicode (NFC) để chữ tiếng Việt luôn ở dạng dựng sẵn.
2. Bỏ header/footer và số trang lặp lại ở mép mỗi trang.
3. Nối các dòng bị PDF ngắt giữa câu, nhưng GIỮ xuống dòng giữa các khoản và
   các điểm a), b), c)... để danh sách không bị dính thành một dòng.
4. Cắt theo "Điều". Mỗi chunk của một Điều đều bắt đầu bằng dòng tiêu đề Điều.
5. Một khoản cùng các điểm con của nó được giữ chung một chunk nếu vừa kích thước.
6. Chunk không bị cắt ngang trang: chunk có thể kéo dài qua nhiều trang và
   ghi lại trang bắt đầu (page) và trang kết thúc (page_end).
"""

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

DEFAULT_MAX_CHARS = 900
MIN_BODY_CHARS = 200

# Số dòng đầu/cuối mỗi trang được xem là vùng header/footer.
EDGE_LINES = 3
# Chỉ dò header/footer lặp lại khi tài liệu có từ ngần này trang trở lên.
MIN_PAGES_FOR_REPEAT_DETECTION = 3
MAX_FURNITURE_LINE_LENGTH = 150
# Dòng ngay sau "Điều N." (không có tiêu đề) được coi là tiêu đề nếu ngắn hơn mức này.
MAX_TITLE_LENGTH = 150

# Dấu kết thúc câu. Không đưa ")" vào vì "a)" hay "(xem Điều 5)" chưa chắc là hết câu.
TERMINAL_PUNCTUATION = (".", ";", ":", "!", "?", "…", "”", '"')

_INVISIBLE_CHARS = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"), None)

_HEADING_RES = {
    "chapter": re.compile(
        r"^((?i:chương|phần|mục)\s+(?:[IVXLCDM]+|\d+[A-Za-z]?))\b\s*(.*)$"
    ),
    "article": re.compile(r"^((?i:điều)\s+\d+[A-Za-z]?)\b\s*(.*)$"),
}
_NUMBERED_RE = re.compile(r"^\d+(?:\.\d+)*[.)]\s+\S")
_LETTER_RE = re.compile(r"^(?i:[a-zđ]|[ivx]{2,4})\)\s+\S")
_BULLET_RE = re.compile(r"^[-–—•●▪■◦*]\s+\S")

_PAGE_NUMBER_RES = [
    re.compile(r"^(?i:trang|page)\s*\d+(?:\s*(?:/|(?i:của|of|trên))\s*\d+)?$"),
    re.compile(r"^\d+\s*/\s*\d+$"),
    re.compile(r"^[-–—]\s*\d+\s*[-–—]$"),
    re.compile(r"^\d+$"),
]
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;!?])\s+")
_ABBREV_END_RE = re.compile(
    r"(?:^|[\s(])(?:v\.v|tp|ths|ts|pgs|gs|stt)\.$",
    re.IGNORECASE,
)
_TABLE_OPEN_RE = re.compile(r"<table\b[^>]*>", re.IGNORECASE)
_TABLE_CLOSE_RE = re.compile(r"</table>", re.IGNORECASE)
_HTML_TABLE_INLINE_RE = re.compile(r"(<table\b[^>]*>.*?</table>)", re.IGNORECASE)
_HTML_TABLE_TAG_RE = re.compile(r"</?(?:table|thead|tbody|tfoot|tr|th|td)\b", re.IGNORECASE)
_TR_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.IGNORECASE | re.DOTALL)
_TH_RE = re.compile(r"<th\b", re.IGNORECASE)


# ----------------------------------------------------------------------
# Cấu trúc dữ liệu
# ----------------------------------------------------------------------
@dataclass
class Chunk:
    text: str  # Đã gồm dòng tiêu đề Điều ở đầu (nếu có)
    page: int | None
    page_end: int | None
    article: str  # Dòng tiêu đề Điều, "" nếu đoạn không thuộc Điều nào
    chapter: str  # Dòng tiêu đề Chương/Phần/Mục gần nhất, "" nếu không có
    section: int  # Thứ tự của Điều trong file
    part: int  # Thứ tự chunk trong Điều
    parts: int  # Tổng số chunk của Điều
    chunk: int  # Thứ tự chunk trong cả file


@dataclass
class _Block:
    text: str
    kind: str  # chapter | article | item | sub | para | table
    page: int | None
    page_end: int | None


@dataclass
class _Section:
    heading: str
    chapter: str
    blocks: list[_Block]


@dataclass
class _Seg:
    text: str
    page: int | None
    page_end: int | None


# ----------------------------------------------------------------------
# 1. Làm sạch văn bản
# ----------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Chuẩn hóa Unicode về NFC và bỏ ký tự vô hình / khoảng trắng đặc biệt."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_INVISIBLE_CHARS)
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    return text


def _split_lines(text: str) -> list[str]:
    lines = (" ".join(raw.split()) for raw in text.splitlines())
    return [line for line in lines if line]


def _digits_to_hash(line: str) -> str:
    return re.sub(r"\d+", "#", line)


def _is_page_number(line: str) -> bool:
    return any(pattern.match(line) for pattern in _PAGE_NUMBER_RES)


def strip_page_furniture(pages: list[dict]) -> list[dict]:
    """Bỏ số trang và header/footer lặp lại ở mép trang. Không đụng vào thân trang."""
    split = [_split_lines(page["text"]) for page in pages]

    repeated = set()
    if len(split) >= MIN_PAGES_FOR_REPEAT_DETECTION:
        counts = Counter()
        for lines in split:
            edge = lines[:EDGE_LINES] + lines[-EDGE_LINES:]
            keys = {
                _digits_to_hash(line)
                for line in edge
                if len(line) <= MAX_FURNITURE_LINE_LENGTH
            }
            counts.update(keys)

        threshold = max(3, math.ceil(len(split) * 0.5))
        repeated = {key for key, count in counts.items() if count >= threshold}

    cleaned = []
    for page, lines in zip(pages, split):
        last_index = len(lines) - 1
        kept = []

        for index, line in enumerate(lines):
            at_edge = index < EDGE_LINES or index > last_index - EDGE_LINES
            is_furniture = (
                at_edge
                and not _HTML_TABLE_TAG_RE.search(line)
                and (
                    _is_page_number(line)
                    or (
                        len(line) <= MAX_FURNITURE_LINE_LENGTH
                        and _digits_to_hash(line) in repeated
                    )
                )
            )
            if not is_furniture:
                kept.append(line)

        cleaned.append({"text": "\n".join(kept), "page": page["page"]})

    return cleaned


# ----------------------------------------------------------------------
# 2. Nhận diện cấu trúc và nối dòng
# ----------------------------------------------------------------------
def _match_heading(kind: str, line: str) -> str | None:
    """Trả về tiêu đề đi kèm ("" nếu chưa có) hoặc None nếu dòng không phải heading.

    Tránh nhầm với câu tham chiếu như "Điều 5 của Điều khoản này..." bằng cách
    chỉ nhận khi sau số là dấu câu, hết dòng, hoặc phần còn lại viết HOA toàn bộ.
    """
    match = _HEADING_RES[kind].match(line)
    if not match:
        return None

    rest = match.group(2).strip()
    if not rest:
        return ""
    if rest[0] in ".:-–—":
        return rest.lstrip(".:-–— ").strip()
    if rest.isupper():
        return rest
    return None


def _classify(line: str, previous: _Block | None) -> tuple[str | None, bool]:
    """Trả về (kind, thiếu_tiêu_đề). kind là None nếu là dòng văn bản thường."""
    title = _match_heading("article", line)

    if title is not None and (
        title
        or previous is None
        or previous.kind in ("chapter", "article")
        or previous.text.endswith(TERMINAL_PUNCTUATION)
    ):
        return "article", not title

    title = _match_heading("chapter", line)
    if title is not None:
        return "chapter", not title

    if _NUMBERED_RE.match(line):
        return "item", False
    if _LETTER_RE.match(line) or _BULLET_RE.match(line):
        return "sub", False

    return None, False


def _starts_new_paragraph(previous_text: str, line: str) -> bool:
    if previous_text.endswith(TERMINAL_PUNCTUATION) and line[:1].isupper():
        return True
    if previous_text.isupper() and not line.isupper():
        return True
    return line.isupper() and len(line) >= 6 and not previous_text.isupper()


def _append_text_line(
    blocks: list[_Block],
    line: str,
    page: int | None,
    waiting_title: _Block | None,
) -> _Block | None:
    """Append a single non-table text line into ``blocks`` and return updated ``waiting_title``."""
    previous = blocks[-1] if blocks else None

    if waiting_title is not None:
        block, waiting_title = waiting_title, None
        if (
            _classify(line, previous)[0] is None
            and len(line) <= MAX_TITLE_LENGTH
            and not line.endswith(TERMINAL_PUNCTUATION)
        ):
            block.text += " " + line
            block.page_end = page
            return None

    kind, missing_title = _classify(line, previous)

    if kind is not None:
        block = _Block(line, kind, page, page)
        blocks.append(block)
        if kind in ("article", "chapter") and missing_title:
            return block
        return None

    if (
        previous is not None
        and previous.kind in ("item", "sub", "para")
        and not _starts_new_paragraph(previous.text, line)
    ):
        previous.text += " " + line
        previous.page_end = page
    else:
        blocks.append(_Block(line, "para", page, page))
    return None


def _build_blocks(lines: list[tuple[str, int | None]]) -> list[_Block]:
    """Nối các dòng bị ngắt giữa câu thành khối; bảo toàn khối HTML ``<table>...</table>``."""
    blocks: list[_Block] = []
    waiting_title: _Block | None = None
    table_buf: list[str] = []
    table_start_page: int | None = None
    last_page: int | None = None

    for line, page in lines:
        last_page = page

        if table_buf:
            m_close = _TABLE_CLOSE_RE.search(line)
            if m_close:
                head = line[: m_close.end()].strip()
                tail = line[m_close.end() :].strip()
                if head:
                    table_buf.append(head)
                blocks.append(_Block("\n".join(table_buf), "table", table_start_page, page))
                table_buf = []
                table_start_page = None
                waiting_title = None
                if tail:
                    waiting_title = _append_text_line(blocks, tail, page, waiting_title)
            else:
                table_buf.append(line)
            continue

        if _TABLE_OPEN_RE.search(line):
            waiting_title = None
            if _TABLE_CLOSE_RE.search(line):
                parts = _HTML_TABLE_INLINE_RE.split(line)
                for part in parts:
                    piece = part.strip()
                    if not piece:
                        continue
                    if _TABLE_OPEN_RE.match(piece) and _TABLE_CLOSE_RE.search(piece):
                        blocks.append(_Block(piece, "table", page, page))
                    else:
                        waiting_title = _append_text_line(blocks, piece, page, waiting_title)
            else:
                m_open = _TABLE_OPEN_RE.search(line)
                assert m_open is not None
                prefix = line[: m_open.start()].strip()
                if prefix:
                    waiting_title = _append_text_line(blocks, prefix, page, waiting_title)
                table_buf = [line[m_open.start() :].strip()]
                table_start_page = page
            continue

        waiting_title = _append_text_line(blocks, line, page, waiting_title)

    if table_buf:
        blocks.append(_Block("\n".join(table_buf), "table", table_start_page, last_page))

    return blocks


def _build_sections(blocks: list[_Block]) -> list[_Section]:
    sections: list[_Section] = []
    current: _Section | None = None
    chapter = ""

    for block in blocks:
        if block.kind == "chapter":
            if current is not None:
                sections.append(current)
            current = None
            chapter = block.text
        elif block.kind == "article":
            if current is not None:
                sections.append(current)
            current = _Section(block.text, chapter, [])
        else:
            if current is None:
                current = _Section("", chapter, [])
            current.blocks.append(block)

    if current is not None:
        sections.append(current)

    # Bỏ Điều chỉ có tiêu đề mà không có nội dung.
    return [section for section in sections if section.blocks]


# ----------------------------------------------------------------------
# 3. Đóng gói thành chunk
# ----------------------------------------------------------------------
def _split_sentences(text: str) -> list[str]:
    """Tách câu theo dấu câu nhưng không cắt nhầm tại chữ viết tắt tiếng Việt."""
    raw_parts = _SENTENCE_SPLIT_RE.split(text)
    merged: list[str] = []
    for part in raw_parts:
        if merged and _ABBREV_END_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _split_long(text: str, limit: int) -> list[str]:
    """Cắt một đoạn quá dài theo câu; câu quá dài thì cắt theo từ."""
    if len(text) <= limit:
        return [text]

    pieces: list[str] = []
    current = ""

    for sentence in _split_sentences(text):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
            head, sentence = sentence[:cut].strip(), sentence[cut:].strip()
            if current:
                pieces.append(current)
                current = ""
            if head:
                pieces.append(head)

        if not sentence:
            continue

        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence

    if current:
        pieces.append(current)

    return pieces


def _split_html_table(table_html: str, limit: int) -> list[str]:
    """Bảo toàn bảng HTML ``<table>...</table>``.

    - Nếu cả bảng vừa trong ``limit`` thì giữ nguyên 1 khối duy nhất.
    - Nếu bảng quá dài bắt buộc phải chia, chỉ cắt giữa các dòng ``<tr>...</tr>``
      và lặp lại các dòng tiêu đề ``<tr><th>...</th></tr>`` ở đầu mỗi chunk.
    """
    if len(table_html) <= limit:
        return [table_html]

    m_open = _TABLE_OPEN_RE.search(table_html)
    open_tag = m_open.group(0) if m_open else "<table>"
    rows = [r.strip() for r in _TR_RE.findall(table_html) if r.strip()]
    if len(rows) <= 1:
        return [table_html]

    header_rows: list[str] = []
    idx = 0
    while idx < len(rows) and _TH_RE.search(rows[idx]):
        header_rows.append(rows[idx])
        idx += 1

    body_rows = rows[idx:]
    if not body_rows:
        return [table_html]

    header_block = "\n".join(header_rows)

    def _wrap(chunk_rows: list[str]) -> str:
        parts = [open_tag]
        if header_block:
            parts.append(header_block)
        parts.extend(chunk_rows)
        parts.append("</table>")
        return "\n".join(parts)

    chunks: list[str] = []
    current_rows: list[str] = []
    for row in body_rows:
        candidate = _wrap([*current_rows, row])
        if current_rows and len(candidate) > limit:
            chunks.append(_wrap(current_rows))
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        chunks.append(_wrap(current_rows))
    return chunks


def _pack_section(section: _Section, max_chars: int) -> list[list[_Seg]]:
    heading = section.heading
    budget = max(max_chars - len(heading) - 1, MIN_BODY_CHARS)

    # Một "unit" là một khoản cùng các điểm con a), b), c)... của nó.
    # Lưu cặp (segs, has_sub) để giữ lại dòng dẫn của Khoản khi unit quá dài phải tách chunk.
    units: list[tuple[list[_Seg], bool]] = []
    for block in section.blocks:
        if block.kind == "table":
            for piece in _split_html_table(block.text, budget):
                units.append(([_Seg(piece, block.page, block.page_end)], False))
            continue
        segs = [
            _Seg(piece, block.page, block.page_end)
            for piece in _split_long(block.text, budget)
        ]
        if block.kind == "sub" and units:
            prev_segs, _ = units[-1]
            prev_segs.extend(segs)
            units[-1] = (prev_segs, True)
        else:
            units.append((segs, False))

    bodies: list[list[_Seg]] = []
    current: list[_Seg] = []
    current_len = 0

    def flush():
        nonlocal current, current_len
        if current:
            bodies.append(current)
        current, current_len = [], 0

    for unit, has_sub in units:
        unit_len = sum(len(seg.text) + 1 for seg in unit)

        if unit_len > budget:
            # Khoản quá dài: bắt đầu chunk mới rồi cắt theo từng đoạn con.
            # Nếu Khoản có điểm con a), b), c)..., giữ lại dòng dẫn mở đầu ở chunk sau.
            flush()
            lead_seg = unit[0] if (has_sub and len(unit) > 1) else None
            for seg in unit:
                if current and current_len + len(seg.text) + 1 > budget:
                    flush()
                    if (
                        lead_seg is not None
                        and seg is not lead_seg
                        and len(lead_seg.text) + 1 + len(seg.text) + 1 <= budget
                    ):
                        current.append(_Seg(lead_seg.text, seg.page, seg.page_end))
                        current_len += len(lead_seg.text) + 1
                current.append(seg)
                current_len += len(seg.text) + 1
            continue

        if current and current_len + unit_len > budget:
            flush()
        current.extend(unit)
        current_len += unit_len

    flush()
    return bodies


def chunk_pages(pages: list[dict], max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Chia danh sách trang [{"text": str, "page": int | None}] thành các Chunk."""
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than 0.")

    prepared = [
        {"text": clean_text(page["text"]), "page": page["page"]} for page in pages
    ]
    prepared = strip_page_furniture(prepared)

    lines: list[tuple[str, int | None]] = []
    for page in prepared:
        for line in _split_lines(page["text"]):
            lines.append((line, page["page"]))

    sections = _build_sections(_build_blocks(lines))

    chunks: list[Chunk] = []
    for section_index, section in enumerate(sections):
        bodies = _pack_section(section, max_chars)

        for part_index, body in enumerate(bodies):
            body_text = "\n".join(seg.text for seg in body)
            text = f"{section.heading}\n{body_text}" if section.heading else body_text

            start_pages = [seg.page for seg in body if seg.page is not None]
            end_pages = [seg.page_end for seg in body if seg.page_end is not None]

            chunks.append(
                Chunk(
                    text=text,
                    page=min(start_pages) if start_pages else None,
                    page_end=max(end_pages) if end_pages else None,
                    article=section.heading,
                    chapter=section.chapter,
                    section=section_index,
                    part=part_index,
                    parts=len(bodies),
                    chunk=len(chunks),
                )
            )

    return chunks


def strip_heading(text: str, heading: str) -> str:
    """Bỏ dòng tiêu đề Điều ở đầu chunk (dùng khi ghép nhiều chunk cùng một Điều)."""
    prefix = heading + "\n"
    if heading and text.startswith(prefix):
        return text[len(prefix) :]
    return text


if __name__ == "__main__":
    sample_pages = [
        {
            "page": 1,
            "text": (
                "AloBooking - Điều khoản sử dụng\n"
                "CHƯƠNG II. QUY ĐỊNH CHUNG\n"
                "Điều 11. Tìm kiếm sân\n"
                "Khách hàng có thể tìm kiếm sân theo các tiêu chí sau:\n"
                "a) Vị trí hoặc khu vực;\n"
                "b) Loại hình thể thao;\n"
                "đ) Tiện ích và dịch vụ đi kèm.\n"
                "Trang 1"
            ),
        },
        {
            "page": 2,
            "text": (
                "AloBooking - Điều khoản sử dụng\n"
                "Điều 12. Đặt sân định kỳ\n"
                "1. Nền tảng có thể hỗ trợ đăng ký lịch sử dụng\n"
                "sân định kỳ theo tuần, tháng hoặc quý.\n"
                "2. Trước khi xác nhận, khách hàng được thông báo rõ về:\n"
                "a) Sân và địa điểm sử dụng;\n"
                "b) Tổng giá trị dịch vụ.\n"
                "Trang 2"
            ),
        },
        {
            "page": 3,
            "text": (
                "AloBooking - Điều khoản sử dụng\n"
                "3. Mọi thay đổi phải được hai bên đồng ý theo quy định tại\n"
                "Điều 5 của Điều khoản này.\n"
                "Trang 3"
            ),
        },
    ]

    for item in chunk_pages(sample_pages):
        print(
            f"--- chunk {item.chunk} | section {item.section} "
            f"part {item.part + 1}/{item.parts} | trang {item.page}-{item.page_end} "
            f"| chương: {item.chapter!r}"
        )
        print(item.text)
