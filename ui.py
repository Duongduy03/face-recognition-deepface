"""Hệ giao diện Optical Lab cho AI HAUI — tập trung toàn bộ CSS và thành phần dựng khung.

Theme màu gốc nằm trong .streamlit/config.toml; tệp này bổ sung typography tiếng Việt (Be Vietnam Pro +
IBM Plex Mono), cấu trúc tiêu đề định khung quang học (optical reticle), phân cấp bề mặt, và các khối hiển thị
nhất quán cho toàn bộ 4 trang.
"""
from contextlib import contextmanager
from html import escape

import streamlit as st

_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

    :root {
        --ui-ink: #102338;
        --ui-muted: #4E6174;
        --ui-ground: #F2F4F3;
        --ui-surface: #FFFFFF;
        --ui-surface-subtle: #F7F9F8;
        --ui-border: #D2DBE2;
        --ui-border-strong: #B6C3CE;
        --ui-accent: #19539E;
        --ui-accent-soft: rgba(25, 83, 158, 0.08);
        --ui-accent-ring: rgba(25, 83, 158, 0.22);
        --ui-jade: #0D7A5F;
        --ui-jade-soft: rgba(13, 122, 95, 0.09);
        --ui-brick: #B9382C;
        --ui-brick-soft: rgba(185, 56, 44, 0.09);
        --ui-amber: #B4690E;
        --ui-font-sans: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif;
        --ui-font-mono: 'IBM Plex Mono', ui-monospace, Consolas, monospace;
        --ui-radius-stage: 0.375rem;
        --ui-radius-control: 0.25rem;
    }

    @media (prefers-color-scheme: dark) {
        :root {
            --ui-ink: #EBF1F6;
            --ui-muted: #93A5B8;
            --ui-ground: #0C141E;
            --ui-surface: #131E2C;
            --ui-surface-subtle: #182638;
            --ui-border: #243447;
            --ui-border-strong: #354A63;
            --ui-accent: #4D8FD6;
            --ui-accent-soft: rgba(77, 143, 214, 0.14);
            --ui-accent-ring: rgba(77, 143, 214, 0.3);
            --ui-jade: #2EB88A;
            --ui-jade-soft: rgba(46, 184, 138, 0.14);
            --ui-brick: #E56358;
            --ui-brick-soft: rgba(229, 99, 88, 0.14);
            --ui-amber: #E09B3E;
        }
    }

    /* Nếu người dùng chuyển theme thủ công trong menu Streamlit */
    [data-testid="stAppViewContainer"][style*="rgb(12, 20, 30)"],
    [data-testid="stAppViewContainer"][style*="#0c141e"] {
        --ui-ink: #EBF1F6;
        --ui-muted: #93A5B8;
        --ui-ground: #0C141E;
        --ui-surface: #131E2C;
        --ui-surface-subtle: #182638;
        --ui-border: #243447;
        --ui-border-strong: #354A63;
        --ui-accent: #4D8FD6;
        --ui-accent-soft: rgba(77, 143, 214, 0.14);
        --ui-accent-ring: rgba(77, 143, 214, 0.3);
        --ui-jade: #2EB88A;
        --ui-jade-soft: rgba(46, 184, 138, 0.14);
        --ui-brick: #E56358;
        --ui-brick-soft: rgba(229, 99, 88, 0.14);
        --ui-amber: #E09B3E;
    }

    html, body, [data-testid="stAppViewContainer"] {
        font-family: var(--ui-font-sans);
    }

    /* Khung nội dung chính: giảm padding ngang mặc định của Streamlit để bảng và biểu đồ thoáng hơn */
    [data-testid="stMainBlockContainer"] {
        max-width: 1240px;
        padding: 2rem 2.5rem 3.5rem 2.5rem;
    }
    @media (max-width: 768px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.25rem 1rem 2.5rem 1rem;
        }
    }
    footer, [data-testid="stFooter"] { display: none; }
    [data-testid="stHeader"] { background: transparent; }

    /* Typography tổng thể */
    h1, h2, h3, h4 {
        font-family: var(--ui-font-sans);
        letter-spacing: -0.02em;
        color: var(--ui-ink);
    }
    h2 { font-size: 1.3rem; font-weight: 600; margin-top: 0.25rem; }
    h3 { font-size: 1.05rem; font-weight: 600; }
    p, li { line-height: 1.6; }
    code {
        font-family: var(--ui-font-mono);
        font-size: 0.85em;
    }

    /* ============================================================
       ĐIỂM NHẤN CHÍNH: TIÊU ĐỀ ĐỊNH KHUNG QUANG HỌC (OPTICAL HEADER)
       Một chuyển động tinh tế duy nhất khi mở trang; tôn trọng reduced-motion.
       ============================================================ */
    @keyframes ui-reticle-settle {
        from { opacity: 0; transform: translateY(3px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .ui-header {
        position: relative;
        display: flex;
        flex-direction: column;
        gap: 0.9rem;
        padding: 1.2rem 1.45rem;
        margin-bottom: 1.5rem;
        background: var(--ui-surface);
        border: 1px solid var(--ui-border);
        border-radius: var(--ui-radius-stage);
        animation: ui-reticle-settle 240ms ease-out both;
    }
    /* Hai góc định khung quang học gợi nhớ bounding box phát hiện khuôn mặt */
    .ui-header::before,
    .ui-header::after {
        content: "";
        position: absolute;
        width: 12px;
        height: 12px;
        pointer-events: none;
    }
    .ui-header::before {
        top: -1px;
        left: -1px;
        border-top: 2.5px solid var(--ui-accent);
        border-left: 2.5px solid var(--ui-accent);
        border-top-left-radius: var(--ui-radius-stage);
    }
    .ui-header::after {
        bottom: -1px;
        right: -1px;
        border-bottom: 2.5px solid var(--ui-accent);
        border-right: 2.5px solid var(--ui-accent);
        border-bottom-right-radius: var(--ui-radius-stage);
    }

    .ui-header-main { min-width: 0; }
    .ui-header h1 {
        font-size: clamp(1.5rem, 2.2vw, 1.9rem);
        font-weight: 700;
        letter-spacing: -0.028em;
        line-height: 1.18;
        margin: 0;
        padding: 0;
        color: var(--ui-ink);
    }
    .ui-header p {
        color: var(--ui-muted);
        font-size: 0.93rem;
        line-height: 1.55;
        margin: 0.4rem 0 0;
        max-width: 72ch;
    }

    .ui-header-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem 2rem;
        padding-top: 0.85rem;
        border-top: 1px solid var(--ui-border);
    }
    .ui-meta-item { display: flex; flex-direction: column; gap: 0.1rem; }
    .ui-meta-label {
        font-size: 0.75rem;
        font-weight: 500;
        color: var(--ui-muted);
        line-height: 1.2;
    }
    .ui-meta-value {
        font-family: var(--ui-font-mono);
        font-size: 0.85rem;
        font-weight: 600;
        color: var(--ui-ink);
        line-height: 1.3;
    }

    @media (prefers-reduced-motion: reduce) {
        .ui-header { animation: none; }
        * { transition-duration: 0.01ms !important; }
    }

    /* ============================================================
       SIDEBAR & THƯƠNG HIỆU
       ============================================================ */
    [data-testid="stSidebar"] {
        border-right: 1px solid var(--ui-border);
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 1.1rem;
    }

    .ui-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.25rem 0.1rem 1rem 0.1rem;
        margin-bottom: 0.9rem;
        border-bottom: 1px solid var(--ui-border);
    }
    .ui-brand-mark {
        width: 36px;
        height: 36px;
        border-radius: var(--ui-radius-control);
        background: var(--ui-ink);
        display: grid;
        place-items: center;
        flex-shrink: 0;
    }
    @media (prefers-color-scheme: dark) {
        .ui-brand-mark { background: var(--ui-accent); }
    }
    .ui-brand-name {
        font-size: 0.98rem;
        font-weight: 700;
        letter-spacing: -0.015em;
        line-height: 1.2;
        color: var(--ui-ink);
    }
    .ui-brand-sub {
        font-size: 0.78rem;
        font-weight: 400;
        color: var(--ui-muted);
        margin-top: 0.1rem;
        line-height: 1.25;
    }

    .ui-sidebar-heading {
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--ui-muted);
        margin: 0.25rem 0 0.45rem 0;
    }

    /* Biến nhóm radio điều hướng chính ở sidebar thành thanh điều hướng dọc có vạch chỉ báo bên trái */
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.ui-nav-anchor) + [data-testid="stElementContainer"] [role="radiogroup"] {
        gap: 0.22rem;
        width: 100%;
    }
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.ui-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"] {
        width: 100%;
        box-sizing: border-box;
        padding: 0.52rem 0.75rem;
        border-radius: var(--ui-radius-control);
        border-left: 3px solid transparent;
        margin: 0;
        transition: background-color 120ms ease, border-color 120ms ease;
    }
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.ui-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"] > div:first-child {
        display: none;
    }
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.ui-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"]:hover {
        background: var(--ui-accent-soft);
    }
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.ui-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"]:has(input:checked) {
        background: var(--ui-accent-soft);
        border-left-color: var(--ui-accent);
    }
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.ui-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"]:has(input:checked) p {
        font-weight: 600;
        color: var(--ui-ink);
    }

    /* Bảng thông số pipeline ở sidebar */
    .ui-specs {
        margin-top: 0.85rem;
        padding: 0.75rem 0.85rem;
        background: var(--ui-surface-subtle);
        border: 1px solid var(--ui-border);
        border-radius: var(--ui-radius-stage);
    }
    .ui-specs-title {
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--ui-muted);
        margin-bottom: 0.5rem;
    }
    .ui-spec-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.75rem;
        padding: 0.3rem 0;
        border-top: 1px solid var(--ui-border);
        font-size: 0.82rem;
    }
    .ui-spec-row:first-of-type { border-top: none; padding-top: 0; }
    .ui-spec-k { color: var(--ui-muted); }
    .ui-spec-v {
        font-family: var(--ui-font-mono);
        font-weight: 500;
        color: var(--ui-ink);
        text-align: right;
    }

    /* ============================================================
       BỀ MẶT & KHỐI NỘI DUNG (SURFACE HIERARCHY)
       ============================================================ */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--ui-surface);
        border-radius: var(--ui-radius-stage);
        border-color: var(--ui-border);
        box-shadow: none;
    }

    .ui-card-head {
        display: flex;
        align-items: flex-start;
        gap: 0.7rem;
        padding-bottom: 0.75rem;
        margin-bottom: 0.35rem;
        border-bottom: 1px solid var(--ui-border);
    }
    .ui-card-head.ui-card-head--emphasis {
        border-bottom-color: var(--ui-border-strong);
    }
    .ui-step-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 1.5rem;
        height: 1.5rem;
        border-radius: var(--ui-radius-control);
        background: var(--ui-ink);
        color: #FFFFFF;
        font-family: var(--ui-font-mono);
        font-size: 0.78rem;
        font-weight: 600;
        flex-shrink: 0;
        margin-top: 0.05rem;
    }
    @media (prefers-color-scheme: dark) {
        .ui-step-num { background: var(--ui-accent); color: #FFFFFF; }
    }
    .ui-card-title {
        font-size: 1rem;
        font-weight: 600;
        letter-spacing: -0.015em;
        line-height: 1.3;
        color: var(--ui-ink);
    }
    .ui-card-desc {
        color: var(--ui-muted);
        font-size: 0.855rem;
        line-height: 1.5;
        margin-top: 0.22rem;
        max-width: 68ch;
    }

    /* Tiêu đề phân vùng mở (không đóng hộp) */
    .ui-section {
        margin: 1.25rem 0 0.75rem 0;
        padding-bottom: 0.45rem;
        border-bottom: 1px solid var(--ui-border);
    }
    .ui-section h3 {
        margin: 0;
        font-size: 1.02rem;
        font-weight: 600;
        color: var(--ui-ink);
    }
    .ui-section p {
        margin: 0.25rem 0 0;
        font-size: 0.85rem;
        color: var(--ui-muted);
        max-width: 72ch;
    }

    /* Trạng thái trống có hướng dẫn hành động */
    .ui-empty {
        box-sizing: border-box;
        width: auto;
        max-width: 100%;
        margin: 0;
        display: flex;
        flex-direction: column;
        align-items: flex-start;
        justify-content: center;
        min-height: 220px;
        padding: 1.4rem;
        background: var(--ui-surface-subtle);
        border: 1px dashed var(--ui-border-strong);
        border-radius: var(--ui-radius-stage);
    }

    /* Dải KPI đồng chiều cao: 4 cột trên desktop, 2x2 trên màn hình hẹp */
    .ui-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1.25rem;
    }
    @media (max-width: 680px) {
        .ui-kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    .ui-kpi-item {
        box-sizing: border-box;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        gap: 0.3rem;
        padding: 0.85rem 0.95rem;
        background: var(--ui-surface);
        border: 1px solid var(--ui-border);
        border-radius: var(--ui-radius-stage);
    }
    .ui-kpi-label {
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--ui-muted);
        line-height: 1.3;
    }
    .ui-kpi-value {
        font-family: var(--ui-font-mono);
        font-size: 1.22rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
        color: var(--ui-ink);
        line-height: 1.25;
        word-break: break-word;
    }
    .ui-kpi-note {
        font-size: 0.76rem;
        font-weight: 500;
        color: var(--ui-muted);
        min-height: 1.1rem;
    }
    .ui-empty-icon {
        color: var(--ui-accent);
        margin-bottom: 0.75rem;
        opacity: 0.9;
    }
    .ui-empty-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: var(--ui-ink);
        margin-bottom: 0.3rem;
    }
    .ui-empty-desc {
        font-size: 0.87rem;
        color: var(--ui-muted);
        max-width: 48ch;
        line-height: 1.55;
    }

    /* Thanh thông tin dữ liệu benchmark */
    .ui-run-strip {
        padding: 0.65rem 0.95rem;
        margin-bottom: 1.1rem;
        background: var(--ui-surface);
        border: 1px solid var(--ui-border);
        border-left: 3px solid var(--ui-accent);
        border-radius: var(--ui-radius-control);
        font-size: 0.845rem;
        color: var(--ui-muted);
        line-height: 1.55;
    }
    .ui-run-strip strong { color: var(--ui-ink); font-weight: 600; }

    /* Hàng badge kết quả */
    .ui-pill-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        margin-top: 0.65rem;
    }
    .ui-pill {
        display: inline-flex;
        align-items: center;
        padding: 0.22rem 0.6rem;
        border-radius: var(--ui-radius-control);
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid var(--ui-border);
        background: var(--ui-surface-subtle);
        color: var(--ui-ink);
    }
    .ui-pill--jade {
        background: var(--ui-jade-soft);
        border-color: color-mix(in srgb, var(--ui-jade) 35%, transparent);
        color: var(--ui-jade);
    }
    .ui-pill--accent {
        background: var(--ui-accent-soft);
        border-color: color-mix(in srgb, var(--ui-accent) 35%, transparent);
        color: var(--ui-accent);
    }

    /* ============================================================
       ĐIỀU KHIỂN: NÚT, Ô NHẬP, TABS, SỐ LIỆU, BẢNG
       ============================================================ */
    .stButton > button, .stDownloadButton > button {
        min-height: 2.35rem;
        border-radius: var(--ui-radius-control);
        font-family: var(--ui-font-sans);
        font-size: 0.875rem;
        font-weight: 500;
        border: 1px solid var(--ui-border-strong);
        transition: background-color 120ms ease, border-color 120ms ease;
    }
    .stButton > button:focus-visible,
    .stDownloadButton > button:focus-visible,
    [data-testid="stTab"]:focus-visible {
        outline: 2px solid var(--ui-accent);
        outline-offset: 2px;
    }
    .stButton > button[kind="primary"] {
        border-color: transparent;
        font-weight: 600;
    }
    .stButton > button:disabled,
    .stDownloadButton > button:disabled {
        background: var(--ui-surface-subtle) !important;
        border: 1px solid var(--ui-border-strong) !important;
        color: var(--ui-muted) !important;
        opacity: 0.82 !important;
    }

    [data-testid="stTextInputRootElement"],
    [data-testid="stNumberInputContainer"],
    [data-baseweb="select"] > div,
    [data-baseweb="textarea"] {
        background: var(--ui-surface);
        border-radius: var(--ui-radius-control);
        border-color: var(--ui-border-strong);
    }
    [data-testid="stTextInputRootElement"]:focus-within,
    [data-baseweb="select"] > div:focus-within {
        border-color: var(--ui-accent);
        box-shadow: 0 0 0 3px var(--ui-accent-ring);
    }
    [data-testid="stFileUploaderDropzone"],
    [data-testid="stCameraInput"] {
        border-radius: var(--ui-radius-stage);
        border: 1px dashed var(--ui-border-strong);
        background: var(--ui-surface-subtle);
    }
    [data-testid="stWidgetLabel"] p {
        font-size: 0.86rem;
        font-weight: 500;
        color: var(--ui-ink);
    }

    /* Tabs kiểu vạch chân kiến trúc (không dùng viên thuốc xám) */
    [role="tablist"] {
        background: transparent;
        padding: 0;
        gap: 0.35rem;
        border-bottom: 1px solid var(--ui-border);
        border-radius: 0;
        margin-bottom: 0.75rem;
    }
    [data-testid="stTab"] {
        height: 2.45rem;
        padding: 0 0.95rem;
        border-radius: var(--ui-radius-control) var(--ui-radius-control) 0 0;
        font-size: 0.88rem;
        font-weight: 500;
        color: var(--ui-muted);
        border-bottom: 2px solid transparent;
        transition: color 120ms ease, background-color 120ms ease;
    }
    [data-testid="stTab"]:hover {
        color: var(--ui-ink);
        background: var(--ui-accent-soft);
    }
    [data-testid="stTab"][aria-selected="true"] {
        background: transparent;
        color: var(--ui-ink);
        font-weight: 600;
        border-bottom: 2px solid var(--ui-accent);
        box-shadow: none;
    }
    [data-testid="stTab"] .react-aria-SelectionIndicator { display: none; }

    /* Thông báo phẳng, rõ nét */
    [data-testid="stAlert"] {
        border-radius: var(--ui-radius-control);
        border: 1px solid var(--ui-border);
    }
    [data-testid="stAlert"] p {
        font-size: 0.87rem;
        line-height: 1.55;
    }

    /* Expander gọn gàng */
    [data-testid="stExpander"] {
        background: var(--ui-surface);
        border: 1px solid var(--ui-border);
        border-radius: var(--ui-radius-stage);
    }

    /* Số liệu: dùng font mono tabular cho con số đo đạc */
    [data-testid="stMetric"] {
        padding: 0.1rem 0;
    }
    [data-testid="stMetricLabel"] p {
        color: var(--ui-muted);
        font-size: 0.8rem;
        font-weight: 500;
    }
    [data-testid="stMetricValue"] {
        font-family: var(--ui-font-mono);
        font-size: 1.48rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
        color: var(--ui-ink);
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.78rem;
        color: var(--ui-muted);
    }

    /* Bảng dữ liệu, tiến độ, ảnh */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--ui-border);
        border-radius: var(--ui-radius-stage);
        overflow: hidden;
    }
    [data-testid="stProgress"] [role="progressbar"] > div {
        height: 0.45rem;
        border-radius: 999px;
    }
    [data-testid="stCaptionContainer"] {
        color: var(--ui-muted);
        font-size: 0.82rem;
    }
    [data-testid="stImage"] img {
        border-radius: var(--ui-radius-control);
        border: 1px solid var(--ui-border);
    }
</style>
"""


def inject_css():
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title, description="", meta=None):
    """Tiêu đề trang với khung định vị quang học và dải thông số tùy chọn ở bên phải."""
    desc_html = f"<p>{escape(description)}</p>" if description else ""
    meta_html = ""
    if meta:
        items = "".join(
            f'<div class="ui-meta-item">'
            f'<span class="ui-meta-label">{escape(str(label))}</span>'
            f'<span class="ui-meta-value">{escape(str(value))}</span>'
            f"</div>"
            for label, value in meta
            if value is not None
        )
        if items:
            meta_html = f'<div class="ui-header-meta">{items}</div>'
    st.markdown(
        f'<div class="ui-header">'
        f'<div class="ui-header-main"><h1>{escape(title)}</h1>{desc_html}</div>'
        f"{meta_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


@contextmanager
def card(title=None, description=None, step=None, emphasis=False):
    """Khối bề mặt có viền: tiêu đề, mô tả và số thứ tự (chỉ dùng cho quy trình tuần tự)."""
    with st.container(border=True):
        if title:
            step_html = f'<span class="ui-step-num">{escape(str(step))}</span>' if step is not None else ""
            desc_html = f'<div class="ui-card-desc">{escape(description)}</div>' if description else ""
            cls = "ui-card-head ui-card-head--emphasis" if emphasis else "ui-card-head"
            st.markdown(
                f'<div class="{cls}">{step_html}'
                f'<div><div class="ui-card-title">{escape(title)}</div>{desc_html}</div></div>',
                unsafe_allow_html=True,
            )
        yield


def section_heading(title, description=""):
    """Tiêu đề phân vùng nhẹ với đường kẻ đáy, không đóng hộp."""
    desc_html = f"<p>{escape(description)}</p>" if description else ""
    st.markdown(f'<div class="ui-section"><h3>{escape(title)}</h3>{desc_html}</div>', unsafe_allow_html=True)


def empty_state(title, description):
    """Khung trạng thái chờ rõ ràng trước khi người dùng tải ảnh hoặc chạy tác vụ."""
    icon = (
        '<svg class="ui-empty-icon" width="28" height="28" viewBox="0 0 28 28" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<path d="M3 9V5a2 2 0 0 1 2-2h4M19 3h4a2 2 0 0 1 2 2v4M25 19v4a2 2 0 0 1-2 2h-4M9 25H5a2 2 0 0 1-2-2v-4" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>'
        '<circle cx="14" cy="12" r="3.2" stroke="currentColor" stroke-width="1.6"/>'
        '<path d="M8.8 20.2c1.1-2.2 2.9-3.2 5.2-3.2s4.1 1 5.2 3.2" '
        'stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'
        "</svg>"
    )
    st.markdown(
        f'<div class="ui-empty">{icon}'
        f'<div class="ui-empty-title">{escape(title)}</div>'
        f'<div class="ui-empty-desc">{escape(description)}</div></div>',
        unsafe_allow_html=True,
    )


def run_strip(text_html):
    """Thanh thông tin ngắn gọn về tập dữ liệu / phần cứng benchmark."""
    st.markdown(f'<div class="ui-run-strip">{text_html}</div>', unsafe_allow_html=True)


def kpi_strip(items):
    """Lưới KPI đồng đều chiều cao, hỗ trợ (label, value) hoặc (label, value, note)."""
    cards = []
    for item in items:
        label, value = item[0], item[1]
        note = item[2] if len(item) > 2 and item[2] else ""
        cards.append(
            f'<div class="ui-kpi-item">'
            f'<div class="ui-kpi-label">{escape(str(label))}</div>'
            f'<div class="ui-kpi-value">{escape(str(value))}</div>'
            f'<div class="ui-kpi-note">{escape(str(note))}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="ui-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def pills(items, tone="default"):
    """Hiển thị danh sách thẻ gọn trên một dòng (tone: default | jade | accent)."""
    cls = {"jade": "ui-pill ui-pill--jade", "accent": "ui-pill ui-pill--accent"}.get(tone, "ui-pill")
    body = "".join(f'<span class="{cls}">{escape(str(item))}</span>' for item in items)
    st.markdown(f'<div class="ui-pill-row">{body}</div>', unsafe_allow_html=True)


def badge(text, kind="gray"):
    """kind: gray | green | red | blue."""
    st.badge(text, color=kind)


def sidebar_brand():
    """Khối nhận diện AI HAUI ở đầu thanh bên với biểu tượng khung quang học."""
    mark = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<path d="M3 8V5a2 2 0 0 1 2-2h3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M8 21H5a2 2 0 0 1-2-2v-3" '
        'stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>'
        '<circle cx="12" cy="10.5" r="2.6" stroke="#FFFFFF" stroke-width="1.8"/>'
        '<path d="M7.8 17.2c.9-1.8 2.4-2.6 4.2-2.6s3.3.8 4.2 2.6" '
        'stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round"/>'
        "</svg>"
    )
    st.sidebar.markdown(
        f'<div class="ui-brand">'
        f'<div class="ui-brand-mark">{mark}</div>'
        f'<div><div class="ui-brand-name">AI HAUI</div>'
        f'<div class="ui-brand-sub">Nhận diện khuôn mặt</div></div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def sidebar_nav_anchor(label="Chức năng"):
    """Đánh dấu nhóm radio kế tiếp trong sidebar là menu điều hướng chính."""
    st.sidebar.markdown(
        f'<div class="ui-nav-anchor ui-sidebar-heading">{escape(label)}</div>',
        unsafe_allow_html=True,
    )


def sidebar_specs(title, rows):
    """Bảng thông số cấu hình gọn đặt ở thanh bên thay cho hộp info mặc định."""
    body = "".join(
        f'<div class="ui-spec-row">'
        f'<span class="ui-spec-k">{escape(str(k))}</span>'
        f'<span class="ui-spec-v">{escape(str(v))}</span>'
        f"</div>"
        for k, v in rows
        if v is not None
    )
    st.sidebar.markdown(
        f'<div class="ui-specs"><div class="ui-specs-title">{escape(title)}</div>{body}</div>',
        unsafe_allow_html=True,
    )
