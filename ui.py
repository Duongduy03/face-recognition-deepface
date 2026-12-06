"""Giao diện kiểu shadcn/ui cho app.py: CSS bổ sung cho theme trong .streamlit/config.toml và vài hàm dựng khối."""
from contextlib import contextmanager

import streamlit as st

# Viền/nền dùng color-mix theo màu chữ hiện tại nên tự đổi theo theme sáng/tối
_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --ui-border: color-mix(in srgb, currentColor 14%, transparent);
        --ui-muted-bg: color-mix(in srgb, currentColor 5%, transparent);
        --ui-muted-fg: color-mix(in srgb, currentColor 60%, transparent);
        --ui-bg: #ffffff;
    }
    @media (prefers-color-scheme: dark) { :root { --ui-bg: #09090b; } }

    /* Khung trang */
    [data-testid="stMainBlockContainer"] { max-width: 1100px; padding-top: 3rem; }
    footer, [data-testid="stFooter"] { display: none; }
    [data-testid="stHeader"] { background: transparent; }

    /* Tiêu đề trang */
    .ui-header { margin-bottom: 1.5rem; padding-bottom: 1.25rem; border-bottom: 1px solid var(--ui-border); }
    .ui-header h1 { font-size: 1.875rem; font-weight: 700; letter-spacing: -0.025em; line-height: 1.2; margin: 0; padding: 0; }
    .ui-header p { color: var(--ui-muted-fg); font-size: 0.95rem; margin: 0.4rem 0 0; }
    h2, h3 { letter-spacing: -0.02em; font-weight: 600; }

    /* Card */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 0.75rem;
        border-color: var(--ui-border);
    }
    .ui-card-title { font-size: 1rem; font-weight: 600; letter-spacing: -0.01em; line-height: 1.3; }
    .ui-card-desc { color: var(--ui-muted-fg); font-size: 0.85rem; margin-top: 0.2rem; }

    /* Sidebar */
    [data-testid="stSidebar"] { border-right: 1px solid var(--ui-border); }
    [data-testid="stSidebarNavLink"] { border-radius: 0.375rem; font-size: 0.875rem; font-weight: 500; }
    [data-testid="stSidebarNavLink"][aria-current="page"] { background: var(--ui-muted-bg); }

    /* Nút */
    .stButton > button, .stDownloadButton > button {
        height: 2.25rem; border-radius: 0.375rem; font-size: 0.875rem; font-weight: 500;
        border: 1px solid var(--ui-border); box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }
    .stButton > button[kind="primary"] { border-color: transparent; }

    /* Ô nhập */
    [data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"],
    [data-baseweb="select"] > div, [data-baseweb="textarea"] {
        background: transparent; border-radius: 0.375rem; border-color: var(--ui-border);
    }
    [data-testid="stTextInputRootElement"]:focus-within, [data-baseweb="select"] > div:focus-within {
        box-shadow: 0 0 0 3px var(--ui-muted-bg); border-color: var(--ui-muted-fg);
    }
    [data-testid="stFileUploaderDropzone"], [data-testid="stCameraInput"] {
        border-radius: 0.5rem; border: 1px dashed var(--ui-border); background: var(--ui-muted-bg);
    }
    [data-testid="stWidgetLabel"] p { font-size: 0.875rem; font-weight: 500; }

    /* Alert: nền phẳng, viền mảnh */
    [data-testid="stAlert"] { border-radius: 0.5rem; border: 1px solid var(--ui-border); }
    [data-testid="stAlertContainer"] { background: transparent; color: inherit; }
    [data-testid="stAlert"] p { font-size: 0.875rem; }

    /* Tabs */
    [role="tablist"] {
        background: var(--ui-muted-bg); padding: 0.25rem; border-radius: 0.5rem; gap: 0.15rem;
        width: fit-content; box-shadow: none; border: none;
    }
    [data-testid="stTab"] { height: 2rem; border-radius: 0.375rem; padding: 0 0.85rem; font-weight: 500; font-size: 0.875rem; }
    [data-testid="stTab"][aria-selected="true"] { background: var(--ui-bg); box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08); }
    [data-testid="stTab"] .react-aria-SelectionIndicator { display: none; }

    /* Số liệu, bảng, progress */
    [data-testid="stMetricLabel"] p { color: var(--ui-muted-fg); font-size: 0.8rem; font-weight: 500; }
    [data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em; }
    [data-testid="stDataFrame"] { border: 1px solid var(--ui-border); border-radius: 0.5rem; overflow: hidden; }
    [data-testid="stProgress"] [role="progressbar"] > div { height: 0.5rem; border-radius: 999px; }
    [data-testid="stCaptionContainer"] { color: var(--ui-muted-fg); }
    [data-testid="stImage"] img { border-radius: 0.5rem; }
</style>
"""


def inject_css():
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title, description=""):
    desc = f"<p>{description}</p>" if description else ""
    st.markdown(f'<div class="ui-header"><h1>{title}</h1>{desc}</div>', unsafe_allow_html=True)


@contextmanager
def card(title=None, description=None):
    """Card có viền: tiêu đề + mô tả muted ở trên, nội dung bên trong."""
    with st.container(border=True):
        if title:
            desc = f'<div class="ui-card-desc">{description}</div>' if description else ""
            st.markdown(f'<div class="ui-card-title">{title}</div>{desc}', unsafe_allow_html=True)
        yield


def badge(text, kind="gray"):
    """kind: gray | green | red | blue."""
    st.badge(text, color=kind)


_LOGO = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='170' height='36' viewBox='0 0 170 36'>"
    "<rect width='32' height='32' y='2' rx='8' fill='%2318181b'/>"
    "<text x='16' y='23' font-family='Inter,Arial,sans-serif' font-size='13' font-weight='700' "
    "fill='white' text-anchor='middle'>AI</text>"
    "<text x='42' y='17' font-family='Inter,Arial,sans-serif' font-size='14' font-weight='600' fill='%2318181b'>AI HAUI</text>"
    "<text x='42' y='31' font-family='Inter,Arial,sans-serif' font-size='11' fill='%2371717a'>Face Recognition</text>"
    "</svg>"
)


def sidebar_brand():
    st.logo(_LOGO, size="large")
