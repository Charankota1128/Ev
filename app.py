"""
EV Network Operations — Databricks Apps front end for an AI/BI Genie Space.

Conversational analytics over the `workspace.ev_network_ops` schema:
  - chargers (charger_id, city_hub, region, vendor_name, model_type)
  - gold_charging_sessions (session_id, charger_id, start_time, end_time,
    kwh_delivered, is_failed)
  - gold_fault_alerts (alert_id, charger_id, fault_timestamp, fault_category,
    downtime_minutes)

Deploy notes:
  - Set the `GENIE_SPACE_ID` environment variable in the app's config
    (Manage > Environment variables) before deploying.
  - Grant the app's service principal: `Can use` on the SQL Warehouse used by
    the Genie Space, plus `USE CATALOG` on `workspace`, `USE SCHEMA` and
    `SELECT` on `workspace.ev_network_ops` tables. Without these grants,
    Genie queries return MessageStatus.FAILED.
"""

import logging
import os
import traceback
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

# --- Databricks SDK: authenticate with the Databricks Apps service
#     principal OAuth (no hardcoded tokens or host URLs). ---
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError, PermissionDenied
from databricks.sdk.service.dashboards import MessageStatus

# ---------------------------------------------------------------------------
# Page configuration (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EV Network Operations",
    page_icon="\u26a1",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Theme constants (production dark mode)
# ---------------------------------------------------------------------------
APP_BG = "#0e1117"
CARD_BG = "#161b22"
BORDER = "#30363d"
TEXT = "#e8e8e8"
ACCENT = "#00e676"

CUSTOM_CSS = f"""
<style>
  /* ---- Global ---- */
  .stApp {{
    background-color: {APP_BG};
    color: {TEXT};
  }}
  html, body, [class*="css"] {{
    background-color: {APP_BG};
    color: {TEXT};
  }}
  p, li, span, label {{ color: {TEXT}; }}
  h1, h2, h3, h4 {{ color: {TEXT}; }}
  a {{ color: {ACCENT}; }}

  /* ---- Hero banner ---- */
  .ev-hero {{
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 20px 28px;
    margin-bottom: 18px;
    border-radius: 14px;
    background: linear-gradient(90deg, {CARD_BG} 0%, #10251a 100%);
    border: 1px solid {BORDER};
    border-left: 5px solid {ACCENT};
  }}
  .ev-hero h1 {{
    margin: 0;
    font-size: 1.7rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    color: {TEXT};
  }}
  .ev-hero p {{
    margin: 2px 0 0 0;
    font-size: 0.9rem;
    color: #9aa4b2;
  }}
  .ev-hero .badge {{
    margin-left: auto;
    padding: 4px 12px;
    border-radius: 999px;
    border: 1px solid {ACCENT};
    color: {ACCENT};
    font-size: 0.75rem;
    font-weight: 600;
    white-space: nowrap;
  }}

  /* ---- Sidebar ---- */
  section[data-testid="stSidebar"] {{
    background-color: {CARD_BG};
    border-right: 1px solid {BORDER};
  }}
  section[data-testid="stSidebar"] * {{ color: {TEXT}; }}
  section[data-testid="stSidebar"] .stButton > button {{
    background-color: {CARD_BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 8px;
    width: 100%;
    text-align: left;
    white-space: normal;
    line-height: 1.35;
    font-size: 0.85rem;
    padding: 10px 12px;
    transition: border-color 0.15s ease, color 0.15s ease;
  }}
  section[data-testid="stSidebar"] .stButton > button:hover {{
    border-color: {ACCENT};
    color: {ACCENT};
    background-color: {CARD_BG};
  }}

  /* ---- All app buttons: never white-on-white ---- */
  .stButton > button, div[data-testid="stSidebar"] .stButton > button {{
    background-color: {CARD_BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 8px;
  }}
  .stButton > button:hover {{
    border-color: {ACCENT};
    color: {ACCENT};
  }}

  /* ---- Cards ---- */
  .ev-card {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 16px 18px;
    margin: 10px 0 18px 0;
  }}
  .ev-sidebar-title {{
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #9aa4b2;
    margin: 18px 0 8px 0;
  }}
  .ev-status {{
    font-size: 0.78rem;
    color: #9aa4b2;
    border-top: 1px solid {BORDER};
    padding-top: 10px;
    margin-top: 14px;
  }}
  .ev-status b {{ color: {ACCENT}; font-weight: 600; }}

  /* ---- Chat ---- */
  .ev-user-bubble {{
    background-color: rgba(31, 111, 235, 0.18);
    border: 1px solid rgba(31, 111, 235, 0.45);
    border-radius: 14px 14px 4px 14px;
    padding: 10px 14px;
    margin: 4px 0 12px 12%;
    color: {TEXT};
  }}
  .ev-genie-bubble {{
    background-color: rgba(0, 230, 118, 0.08);
    border: 1px solid rgba(0, 230, 118, 0.35);
    border-radius: 14px 14px 14px 4px;
    padding: 10px 14px;
    margin: 4px 0 12px 2%;
    color: {TEXT};
  }}

  /* ---- Data frames / expanders ---- */
  [data-testid="stDataFrame"] {{
    border: 1px solid {BORDER};
    border-radius: 10px;
  }}
  .streamlit-expanderHeader, details summary p {{
    background-color: {CARD_BG} !important;
    color: {TEXT} !important;
    font-weight: 600;
  }}
  .streamlit-expanderContent, details {{
    background-color: {APP_BG};
    border: 1px solid {BORDER};
  }}

  /* ---- Chat input ---- */
  [data-testid="stChatInput"] textarea,
  [data-testid="stChatInput"] > div {{
    background-color: {CARD_BG} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER};
    border-radius: 10px;
  }}

  /* ---- Scrollbars ---- */
  ::-webkit-scrollbar {{ width: 10px; }}
  ::-webkit-scrollbar-track {{ background: {APP_BG}; }}
  ::-webkit-scrollbar-thumb {{ background: {BORDER}; border-radius: 6px; }}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ev_network_ops_app")

# ---------------------------------------------------------------------------
# 1. Authentication & config
# ---------------------------------------------------------------------------
GENIE_SPACE_ID = os.environ.get("GENIE_SPACE_ID", "").strip()

if not GENIE_SPACE_ID:
    st.error(
        "**Configuration error:** the `GENIE_SPACE_ID` environment variable is "
        "not set. Add it to your Databricks App settings (App details > "
        "Environment variables) with the ID of your EV Network Operations "
        "Genie Space, then redeploy."
    )
    st.stop()


@st.cache_resource
def get_workspace_client() -> WorkspaceClient:
    """Return a WorkspaceClient authenticated with the Databricks Apps
    service principal OAuth (default SDK credential chain — no hardcoded
    tokens or host URLs)."""
    return WorkspaceClient()


w = get_workspace_client()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str, Any]] = []
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id: Optional[str] = None
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt: Optional[str] = None

SAMPLE_PROMPTS = [
    "Which city hub and hardware vendor had the highest session failure rate in October 2026?",
    "Show total downtime minutes by fault category and vendor.",
    "List all chargers with Power Module faults and more than 300 minutes of downtime.",
    "Compare total kWh delivered across regions.",
]

# ---------------------------------------------------------------------------
# Helpers: query result fetching
# ---------------------------------------------------------------------------
def _statement_result_to_dataframe(result: Any) -> pd.DataFrame:
    """Convert a StatementResult (columns + data_array) into a DataFrame."""
    if result is None:
        return pd.DataFrame()
    columns = [c.name for c in (result.columns or [])]
    rows = list(result.data_array or [])
    df = pd.DataFrame(rows, columns=columns if columns else None)
    return df if not df.empty else pd.DataFrame(columns=columns)


def _coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert numeric-looking columns to numeric dtypes via pd.to_numeric."""
    for col in df.columns:
        try:
            converted = pd.to_numeric(df[col], errors="coerce")
            # Only replace if the column is genuinely numeric (some values parse).
            if converted.notna().any():
                df[col] = converted
        except (TypeError, ValueError):
            continue
    return df


def fetch_query_results(
    space_id: str,
    conversation_id: str,
    message_id: str,
    query_attachment: Any,
) -> pd.DataFrame:
    """Fetch rows for a Genie query attachment.

    Primary path: w.genie.get_message_query_result.
    Fallback path: w.statement_execution.get_statement(statement_id).
    """
    try:
        qr = w.genie.get_message_query_result(
            space_id=space_id,
            conversation_id=conversation_id,
            message_id=message_id,
            attachment_id=query_attachment.query_id,
        )
        if qr is not None and getattr(qr, "statement_response", None) is not None:
            df = _statement_result_to_dataframe(
                getattr(qr.statement_response, "result", None)
            )
            if not df.empty:
                return _coerce_numeric_columns(df)
    except Exception as exc:  # noqa: BLE001 — fall back below
        logger.warning("get_message_query_result failed, falling back: %s", exc)

    # Fallback: pull the statement directly from Statement Execution API.
    statement_id = getattr(query_attachment, "statement_id", None)
    if statement_id:
        try:
            statement = w.statement_execution.get_statement(statement_id)
            df = _statement_result_to_dataframe(getattr(statement, "result", None))
            if not df.empty:
                return _coerce_numeric_columns(df)
        except Exception as exc:  # noqa: BLE001
            logger.warning("statement fallback also failed: %s", exc)
            st.warning(
                "Genie generated SQL for this answer, but the result rows "
                "could not be retrieved. Expand **Generated SQL** below to "
                "inspect or run the query yourself."
            )
    return pd.DataFrame()


def _permission_error_message(exc: Exception) -> str:
    """Build a clear, actionable message for permission-related failures."""
    return (
        "**Permission error.** The app's service principal cannot fully "
        "access the Genie Space or its underlying data. Ask your workspace "
        "admin to grant the app's service principal:\n"
        "- `Can use` on the SQL Warehouse used by the Genie Space\n"
        "- `USE CATALOG` on catalog `workspace`\n"
        "- `USE SCHEMA` on schema `workspace.ev_network_ops`\n"
        "- `SELECT` on tables `chargers`, `gold_charging_sessions`, "
        "`gold_fault_alerts`\n\n"
        f"Details: `{exc}`"
    )


def _render_error(exc: Exception, context: str) -> None:
    """Render a friendly error for permission vs. generic failures."""
    if isinstance(exc, PermissionDenied) or "PERMISSION_DENIED" in str(exc).upper():
        st.error(_permission_error_message(exc))
    else:
        st.error(
            f"**Genie request failed** while {context}.\n\nDetails: `{exc}`"
        )


# ---------------------------------------------------------------------------
# 2. Conversational Genie integration
# ---------------------------------------------------------------------------
def send_prompt_to_genie(prompt: str) -> None:
    """Send a user prompt to the Genie Space, preserving multi-turn context.

    - First message: w.genie.start_conversation_and_wait (creates the
      conversation and stores conversation_id in session state).
    - Follow-ups: w.genie.create_message_and_wait on the same conversation.
    """
    st.session_state.messages.append({"role": "user", "content": prompt})

    try:
        if st.session_state.conversation_id is None:
            resp = w.genie.start_conversation_and_wait(
                space_id=GENIE_SPACE_ID, content=prompt
            )
            if getattr(resp, "conversation_id", None):
                st.session_state.conversation_id = resp.conversation_id
        else:
            resp = w.genie.create_message_and_wait(
                space_id=GENIE_SPACE_ID,
                conversation_id=st.session_state.conversation_id,
                content=prompt,
            )
    except DatabricksError as exc:
        st.session_state.messages.append(
            {"role": "assistant", "error": str(exc), "permission": isinstance(exc, PermissionDenied)}
        )
        logger.error("Genie call failed: %s\n%s", exc, traceback.format_exc())
        return
    except Exception as exc:  # noqa: BLE001
        st.session_state.messages.append(
            {"role": "assistant", "error": str(exc), "permission": False}
        )
        logger.error("Genie call failed: %s\n%s", exc, traceback.format_exc())
        return

    # --- Handle failed message status -------------------------------------
    status = getattr(resp, "status", None)
    if status == MessageStatus.FAILED or "FAILED" in str(status).upper():
        st.session_state.messages.append(
            {
                "role": "assistant",
                "error": (
                    "Genie could not complete this request "
                    "(`MessageStatus.FAILED`). This is usually caused by "
                    "missing permissions on the SQL Warehouse or on "
                    "`workspace.ev_network_ops`. Ask your admin to grant the "
                    "app's service principal `Can use` on the warehouse, plus "
                    "`USE CATALOG` / `USE SCHEMA` / `SELECT` on the schema "
                    "and its tables."
                ),
                "permission": True,
            }
        )
        return

    # --- Parse attachments -------------------------------------------------
    conversation_id = st.session_state.conversation_id or ""
    message_id = getattr(resp, "message_id", None) or ""

    text_parts: List[str] = []
    query_blocks: List[Dict[str, Any]] = []
    suggested_questions: List[str] = []

    for att in getattr(resp, "attachments", None) or []:
        # 2a. Narrative text -> render as markdown in the chat bubble.
        text_attachment = getattr(att, "text", None)
        if text_attachment and getattr(text_attachment, "content", None):
            text_parts.append(text_attachment.content)

        # 2b. Query attachment -> fetch rows, show dataframe + SQL expander.
        query_attachment = getattr(att, "query", None)
        if query_attachment:
            sql_text = getattr(query_attachment, "query", None) or ""
            df = pd.DataFrame()
            try:
                df = fetch_query_results(
                    space_id=GENIE_SPACE_ID,
                    conversation_id=conversation_id,
                    message_id=message_id,
                    query_attachment=query_attachment,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to fetch query results: %s", exc)
                st.warning(f"Could not fetch result rows for this query: `{exc}`")
            query_blocks.append({"sql": sql_text, "df": df})

        # 2c. Suggested follow-up questions -> clickable buttons.
        suggested = getattr(att, "suggested_questions", None)
        if suggested and getattr(suggested, "questions", None):
            suggested_questions.extend(suggested.questions)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "text": "\n\n".join(text_parts),
            "queries": query_blocks,
            "suggested": suggested_questions,
            "message_id": message_id,
        }
    )


# ---------------------------------------------------------------------------
# 3. UI: hero banner + sidebar
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="ev-hero">
      <div style="font-size:2.2rem; line-height:1;">\u26a1</div>
      <div>
        <h1>EV Network Operations</h1>
        <p>Conversational analytics on chargers, charging sessions, and fault alerts</p>
      </div>
      <div class="badge">AI/BI GENIE \u2022 LIVE</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## \u26a1 EV Ops Copilot")

    st.markdown('<div class="ev-sidebar-title">Quick Ask</div>', unsafe_allow_html=True)
    for i, sample in enumerate(SAMPLE_PROMPTS):
        if st.button(sample, key=f"quick_ask_{i}", use_container_width=True):
            st.session_state.pending_prompt = sample

    st.markdown('<div class="ev-sidebar-title">Conversation</div>', unsafe_allow_html=True)
    if st.button("\u21bb New Conversation", key="new_conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.conversation_id = None
        st.session_state.pending_prompt = None
        st.toast("Started a new conversation with Genie.", icon="\u26a1")

    st.markdown(
        f"""
        <div class="ev-status">
          Genie Space: <code>{GENIE_SPACE_ID}</code><br/>
          Conversation: <b>{
            "Active" if st.session_state.conversation_id else "New"
          }</b><br/>
          Turns: <b>{len(st.session_state.messages)}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
# Render the conversation history (stored blocks avoid re-fetching on rerun).
for msg_idx, message in enumerate(st.session_state.messages):
    if message["role"] == "user":
        st.markdown(
            f'<div class="ev-user-bubble">{message["content"]}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="ev-genie-bubble">Genie \u2022 EV Ops Copilot</div>',
            unsafe_allow_html=True,
        )

        if message.get("error"):
            if message.get("permission"):
                st.error(message["error"])
            else:
                st.error(f"**Genie request failed.**\n\nDetails: `{message['error']}`")
            continue

        if message.get("text"):
            st.markdown(message["text"])

        for q_idx, block in enumerate(message.get("queries", [])):
            df: pd.DataFrame = block.get("df", pd.DataFrame())
            if df is not None and not df.empty:
                st.dataframe(df, use_container_width=True, hide_index=True)
            with st.expander("Generated SQL", expanded=False):
                st.code(block.get("sql", ""), language="sql")

        for s_idx, question in enumerate(message.get("suggested", [])):
            if st.button(
                question,
                key=f"suggested_{msg_idx}_{s_idx}",
            ):
                st.session_state.pending_prompt = question

# ---------------------------------------------------------------------------
# Handle input (chat box first, then any sidebar / suggested-question prompt)
# ---------------------------------------------------------------------------
user_prompt = st.chat_input(
    "Ask about the EV network — e.g. failure rates, downtime, energy delivered \u2026"
)

if user_prompt:
    st.session_state.pending_prompt = user_prompt

if st.session_state.pending_prompt:
    prompt_to_send = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    with st.chat_message("assistant", avatar="\u26a1"):
        with st.status("Thinking about your EV network question \u2026", expanded=True):
            send_prompt_to_genie(prompt_to_send)
    st.rerun()
