from datetime import datetime

import streamlit as st

import config_data as cfg
from file_history_store import get_history
from knowledge_base import KnowledgeBaseService
from rag import AgentService

st.set_page_config(
    page_title="RAG", page_icon="🤖", layout="wide", initial_sidebar_state="collapsed"
)

st.markdown(
    """
<style>
    .stChatMessage {
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 10px;
    }
    header {visibility: hidden;}
    footer {visibility: hidden;}

    .side-sticky {
        position: sticky;
        top: 0.75rem;
        max-height: calc(100vh - 1.5rem);
        overflow-y: auto;
        padding-right: 6px;
    }
    .side-sticky::-webkit-scrollbar {
        width: 6px;
    }
    .side-sticky::-webkit-scrollbar-thumb {
        background: #d1d5db;
        border-radius: 999px;
    }
</style>
""",
    unsafe_allow_html=True,
)

if "session_id" not in st.session_state:
    st.session_state["session_id"] = "default_session"
if "rag" not in st.session_state:
    with st.spinner("正在加载知识库与模型..."):
        st.session_state["rag"] = AgentService()
if "kb" not in st.session_state:
    st.session_state["kb"] = KnowledgeBaseService()

left_col, center_col, right_col = st.columns([1.1, 2.6, 1.3], gap="large")

with left_col:
    st.markdown('<div class="side-sticky">', unsafe_allow_html=True)
    st.subheader("会话")
    new_session_id = st.text_input(
        "会话ID",
        value=st.session_state["session_id"],
        label_visibility="visible",
    )
    if new_session_id != st.session_state["session_id"]:
        st.session_state["session_id"] = new_session_id.strip() or "default_session"
        st.rerun()
    col_a, col_b = st.columns([1, 1])
    with col_a:
        if st.button("新建", width="stretch", key="new_session_btn"):
            st.session_state["session_id"] = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.rerun()
    with col_b:
        if st.button("清空历史", width="stretch", key="clear_history_left_btn"):
            get_history(st.session_state["session_id"]).clear()
            st.rerun()
    hist_count = len(get_history(st.session_state["session_id"]).messages)
    st.caption(f"当前历史：{hist_count} 条")
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="side-sticky">', unsafe_allow_html=True)
    st.subheader("工具")
    try:
        kb_count = st.session_state["rag"].vector_service.vector_stores._collection.count()
        st.caption(f"知识库：{cfg.collection_name}（{kb_count} 条）")
    except Exception:
        st.caption("知识库：未连接")

    if "show_tool_calls" not in st.session_state:
        st.session_state["show_tool_calls"] = True
    st.session_state["show_tool_calls"] = st.checkbox(
        "在对话中显示工具调用",
        value=st.session_state["show_tool_calls"],
        key="show_tool_calls_checkbox",
    )
    if "extra_system_prompt" not in st.session_state:
        st.session_state["extra_system_prompt"] = ""
    st.session_state["extra_system_prompt"] = st.text_area(
        "系统提示词（可选）",
        value=st.session_state["extra_system_prompt"],
        height=110,
        key="extra_system_prompt_textarea",
    )

    session_cfg = {
        "configurable": {
            "session_id": st.session_state["session_id"],
            "show_tool_calls": st.session_state["show_tool_calls"],
        }
    }
    tab_tools, tab_kb, tab_trace = st.tabs(["常用", "知识库", "轨迹"])

    with tab_tools:
        if st.button("导出历史", width="stretch", key="export_history_btn"):
            out = st.session_state["rag"].chain.invoke(
                {
                    "input": "导出历史",
                    "extra_system_prompt": st.session_state.get("extra_system_prompt", ""),
                },
                config=session_cfg,
            )
            st.success(out)
        export_text = st.text_area("导出文本", height=120, key="export_text_content")
        if st.button("导出为文件", width="stretch", type="primary", key="export_text_btn"):
            content = (export_text or "").strip()
            if not content:
                st.warning("请输入要导出的文本")
            else:
                out = st.session_state["rag"].chain.invoke(
                    {
                        "input": f"导出文本：{content}",
                        "extra_system_prompt": st.session_state.get("extra_system_prompt", ""),
                    },
                    config=session_cfg,
                )
                st.success(out)
        st.divider()
        st.markdown(
            "\n".join(
                [
                    "- 入库文件：上传 txt/md/json（json 自动按世界书解析）",
                    "- 清空历史：清空当前会话消息",
                    "- 导出历史：导出当前会话为 Markdown",
                ]
            )
        )

    with tab_kb:
        files = st.file_uploader(
            "入库文件",
            type=["txt", "md", "json"],
            accept_multiple_files=True,
            key="kb_upload_files",
        )
        if files:
            for f in files:
                try:
                    text = f.getvalue().decode("utf-8")
                except Exception:
                    text = f.getvalue().decode("gbk", errors="ignore")
                if f.name.lower().endswith(".json"):
                    try:
                        msg = st.session_state["kb"].upload_lorebook_json_str(text, f.name)
                    except Exception as e:
                        st.error(f"JSON 世界书解析失败：{f.name}（{e}）")
                        continue
                else:
                    msg = st.session_state["kb"].upload_by_str(text, f.name)
                st.success(msg)

        paste = st.text_area("粘贴入库", height=110, key="kb_paste_text")
        if st.button("添加", width="stretch", type="primary", key="kb_paste_btn"):
            content = (paste or "").strip()
            if not content:
                st.warning("请输入文本")
            else:
                msg = st.session_state["kb"].upload_by_str(content, "粘贴内容.txt")
                st.success(msg)

        st.divider()
        try:
            files_stats = st.session_state["kb"].list_files()
        except Exception as e:
            files_stats = []
            st.error(f"无法读取知识库文件列表：{e}")
        if files_stats:
            st.dataframe(files_stats, width="stretch", hide_index=True)
            filenames = [f.get("filename") for f in files_stats if f.get("filename")]
            selected = st.multiselect("删除文件", options=filenames, key="kb_delete_files")
            confirm = st.checkbox("确认删除选中文件", key="kb_delete_confirm")
            if st.button("删除选中", width="stretch", type="primary", key="kb_delete_btn"):
                if not selected:
                    st.warning("请先选择要删除的文件")
                elif not confirm:
                    st.warning("请勾选确认删除")
                else:
                    removed_total = 0
                    for fn in selected:
                        try:
                            removed_total += st.session_state["kb"].delete_by_filename(fn)
                        except Exception as e:
                            st.error(f"删除失败：{fn}（{e}）")
                    st.success(f"已删除 {len(selected)} 个文件（向量条目约 {removed_total} 条）")
                    st.rerun()

            st.divider()
            clear_confirm = st.checkbox("确认清空整个知识库", key="kb_clear_confirm")
            if st.button("清空知识库", width="stretch", key="kb_clear_btn"):
                if not clear_confirm:
                    st.warning("请勾选确认清空")
                else:
                    removed = st.session_state["kb"].delete_all()
                    st.success(f"已清空知识库（删除 {removed} 条向量）")
                    st.rerun()
        else:
            st.caption("知识库暂无可管理的文件记录")

    with tab_trace:
        trace = []
        try:
            trace = st.session_state["rag"].chain.get_trace(st.session_state["session_id"])
        except Exception:
            trace = []
        if st.button("清空轨迹", width="stretch", key="clear_trace_btn"):
            try:
                st.session_state["rag"].chain.clear_trace(st.session_state["session_id"])
            except Exception:
                pass
            st.rerun()
        st.caption(f"当前会话：{st.session_state['session_id']}（{len(trace)} 条）")
        if trace:
            st.json(trace[-120:])
        else:
            st.caption("暂无轨迹")
    st.markdown("</div>", unsafe_allow_html=True)

with center_col:
    st.subheader("对话")
    history = get_history(st.session_state["session_id"]).messages
    if not history:
        with st.chat_message("assistant", avatar="🤖"):
            st.write("你好！我会基于知识库与对话历史回答问题。")
    for m in history:
        role = "user"
        avatar = "👤"
        if m.type in ["ai", "assistant"]:
            role = "assistant"
            avatar = "🤖"
        with st.chat_message(role, avatar=avatar):
            st.markdown(m.content)

prompt = st.chat_input("输入你的问题，按回车发送…")
if prompt:
    with center_col:
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar="🤖"):
            cfg_session = {
                "configurable": {
                    "session_id": st.session_state["session_id"],
                    "show_tool_calls": st.session_state.get("show_tool_calls", True),
                }
            }
            placeholder = st.empty()
            text_parts = []
            try:
                for chunk in st.session_state["rag"].chain.stream(
                    {
                        "input": prompt,
                        "extra_system_prompt": st.session_state.get("extra_system_prompt", ""),
                    },
                    config=cfg_session,
                ):
                    if chunk is None:
                        continue
                    if isinstance(chunk, str):
                        text_parts.append(chunk)
                    else:
                        text_parts.append(getattr(chunk, "content", str(chunk)))
                    placeholder.markdown("".join(text_parts))
            except Exception:
                out = st.session_state["rag"].chain.invoke(
                    {
                        "input": prompt,
                        "extra_system_prompt": st.session_state.get("extra_system_prompt", ""),
                    },
                    config=cfg_session,
                )
                placeholder.markdown(out)
