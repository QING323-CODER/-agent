import streamlit as st
from knowledge_base import KnowledgeBaseService
import config_data as cfg
from rag import AgentService
from file_history_store import get_history

# 页面基础配置
st.set_page_config(
    page_title="RAG 智能问答系统", 
    page_icon="🤖", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 自定义 CSS 美化界面
st.markdown("""
<style>
    /* 标题样式 */
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #6B7280;
        text-align: center;
        margin-bottom: 2rem;
    }
    /* 聊天消息气泡样式微调 */
    .stChatMessage {
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 10px;
    }
    /* 隐藏默认的 Header 和 Footer 以求简洁 */
    header {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# 页面头部
st.markdown('<div class="main-title">🤖 RAG 智能问答系统</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">基于本地知识库与历史对话的智能助手</div>', unsafe_allow_html=True)

# 初始化 Session State
if "session_id" not in st.session_state:
    st.session_state["session_id"] = "default_session"
if "rag" not in st.session_state:
    with st.spinner("正在加载知识库与模型..."):
        st.session_state["rag"] = AgentService()
if "kb" not in st.session_state:
    st.session_state["kb"] = KnowledgeBaseService()

top_bar = st.container()
with top_bar:
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        new_session_id = st.text_input(
            "会话ID",
            value=st.session_state["session_id"],
            help="修改 ID 可切换到不同的对话",
        )
        if new_session_id != st.session_state["session_id"]:
            st.session_state["session_id"] = new_session_id
            st.rerun()
    with col2:
        if st.button("清空历史", use_container_width=True, type="primary"):
            hist = get_history(st.session_state["session_id"])
            hist.clear()
            st.rerun()
    with col3:
        try:
            kb_count = st.session_state["rag"].vector_service.vector_stores._collection.count()
            st.caption(f"知识库：{cfg.collection_name}（{kb_count} 条）")
        except Exception:
            st.caption("知识库：未连接")

uploader = st.expander("上传知识库")
with uploader:
    files = st.file_uploader("上传 TXT 文件", type=["txt"], accept_multiple_files=True)
    if files:
        for f in files:
            try:
                text = f.getvalue().decode("utf-8")
            except Exception:
                text = f.getvalue().decode("gbk", errors="ignore")
            msg = st.session_state["kb"].upload_by_str(text, f.name)
            st.success(msg)
        try:
            kb_count = st.session_state["rag"].vector_service.vector_stores._collection.count()
            st.info(f"当前条数：{kb_count}")
        except Exception:
            pass
    st.markdown("---")
    paste = st.text_area("或直接粘贴文本", height=150, placeholder="在此粘贴需要加入知识库的文本")
    col_ok, _ = st.columns([1, 3])
    with col_ok:
        if st.button("添加到知识库", use_container_width=True, type="primary"):
            if paste and paste.strip():
                msg = st.session_state["kb"].upload_by_str(paste.strip(), "粘贴内容.txt")
                st.success(msg)
                try:
                    kb_count = st.session_state["rag"].vector_service.vector_stores._collection.count()
                    st.info(f"当前条数：{kb_count}")
                except Exception:
                    pass
            else:
                st.warning("请输入文本")

# Agent 帮助
with st.expander("Agent 命令帮助"):
    st.markdown("""
    - 查看历史｜显示历史：查看当前会话最近消息
    - 清空历史：清空当前会话消息
    - 知识库统计｜显示知识库：查看向量库条数
    - 入库：文本内容 —— 将文本写入知识库
    - 入库文件：文件路径 —— 读取文件内容写入知识库
    - 检索：查询词 —— 从知识库检索相关片段
    - 导出文本：内容 —— 保存一段文本到 exports 目录
    - 导出历史 —— 将当前会话历史导出为 Markdown
    """)

# 主聊天区域
chat_container = st.container()

with chat_container:
    history = get_history(st.session_state["session_id"]).messages
    
    # 如果没有历史记录，显示欢迎语
    if not history:
        with st.chat_message("assistant", avatar="🤖"):
            st.write("你好！我是你的 RAG 智能助手。我已经学习了本地知识库，请随时向我提问！")
            
    # 渲染历史消息
    for m in history:
        role = "user"
        avatar = "👤"
        if m.type in ["ai", "assistant"]:
            role = "assistant"
            avatar = "🤖"
        with st.chat_message(role, avatar=avatar):
            st.markdown(m.content)

# 底部输入框
prompt = st.chat_input("输入你的问题，按回车发送...")
if prompt:
    # 立即在界面显示用户输入
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)
    
    # 调用 RAG 生成回答
    with st.chat_message("assistant", avatar="🤖"):
        cfg = {"configurable": {"session_id": st.session_state["session_id"]}}
        placeholder = st.empty()
        text_parts = []
        try:
            for chunk in st.session_state["rag"].chain.stream({"input": prompt}, config=cfg):
                if chunk is None:
                    continue
                if isinstance(chunk, str):
                    text_parts.append(chunk)
                else:
                    text_parts.append(getattr(chunk, "content", str(chunk)))
                placeholder.markdown("".join(text_parts))
        except Exception:
            with st.spinner("正在检索知识库并生成回答..."):
                out = st.session_state["rag"].chain.invoke({"input": prompt}, config=cfg)
                placeholder.markdown(out)

trace = []
try:
    trace = st.session_state["rag"].chain.get_trace(st.session_state["session_id"])
except Exception:
    trace = []

with st.expander("执行轨迹/工具调用日志"):
    col_a, col_b = st.columns([1, 3])
    with col_a:
        if st.button("清空轨迹", use_container_width=True):
            try:
                st.session_state["rag"].chain.clear_trace(st.session_state["session_id"])
            except Exception:
                pass
            st.rerun()
    with col_b:
        st.caption(f"当前会话：{st.session_state['session_id']}（{len(trace)} 条）")
    if trace:
        st.json(trace[-100:])
    else:
        st.caption("暂无轨迹")

