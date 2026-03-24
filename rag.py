from vector_stores import VectorStoresService
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as cfg
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from file_history_store import get_history
from knowledge_base import KnowledgeBaseService
from datetime import datetime
import re
import json
import os
import os



class RagService(object):
    def __init__(self):
        self.vector_service=VectorStoresService(embedding=DashScopeEmbeddings(model=cfg.embedding_model_name))
        self.prompt_template=ChatPromptTemplate.from_messages([
            ("system", "你是一个专业的问答助手，你的回答必须基于参考资料:{context}回答问题。"),
            ("system", "你需要根据会话历史记录回应用户问题，对话历史："),
            MessagesPlaceholder("history"),
            ("user", "请回答问题:{input}")
        ])
        self.chat_model=ChatTongyi(model=cfg.chat_model_name, streaming=True)

        self.chain=self.__get_chain()
    

    def __get_chain(self):
        retriever=self.vector_service.get_retriever()

        def format_document(docs:list[Document]):
            if not docs:
                return "无参考资料"
            return "\n".join([doc.page_content for doc in docs])

        input_selector = RunnableLambda(lambda x: x["input"] if isinstance(x, dict) else x)

        chain=( 
            {
                "context": input_selector | retriever | RunnableLambda(format_document),
                "input": input_selector,
                "history": RunnableLambda(lambda x: x.get("history", []) if isinstance(x, dict) else []),
            }
            | self.prompt_template
            | self.chat_model
            | StrOutputParser()
        )
        conversation_chain=RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

        return conversation_chain    

class AgentChain:
    def __init__(self, rag_service: "RagService", kb_service: "KnowledgeBaseService"):
        self.rag_service = rag_service
        self.kb_service = kb_service
        self._trace_store = {}
        self.planner_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "你是智能体的规划器与控制器。"
             "你可以使用以下工具完成任务，然后给出最终回答。"
             "仅输出一个严格的 JSON 对象，不要包含多余文字。"
             "JSON 格式："
             "{"
             "\"steps\":["
             "  {\"tool\":\"search\",\"args\":{\"query\":\"...\"}},"
             "  {\"tool\":\"add_kb\",\"args\":{\"content\":\"...\"}},"
             "  {\"tool\":\"show_history\",\"args\":{}},"
             "  {\"tool\":\"clear_history\",\"args\":{}},"
             "  {\"tool\":\"final\",\"args\":{\"answer\":\"...\"}}"
             "]"
             "}"),
            ("system",
             "工具说明："
             "search：在向量知识库中检索参考片段（参数 query）。"
             "add_kb：把文本写入知识库（参数 content）。"
             "show_history：查看最近对话记录。"
             "clear_history：清空当前会话历史。"
             "final：在完成所需步骤后给出最终回答（参数 answer）。"),
            ("user", "用户指令：{input}")
        ])

    def get_trace(self, session_id: str):
        return list(self._trace_store.get(session_id, []))

    def clear_trace(self, session_id: str):
        self._trace_store[session_id] = []

    def _record_trace(self, session_id: str, event: dict):
        if not session_id:
            session_id = "default_session"
        store = self._trace_store.setdefault(session_id, [])
        e = dict(event or {})
        e.setdefault("ts", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        store.append(e)
        if len(store) > 200:
            del store[:-200]

    def _get_session_id(self, config):
        try:
            return (config or {}).get("configurable", {}).get("session_id", "default_session")
        except Exception:
            return "default_session"

    def _route(self, prompt: str):
        text = prompt.strip()
        if re.search(r"(清空|重置).*(历史|会话)", text):
            return "clear_history", {}
        if re.search(r"(查看|显示).*(历史|会话)", text):
            return "show_history", {}
        if re.search(r"(知识库|KB).*(数量|统计|条数|状态)", text) or text in ["知识库统计","显示知识库"]:
            return "kb_stats", {}
        if re.match(r"^(入库|添加到知识库)(:|：)?", text):
            content = re.sub(r"^(入库|添加到知识库)(:|：)?", "", text).strip()
            return "add_kb", {"content": content}
        if re.match(r"^(入库文件|添加文件到知识库)(:|：)?", text):
            path = re.sub(r"^(入库文件|添加文件到知识库)(:|：)?", "", text).strip()
            return "add_kb_file", {"path": path}
        if re.match(r"^(导出文本|保存文本)(:|：)?", text):
            content = re.sub(r"^(导出文本|保存文本)(:|：)?", "", text).strip()
            return "export_text", {"content": content}
        if re.search(r"(导出|保存).*(历史|会话)", text):
            return "export_history", {}
        if text in ["帮助","help","命令","指令","指令帮助","命令帮助"]:
            return "help", {}
        if re.match(r"^(检索|搜索|查询)(:|：)?", text):
            query = re.sub(r"^(检索|搜索|查询)(:|：)?", "", text).strip()
            return "search", {"query": query}
        return "rag", {}

    def invoke(self, inputs, config=None):
        if isinstance(inputs, dict):
            prompt = inputs.get("input", "")
        else:
            prompt = str(inputs)
        action, params = self._route(prompt)
        session_id = self._get_session_id(config)
        self._record_trace(session_id, {"type": "route", "action": action, "input": prompt})

        if action == "clear_history":
            hist = get_history(session_id)
            hist.clear()
            self._record_trace(session_id, {"type": "tool", "tool": "clear_history", "args": {}, "result": "ok"})
            return "✅ 已清空当前会话历史"
        if action == "show_history":
            hist = get_history(session_id).messages
            if not hist:
                self._record_trace(session_id, {"type": "tool", "tool": "show_history", "args": {}, "result": {"count": 0}})
                return "📭 当前会话暂无历史"
            lines = []
            for m in hist:
                role = "用户" if m.type == "human" else "助手"
                lines.append(f"- {role}: {m.content}")
            self._record_trace(session_id, {"type": "tool", "tool": "show_history", "args": {}, "result": {"count": len(hist)}})
            return "🗂 会话历史：\n" + "\n".join(lines[-20:])
        if action == "add_kb":
            content = params.get("content", "")
            if not content:
                return "❗ 未检测到需要入库的文本。用法示例：入库：今天的规定是……"
            filename = f"用户输入_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            msg = self.kb_service.upload_by_str(content, filename)
            self._record_trace(session_id, {"type": "tool", "tool": "add_kb", "args": {"filename": filename}, "result": msg})
            return f"✅ {msg}"
        if action == "add_kb_file":
            path = (params.get("path","") or "").strip().strip('\"').strip('\'')
            if not path:
                return "❗ 未提供文件路径。用法示例：入库文件：c:/docs/a.txt"
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = f.read()
            except Exception:
                try:
                    with open(path, "r", encoding="gbk", errors="ignore") as f:
                        data = f.read()
                except Exception as e:
                    self._record_trace(session_id, {"type": "tool", "tool": "add_kb_file", "args": {"path": path}, "error": str(e)})
                    return f"❌ 读取文件失败：{e}"
            if not data.strip():
                return "❗ 文件为空，未入库"
            filename = os.path.basename(path)
            msg = self.kb_service.upload_by_str(data, filename)
            self._record_trace(session_id, {"type": "tool", "tool": "add_kb_file", "args": {"path": path, "filename": filename}, "result": msg})
            return f"✅ {msg}"
        if action == "kb_stats":
            try:
                count = self.rag_service.vector_service.vector_stores._collection.count()
                self._record_trace(session_id, {"type": "tool", "tool": "kb_stats", "args": {}, "result": {"count": count}})
                return f"📊 知识库条数：{count}"
            except Exception as e:
                self._record_trace(session_id, {"type": "tool", "tool": "kb_stats", "args": {}, "error": str(e)})
                return f"❌ 无法获取知识库统计：{e}"
        if action == "export_text":
            content = params.get("content","").strip()
            if not content:
                return "❗ 未提供需要导出的文本。用法：导出文本：内容"
            export_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exports")
            os.makedirs(export_dir, exist_ok=True)
            fname = f"text_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            path = os.path.join(export_dir, fname)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            self._record_trace(session_id, {"type": "tool", "tool": "export_text", "args": {"path": path, "chars": len(content)}, "result": "ok"})
            return f"✅ 已导出到：{path}"
        if action == "export_history":
            hist = get_history(session_id).messages
            export_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exports")
            os.makedirs(export_dir, exist_ok=True)
            fname = f"history_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            path = os.path.join(export_dir, fname)
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"# 会话历史（{session_id}）\n\n")
                for m in hist:
                    role = "用户" if m.type == "human" else "助手"
                    f.write(f"**{role}**：{m.content}\n\n")
            self._record_trace(session_id, {"type": "tool", "tool": "export_history", "args": {"path": path}, "result": {"count": len(hist)}})
            return f"✅ 已导出会话历史到：{path}"
        if action == "help":
            self._record_trace(session_id, {"type": "tool", "tool": "help", "args": {}, "result": "ok"})
            return ("可用命令：\n"
                    "- 查看历史｜显示历史\n"
                    "- 清空历史\n"
                    "- 知识库统计｜显示知识库\n"
                    "- 入库：<文本>\n"
                    "- 入库文件：<文件路径>\n"
                    "- 检索：<查询>\n"
                    "- 导出文本：<内容>\n"
                    "- 导出历史\n")
        if action == "search":
            query = params.get("query", "")
            if not query:
                return "❗ 未提供检索内容。用法示例：检索：向量数据库是什么"
            retriever = self.rag_service.vector_service.get_retriever()
            docs = retriever.invoke(query)
            if not docs:
                self._record_trace(session_id, {"type": "tool", "tool": "search", "args": {"query": query}, "result": {"count": 0}})
                return "🔎 未检索到相关内容"
            self._record_trace(session_id, {"type": "tool", "tool": "search", "args": {"query": query}, "result": {"count": len(docs)}})
            snippet = "\n\n---\n\n".join(d.page_content for d in docs[:5])
            return f"🔎 检索到的参考片段：\n\n{snippet}"
        # default：使用模型规划→执行→产出最终回答；失败则回退 RAG
        try:
            self._record_trace(session_id, {"type": "plan", "stage": "start"})
            answer = self._plan_and_execute(prompt, session_id)
            if answer:
                self._record_trace(session_id, {"type": "plan", "stage": "done"})
                return answer
        except Exception:
            self._record_trace(session_id, {"type": "plan", "stage": "error"})
            pass
        self._record_trace(session_id, {"type": "fallback", "to": "rag"})
        return self.rag_service.chain.invoke({"input": prompt}, config=config)

    def stream(self, inputs, config=None):
        if isinstance(inputs, dict):
            prompt = inputs.get("input", "")
        else:
            prompt = str(inputs)
        action, params = self._route(prompt)
        session_id = self._get_session_id(config)
        self._record_trace(session_id, {"type": "route", "action": action, "input": prompt})

        if action == "clear_history":
            yield "🧹 正在清空会话历史…"
            get_history(session_id).clear()
            yield "✅ 已清空当前会话历史"
            self._record_trace(session_id, {"type": "tool", "tool": "clear_history", "args": {}, "result": "ok"})
            return
        if action == "show_history":
            hist = get_history(session_id).messages
            if not hist:
                yield "📭 当前会话暂无历史"
                self._record_trace(session_id, {"type": "tool", "tool": "show_history", "args": {}, "result": {"count": 0}})
                return
            yield "🗂 最近的会话历史：\n"
            for m in hist[-20:]:
                role = "用户" if m.type == "human" else "助手"
                yield f"- {role}: {m.content}\n"
            self._record_trace(session_id, {"type": "tool", "tool": "show_history", "args": {}, "result": {"count": len(hist)}})
            return
        if action == "add_kb":
            content = params.get("content", "")
            if not content:
                yield "❗ 未检测到需要入库的文本。用法示例：入库：今天的规定是……"
                return
            yield "📥 正在写入知识库…"
            filename = f"用户输入_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            msg = self.kb_service.upload_by_str(content, filename)
            yield f"✅ {msg}"
            self._record_trace(session_id, {"type": "tool", "tool": "add_kb", "args": {"filename": filename}, "result": msg})
            return
        if action == "add_kb_file":
            path = (params.get("path","") or "").strip().strip('\"').strip('\'')
            if not path:
                yield "❗ 未提供文件路径。用法示例：入库文件：c:/docs/a.txt"
                return
            try:
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        data = f.read()
                except Exception:
                    with open(path, "r", encoding="gbk", errors="ignore") as f:
                        data = f.read()
            except Exception as e:
                yield f"❌ 读取文件失败：{e}"
                return
            if not data.strip():
                yield "❗ 文件为空，未入库"
                return
            yield "📥 正在写入知识库（文件）…"
            filename = os.path.basename(path)
            msg = self.kb_service.upload_by_str(data, filename)
            yield f"✅ {msg}"
            self._record_trace(session_id, {"type": "tool", "tool": "add_kb_file", "args": {"path": path, "filename": filename}, "result": msg})
            return
        if action == "kb_stats":
            try:
                count = self.rag_service.vector_service.vector_stores._collection.count()
                yield f"📊 知识库条数：{count}"
                self._record_trace(session_id, {"type": "tool", "tool": "kb_stats", "args": {}, "result": {"count": count}})
            except Exception as e:
                yield f"❌ 无法获取知识库统计：{e}"
                self._record_trace(session_id, {"type": "tool", "tool": "kb_stats", "args": {}, "error": str(e)})
            return
        if action == "export_text":
            content = params.get("content","").strip()
            if not content:
                yield "❗ 未提供需要导出的文本。用法：导出文本：内容"
                return
            export_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exports")
            os.makedirs(export_dir, exist_ok=True)
            fname = f"text_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            path = os.path.join(export_dir, fname)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            yield f"✅ 已导出到：{path}"
            self._record_trace(session_id, {"type": "tool", "tool": "export_text", "args": {"path": path, "chars": len(content)}, "result": "ok"})
            return
        if action == "export_history":
            hist = get_history(session_id).messages
            export_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exports")
            os.makedirs(export_dir, exist_ok=True)
            fname = f"history_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            path = os.path.join(export_dir, fname)
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"# 会话历史（{session_id}）\n\n")
                for m in hist:
                    role = "用户" if m.type == "human" else "助手"
                    f.write(f"**{role}**：{m.content}\n\n")
            yield f"✅ 已导出会话历史到：{path}"
            self._record_trace(session_id, {"type": "tool", "tool": "export_history", "args": {"path": path}, "result": {"count": len(hist)}})
            return
        if action == "help":
            yield ("可用命令：\n"
                   "- 查看历史｜显示历史\n"
                   "- 清空历史\n"
                   "- 知识库统计｜显示知识库\n"
                   "- 入库：<文本>\n"
                   "- 入库文件：<文件路径>\n"
                   "- 检索：<查询>\n"
                   "- 导出文本：<内容>\n"
                   "- 导出历史\n")
            self._record_trace(session_id, {"type": "tool", "tool": "help", "args": {}, "result": "ok"})
            return
        if action == "search":
            query = params.get("query", "")
            if not query:
                yield "❗ 未提供检索内容。用法示例：检索：向量数据库是什么"
                return
            yield "🔎 正在检索知识库…"
            retriever = self.rag_service.vector_service.get_retriever()
            docs = retriever.invoke(query)
            if not docs:
                yield "🔎 未检索到相关内容"
                self._record_trace(session_id, {"type": "tool", "tool": "search", "args": {"query": query}, "result": {"count": 0}})
                return
            self._record_trace(session_id, {"type": "tool", "tool": "search", "args": {"query": query}, "result": {"count": len(docs)}})
            for i, d in enumerate(docs[:5], 1):
                yield f"\n参考 {i}：\n{d.page_content}\n"
            return
        # default：流式规划执行；失败则流式回退 RAG
        try:
            yield "🧭 正在规划…"
            plan = self._make_plan(prompt, session_id=session_id)
            if not plan:
                raise RuntimeError("plan_empty")
            for idx, step in enumerate(plan.get("steps", [])[:6], 1):
                tool = (step or {}).get("tool")
                args = (step or {}).get("args") or {}
                if tool == "search":
                    q = args.get("query", "").strip()
                    if not q:
                        continue
                    yield f"🔎 第{idx}步：检索「{q}」…"
                    retriever = self.rag_service.vector_service.get_retriever()
                    docs = retriever.invoke(q)
                    self._record_trace(session_id, {"type": "tool", "tool": "search", "args": {"query": q}, "result": {"count": len(docs or [])}})
                    if docs:
                        for i, d in enumerate(docs[:3], 1):
                            yield f"\n参考 {i}：\n{d.page_content}\n"
                elif tool == "add_kb":
                    content = args.get("content", "").strip()
                    if not content:
                        continue
                    yield f"📥 第{idx}步：写入知识库…"
                    filename = f"计划入库_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                    msg = self.kb_service.upload_by_str(content, filename)
                    yield f"✅ {msg}\n"
                    self._record_trace(session_id, {"type": "tool", "tool": "add_kb", "args": {"filename": filename}, "result": msg})
                elif tool == "show_history":
                    yield f"🗂 第{idx}步：读取历史…"
                    hist = get_history(session_id).messages
                    if not hist:
                        yield "（无历史）\n"
                    else:
                        for m in hist[-10:]:
                            role = "用户" if m.type == "human" else "助手"
                            yield f"- {role}: {m.content}\n"
                    self._record_trace(session_id, {"type": "tool", "tool": "show_history", "args": {}, "result": {"count": len(hist)}})
                elif tool == "clear_history":
                    yield f"🧹 第{idx}步：清空历史…\n"
                    get_history(session_id).clear()
                    self._record_trace(session_id, {"type": "tool", "tool": "clear_history", "args": {}, "result": "ok"})
                elif tool == "final":
                    ans = args.get("answer", "")
                    if ans:
                        self._record_trace(session_id, {"type": "tool", "tool": "final", "args": {}, "result": {"chars": len(ans)}})
                        yield ans
                        return
            # 如果计划没有给出 final，则回退 RAG 生成最终回答
            yield "\n💬 生成最终回答…\n"
            for chunk in self.rag_service.chain.stream({"input": prompt}, config=config):
                yield chunk
            return
        except Exception:
            for chunk in self.rag_service.chain.stream({"input": prompt}, config=config):
                yield chunk

    def _make_plan(self, prompt: str, session_id: str | None = None):
        messages = self.planner_prompt.format_messages(input=prompt)
        out = self.rag_service.chat_model.invoke(messages)
        text = getattr(out, "content", str(out))
        try:
            first_brace = text.find("{")
            last_brace = text.rfind("}")
            if first_brace != -1 and last_brace != -1:
                text = text[first_brace:last_brace+1]
            data = json.loads(text)
            if isinstance(data, dict) and "steps" in data:
                if session_id:
                    self._record_trace(session_id, {"type": "plan", "stage": "parsed", "steps": data.get("steps")})
                return data
        except Exception:
            pass
        return None

    def _plan_and_execute(self, prompt: str, session_id: str):
        plan = self._make_plan(prompt, session_id=session_id)
        if not plan:
            return None
        context_snippets = []
        for step in plan.get("steps", [])[:6]:
            tool = (step or {}).get("tool")
            args = (step or {}).get("args") or {}
            if tool == "search":
                q = args.get("query", "").strip()
                if not q:
                    continue
                retriever = self.rag_service.vector_service.get_retriever()
                docs = retriever.invoke(q) or []
                self._record_trace(session_id, {"type": "tool", "tool": "search", "args": {"query": q}, "result": {"count": len(docs)}})
                context_snippets.extend([d.page_content for d in docs[:5]])
            elif tool == "add_kb":
                content = args.get("content", "").strip()
                if not content:
                    continue
                filename = f"计划入库_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                msg = self.kb_service.upload_by_str(content, filename)
                self._record_trace(session_id, {"type": "tool", "tool": "add_kb", "args": {"filename": filename}, "result": msg})
            elif tool == "show_history":
                _ = get_history(session_id).messages
                self._record_trace(session_id, {"type": "tool", "tool": "show_history", "args": {}, "result": "ok"})
            elif tool == "clear_history":
                get_history(session_id).clear()
                self._record_trace(session_id, {"type": "tool", "tool": "clear_history", "args": {}, "result": "ok"})
            elif tool == "final":
                ans = args.get("answer", "").strip()
                if ans:
                    self._record_trace(session_id, {"type": "tool", "tool": "final", "args": {}, "result": {"chars": len(ans)}})
                    return ans
        # 如果没有显式 final，则用 RAG 结合已检索到的上下文生成
        if context_snippets:
            ctx = "\n".join(context_snippets)
            prompt_with_ctx = f"{prompt}\n\n（已检索参考：\n{ctx}\n）"
            return self.rag_service.chain.invoke({"input": prompt_with_ctx}, config={"configurable": {"session_id": session_id}})
        return None

class AgentService:
    def __init__(self):
        self.rag = RagService()
        self.kb = KnowledgeBaseService()
        self.vector_service = self.rag.vector_service
        self.chain = AgentChain(self.rag, self.kb)

if __name__=="__main__":
    session_config={
        "configurable":{
            "session_id":"123456"
        }
    }
    agent=AgentService()
    print(agent.chain.invoke({"input":"入库：尺码推荐：130斤建议选XL。"},config=session_config))
    print(agent.chain.invoke({"input":"检索：尺码推荐"},config=session_config))
    print(agent.chain.invoke({"input":"清空历史"},config=session_config))
