from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from datetime import datetime
from typing import Any

from langchain_core.documents import Document

import config_data as cfg
from file_history_store import get_history
from knowledge_base import KnowledgeBaseService
from rag_service import RagService


class AgentChain:
    def __init__(self, rag_service: RagService, kb_service: KnowledgeBaseService) -> None:
        self.rag_service = rag_service
        self.kb_service = kb_service
        self._trace_store: dict[str, list[dict[str, Any]]] = {}
        self.planner_prompt = self._build_planner_prompt()
        self.tools = self._build_tools()

    def get_trace(self, session_id: str) -> list[dict[str, Any]]:
        return list(self._trace_store.get(session_id, []))

    def clear_trace(self, session_id: str) -> None:
        self._trace_store[session_id] = []

    def _record_trace(self, session_id: str, event: dict[str, Any]) -> None:
        if not session_id:
            session_id = "default_session"
        store = self._trace_store.setdefault(session_id, [])
        e = dict(event or {})
        e.setdefault("ts", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        store.append(e)
        if len(store) > 200:
            del store[:-200]

    def _get_session_id(self, config: dict[str, Any] | None) -> str:
        try:
            return (config or {}).get("configurable", {}).get("session_id", "default_session")
        except Exception:
            return "default_session"

    def _get_flag(self, config: dict[str, Any] | None, key: str, default: bool) -> bool:
        try:
            v = (config or {}).get("configurable", {}).get(key)
            if v is None:
                return default
            return bool(v)
        except Exception:
            return default

    def _truncate(self, text: str, max_chars: int = 1200) -> str:
        t = (text or "").strip()
        if len(t) <= max_chars:
            return t
        return t[:max_chars] + "…（截断）"

    def _build_planner_prompt(self):
        from langchain_core.prompts import ChatPromptTemplate

        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是智能体的规划器与控制器。"
                    "你可以使用以下工具完成任务，然后给出最终回答。"
                    "仅输出一个严格的 JSON 对象，不要包含多余文字。"
                    "JSON 格式："
                    "{"
                    '"steps":['
                    '  {"tool":"search","args":{"query":"..."}},'
                    '  {"tool":"add_kb","args":{"content":"..."}},'
                    '  {"tool":"show_history","args":{}},'
                    '  {"tool":"clear_history","args":{}},'
                    '  {"tool":"final","args":{"answer":"..."}}'
                    "]"
                    "}",
                ),
                (
                    "system",
                    "工具说明：\n{tool_desc}\n"
                    "注意："
                    "1) steps 里每一步 tool 必须是工具说明中列出的工具名之一；"
                    "2) args 只包含该工具支持的参数；"
                    "3) 若需要基于知识库回答问题，优先先 search，再 final。",
                ),
                ("user", "用户指令：{input}\n\n已知上下文（可能为空）：\n{scratchpad}"),
            ]
        )

    def _build_tools(self) -> dict[str, dict[str, Any]]:
        return {
            "search": {
                "args": ["query"],
                "desc": "search：在向量知识库中检索参考片段（参数 query）。返回参考片段文本。",
            },
            "add_kb": {
                "args": ["content"],
                "desc": "add_kb：把文本写入知识库（参数 content）。返回入库结果。",
            },
            "add_kb_file": {
                "args": ["path"],
                "desc": "add_kb_file：把本地文件写入知识库（参数 path）。支持 txt/md/json（json 按世界书解析）。",
            },
            "show_history": {
                "args": [],
                "desc": "show_history：查看最近对话记录（无参数）。",
            },
            "clear_history": {
                "args": [],
                "desc": "clear_history：清空当前会话历史（无参数）。",
            },
            "kb_stats": {
                "args": [],
                "desc": "kb_stats：查看知识库条数统计（无参数）。",
            },
            "export_text": {
                "args": ["content"],
                "desc": "export_text：把给定文本导出为本地文件（参数 content）。",
            },
            "export_history": {
                "args": [],
                "desc": "export_history：把当前会话历史导出为 Markdown 文件（无参数）。",
            },
            "help": {
                "args": [],
                "desc": "help：输出可用命令提示（无参数）。",
            },
            "final": {
                "args": ["answer"],
                "desc": "final：给出最终回答（参数 answer 可选）。若 answer 为空，允许调用模型基于已有上下文生成最终回答。",
            },
        }

    def _tool_desc_text(self) -> str:
        return "\n".join(self.tools[name]["desc"] for name in self.tools.keys())

    def _execute_tool(self, tool: str, args: dict[str, Any], session_id: str) -> dict[str, Any]:
        tool = (tool or "").strip()
        args = args or {}

        if tool == "search":
            query = (args.get("query") or "").strip()
            if not query:
                return {"ok": False, "text": "未提供 query", "docs": []}
            retriever = self.rag_service.vector_service.get_retriever()
            docs = retriever.invoke(query) or []
            ctx = self.rag_service.format_documents(docs[: cfg.search_k])
            return {"ok": True, "text": ctx if ctx else "未检索到相关内容", "docs": docs}

        if tool == "add_kb":
            content = (args.get("content") or "").strip()
            if not content:
                return {"ok": False, "text": "未提供 content"}
            filename = f"用户输入_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            msg = self.kb_service.upload_by_str(content, filename)
            return {"ok": True, "text": msg, "filename": filename}

        if tool == "add_kb_file":
            path = (args.get("path") or "").strip().strip('"').strip("'")
            if not path:
                return {"ok": False, "text": "未提供 path"}
            try:
                try:
                    with open(path, encoding="utf-8") as f:
                        data = f.read()
                except Exception:
                    with open(path, encoding="gbk", errors="ignore") as f:
                        data = f.read()
            except Exception as e:
                return {"ok": False, "text": f"读取文件失败：{e}"}
            if not data.strip():
                return {"ok": False, "text": "文件为空，未入库"}
            filename = os.path.basename(path)
            if filename.lower().endswith(".json"):
                msg = self.kb_service.upload_lorebook_json_str(data, filename)
            else:
                msg = self.kb_service.upload_by_str(data, filename)
            return {"ok": True, "text": msg, "filename": filename, "path": path}

        if tool == "show_history":
            hist = get_history(session_id).messages
            if not hist:
                return {"ok": True, "text": "当前会话暂无历史", "count": 0}
            lines: list[str] = []
            for m in hist[-20:]:
                role = "用户" if m.type == "human" else "助手"
                lines.append(f"- {role}: {m.content}")
            return {"ok": True, "text": "\n".join(lines), "count": len(hist)}

        if tool == "clear_history":
            get_history(session_id).clear()
            return {"ok": True, "text": "已清空当前会话历史"}

        if tool == "kb_stats":
            try:
                count = self.rag_service.vector_service.vector_stores._collection.count()
                return {"ok": True, "text": f"知识库条数：{count}", "count": count}
            except Exception as e:
                return {"ok": False, "text": f"无法获取知识库统计：{e}"}

        if tool == "export_text":
            content = (args.get("content") or "").strip()
            if not content:
                return {"ok": False, "text": "未提供 content"}
            export_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exports")
            os.makedirs(export_dir, exist_ok=True)
            fname = f"text_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            path = os.path.join(export_dir, fname)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return {"ok": True, "text": f"已导出到：{path}", "path": path}

        if tool == "export_history":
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
            return {
                "ok": True,
                "text": f"已导出会话历史到：{path}",
                "path": path,
                "count": len(hist),
            }

        if tool == "help":
            return {
                "ok": True,
                "text": (
                    "可用命令：\n"
                    "- 查看历史｜显示历史\n"
                    "- 清空历史\n"
                    "- 知识库统计｜显示知识库\n"
                    "- 入库：<文本>\n"
                    "- 入库文件：<文件路径>\n"
                    "- 检索：<查询>\n"
                    "- 导出文本：<内容>\n"
                    "- 导出历史\n"
                ),
            }

        if tool == "final":
            return {"ok": True, "text": (args.get("answer") or "").strip()}

        return {"ok": False, "text": f"未知工具：{tool}"}

    def _route(self, prompt: str) -> tuple[str, dict[str, Any]]:
        text = prompt.strip()
        if re.search(r"(清空|重置).*(历史|会话)", text):
            return "clear_history", {}
        if re.search(r"(查看|显示).*(历史|会话)", text):
            return "show_history", {}
        if re.search(r"(知识库|KB).*(数量|统计|条数|状态)", text) or text in [
            "知识库统计",
            "显示知识库",
        ]:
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
        if text in ["帮助", "help", "命令", "指令", "指令帮助", "命令帮助"]:
            return "help", {}
        if re.match(r"^(检索|搜索|查询)(:|：)?", text):
            query = re.sub(r"^(检索|搜索|查询)(:|：)?", "", text).strip()
            return "search", {"query": query}
        return "rag", {}

    def invoke(self, inputs: dict[str, Any] | str, config: dict[str, Any] | None = None) -> str:
        if isinstance(inputs, dict):
            prompt = inputs.get("input", "")
            extra_system_prompt = inputs.get("extra_system_prompt", "") or ""
        else:
            prompt = str(inputs)
            extra_system_prompt = ""

        action, params = self._route(prompt)
        session_id = self._get_session_id(config)
        show_tool_calls = self._get_flag(config, "show_tool_calls", default=True)
        self._record_trace(session_id, {"type": "route", "action": action, "input": prompt})

        if action in self.tools and action != "rag":
            result = self._execute_tool(action, params, session_id)
            self._record_trace(
                session_id, {"type": "tool", "tool": action, "args": params, "result": result}
            )
            prefix = "✅ " if result.get("ok") else "❌ "
            if show_tool_calls:
                return prefix + str(result.get("text", ""))
            return str(result.get("text", ""))

        try:
            self._record_trace(session_id, {"type": "plan", "stage": "start"})
            answer = self._plan_and_execute(
                prompt,
                session_id,
                config=config,
                extra_system_prompt=extra_system_prompt,
            )
            if answer:
                self._record_trace(session_id, {"type": "plan", "stage": "done"})
                return answer
        except Exception:
            self._record_trace(session_id, {"type": "plan", "stage": "error"})

        self._record_trace(session_id, {"type": "fallback", "to": "rag"})
        return self.rag_service.chain.invoke(
            {"input": prompt, "extra_system_prompt": extra_system_prompt},
            config=config,
        )

    def stream(
        self, inputs: dict[str, Any] | str, config: dict[str, Any] | None = None
    ) -> Iterable[str]:
        if isinstance(inputs, dict):
            prompt = inputs.get("input", "")
            extra_system_prompt = inputs.get("extra_system_prompt", "") or ""
        else:
            prompt = str(inputs)
            extra_system_prompt = ""

        action, params = self._route(prompt)
        session_id = self._get_session_id(config)
        show_tool_calls = self._get_flag(config, "show_tool_calls", default=True)
        self._record_trace(session_id, {"type": "route", "action": action, "input": prompt})

        if action in self.tools and action != "rag":
            if show_tool_calls:
                yield f"【工具调用】{action} {json.dumps(params or {}, ensure_ascii=False)}\n"
            result = self._execute_tool(action, params, session_id)
            self._record_trace(
                session_id, {"type": "tool", "tool": action, "args": params, "result": result}
            )
            if show_tool_calls:
                prefix = "✅ " if result.get("ok") else "❌ "
                yield prefix + self._truncate(str(result.get("text", ""))) + "\n"
            else:
                yield str(result.get("text", "")) + "\n"
            return

        try:
            if show_tool_calls:
                yield "🧭 正在规划…\n"
            plan = self._make_plan(prompt, session_id=session_id, scratchpad="")
            if not plan:
                raise RuntimeError("plan_empty")
            if show_tool_calls:
                compact_steps: list[dict[str, Any]] = []
                for s in (plan.get("steps") or [])[:8]:
                    tool = (s or {}).get("tool")
                    args = (s or {}).get("args") or {}
                    compact_steps.append({"tool": tool, "args": args})
                yield "【计划】\n" + self._truncate(
                    json.dumps({"steps": compact_steps}, ensure_ascii=False, indent=2),
                    2000,
                ) + "\n\n"

            gathered_docs: list[Document] = []
            for idx, step in enumerate((plan.get("steps") or [])[:8], 1):
                tool = (step or {}).get("tool")
                args = (step or {}).get("args") or {}
                if tool not in self.tools:
                    self._record_trace(
                        session_id,
                        {"type": "tool", "tool": tool, "args": args, "error": "tool_not_allowed"},
                    )
                    continue
                if tool == "final":
                    break
                if show_tool_calls:
                    yield f"【工具调用】第{idx}步 {tool} {json.dumps(args, ensure_ascii=False)}\n"
                result = self._execute_tool(tool, args, session_id)
                self._record_trace(
                    session_id, {"type": "tool", "tool": tool, "args": args, "result": result}
                )
                if tool == "search":
                    gathered_docs.extend(result.get("docs") or [])
                if show_tool_calls:
                    yield "【工具结果】" + self._truncate(str(result.get("text", ""))) + "\n\n"

            if gathered_docs:
                context = self.rag_service.format_documents(gathered_docs[: max(cfg.search_k, 6)])
                history = get_history(session_id).messages
                if show_tool_calls:
                    yield "💬 生成最终回答…\n"
                yield from self.rag_service.stream_answer_from_context(
                    context=context,
                    user_input=prompt,
                    history=history,
                    extra_system_prompt=extra_system_prompt,
                )
                return

            if show_tool_calls:
                yield "💬 生成最终回答…\n"
            for chunk in self.rag_service.chain.stream(
                {"input": prompt, "extra_system_prompt": extra_system_prompt}, config=config
            ):
                yield chunk
            return
        except Exception:
            for chunk in self.rag_service.chain.stream(
                {"input": prompt, "extra_system_prompt": extra_system_prompt}, config=config
            ):
                yield chunk

    def _make_plan(self, prompt: str, session_id: str | None = None, scratchpad: str = ""):
        messages = self.planner_prompt.format_messages(
            input=prompt,
            tool_desc=self._tool_desc_text(),
            scratchpad=scratchpad or "",
        )
        out = self.rag_service.chat_model.invoke(messages)
        text = getattr(out, "content", str(out))
        try:
            first_brace = text.find("{")
            last_brace = text.rfind("}")
            if first_brace != -1 and last_brace != -1:
                text = text[first_brace : last_brace + 1]
            data = json.loads(text)
            if isinstance(data, dict) and "steps" in data:
                if session_id:
                    self._record_trace(
                        session_id,
                        {"type": "plan", "stage": "parsed", "steps": data.get("steps")},
                    )
                return data
        except Exception:
            return None
        return None

    def _plan_and_execute(
        self,
        prompt: str,
        session_id: str,
        config: dict[str, Any] | None,
        extra_system_prompt: str,
    ) -> str | None:
        show_tool_calls = self._get_flag(config, "show_tool_calls", default=True)
        plan = self._make_plan(prompt, session_id=session_id, scratchpad="")
        if not plan:
            return None
        gathered_docs: list[Document] = []
        tool_notes: list[str] = []
        for idx, step in enumerate((plan.get("steps") or [])[:8], 1):
            tool = (step or {}).get("tool")
            args = (step or {}).get("args") or {}
            if tool not in self.tools:
                continue
            if tool == "final":
                break
            result = self._execute_tool(tool, args, session_id)
            self._record_trace(
                session_id, {"type": "tool", "tool": tool, "args": args, "result": result}
            )
            if tool == "search":
                gathered_docs.extend(result.get("docs") or [])
            if show_tool_calls:
                tool_notes.append(
                    f"【工具调用】第{idx}步 {tool} {json.dumps(args, ensure_ascii=False)}\n"
                    f"【工具结果】{self._truncate(str(result.get('text', '')))}"
                )

        if not gathered_docs:
            return None

        context = self.rag_service.format_documents(gathered_docs[: max(cfg.search_k, 6)])
        history = get_history(session_id).messages
        answer = self.rag_service.answer_from_context(
            context=context,
            user_input=prompt,
            history=history,
            extra_system_prompt=extra_system_prompt,
        )
        if show_tool_calls and tool_notes:
            return "\n\n".join(tool_notes) + "\n\n" + answer
        return answer


class AgentService:
    def __init__(self) -> None:
        self.rag = RagService()
        self.kb = KnowledgeBaseService()
        self.vector_service = self.rag.vector_service
        self.chain = AgentChain(self.rag, self.kb)


def _demo() -> None:
    session_config = {"configurable": {"session_id": "123456"}}
    agent = AgentService()
    print(agent.chain.invoke({"input": "入库：尺码推荐：130斤建议选XL。"}, config=session_config))
    print(agent.chain.invoke({"input": "检索：尺码推荐"}, config=session_config))
    print(agent.chain.invoke({"input": "清空历史"}, config=session_config))


if __name__ == "__main__":
    _demo()
