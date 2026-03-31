from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory

import config_data as cfg
from file_history_store import get_history
from vector_stores import VectorStoresService


class RagService:
    def __init__(self) -> None:
        self.vector_service = VectorStoresService(
            embedding=DashScopeEmbeddings(model=cfg.embedding_model_name)
        )
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "你是一个专业的问答助手。你必须仅基于参考资料回答问题。"),
                (
                    "system",
                    "回答时需要在相关句末用 [1][2] 的形式标注引用来源编号。"
                    "若参考资料不足以支撑结论，请明确说明“未在资料中找到”，并给出你需要补充的资料类型。",
                ),
                ("system", "附加系统指令（若为空则忽略）：\n{extra_system_prompt}"),
                ("system", "参考资料：\n{context}"),
                ("system", "你需要根据会话历史记录回应用户问题，对话历史："),
                MessagesPlaceholder("history"),
                ("user", "请回答问题:{input}"),
            ]
        )
        self.chat_model = ChatTongyi(model=cfg.chat_model_name, streaming=True)
        self.chain = self._build_chain()

    def format_documents(self, docs: list[Document]) -> str:
        if not docs:
            return "无参考资料"
        blocks: list[str] = []
        for i, doc in enumerate(docs, 1):
            md = doc.metadata or {}
            filename = md.get("filename", "unknown")
            chunk_index = md.get("chunk_index")
            chunk_total = md.get("chunk_total")
            if chunk_index is not None and chunk_total is not None:
                src = f"{filename}（{chunk_index}/{chunk_total}）"
            else:
                src = filename
            content = (doc.page_content or "").strip()
            blocks.append(f"[{i}] {src}\n{content}")
        return "\n\n".join(blocks)

    def answer_from_context(
        self,
        context: str,
        user_input: str,
        history: list[Any] | None = None,
        extra_system_prompt: str = "",
    ) -> str:
        messages = self.prompt_template.format_messages(
            context=context or "无参考资料",
            history=history or [],
            input=user_input,
            extra_system_prompt=extra_system_prompt or "",
        )
        out = self.chat_model.invoke(messages)
        return StrOutputParser().invoke(out)

    def stream_answer_from_context(
        self,
        context: str,
        user_input: str,
        history: list[Any] | None = None,
        extra_system_prompt: str = "",
    ) -> Iterable[str]:
        messages = self.prompt_template.format_messages(
            context=context or "无参考资料",
            history=history or [],
            input=user_input,
            extra_system_prompt=extra_system_prompt or "",
        )
        for chunk in self.chat_model.stream(messages):
            if chunk is None:
                continue
            yield getattr(chunk, "content", str(chunk))

    def _build_chain(self):
        retriever = self.vector_service.get_retriever()
        input_selector = RunnableLambda(lambda x: x["input"] if isinstance(x, dict) else x)
        chain = (
            {
                "context": input_selector | retriever | RunnableLambda(self.format_documents),
                "input": input_selector,
                "history": RunnableLambda(
                    lambda x: x.get("history", []) if isinstance(x, dict) else []
                ),
                "extra_system_prompt": RunnableLambda(
                    lambda x: x.get("extra_system_prompt", "") if isinstance(x, dict) else ""
                ),
            }
            | self.prompt_template
            | self.chat_model
            | StrOutputParser()
        )
        return RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )
