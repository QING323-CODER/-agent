from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from typing import Any

from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config_data as cfg


def check_md5(md5_str: str) -> bool:
    if not os.path.exists(cfg.md5_path):
        os.makedirs(os.path.dirname(cfg.md5_path), exist_ok=True)
        with open(cfg.md5_path, "w", encoding="utf-8") as f:
            f.write("")
        return False

    with open(cfg.md5_path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            stored = line.split("\t", 1)[-1].strip()
            if stored == md5_str:
                return True
    return False


def save_md5(md5_str: str, filename: str | None = None) -> None:
    os.makedirs(os.path.dirname(cfg.md5_path), exist_ok=True)
    with open(cfg.md5_path, "a", encoding="utf-8") as f:
        if filename:
            f.write(f"{filename}\t{md5_str}\n")
        else:
            f.write(md5_str + "\n")


def remove_md5(md5_values: set[str] | None = None, filename: str | None = None) -> int:
    if not os.path.exists(cfg.md5_path):
        return 0
    md5_values = set(md5_values or [])
    filename = (filename or "").strip() or None
    removed = 0
    kept_lines = []
    with open(cfg.md5_path, encoding="utf-8") as f:
        for raw in f.readlines():
            line = raw.strip("\n")
            s = line.strip()
            if not s:
                continue
            stored_filename = None
            if "\t" in s:
                stored_filename, stored_md5 = s.split("\t", 1)
                stored_filename = stored_filename.strip() or None
                stored_md5 = stored_md5.strip()
            else:
                stored_md5 = s
            if (filename and stored_filename == filename) or (stored_md5 in md5_values):
                removed += 1
                continue
            kept_lines.append(line)
    with open(cfg.md5_path, "w", encoding="utf-8") as f:
        for line in kept_lines:
            f.write(line + "\n")
    return removed


def clear_md5() -> None:
    os.makedirs(os.path.dirname(cfg.md5_path), exist_ok=True)
    with open(cfg.md5_path, "w", encoding="utf-8") as f:
        f.write("")


def get_string_md5(input_str: str, encoding: str = "utf-8") -> str:
    str_bytes = input_str.encode(encoding)
    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)
    return md5_obj.hexdigest()


class KnowledgeBaseService:
    def __init__(self) -> None:
        os.makedirs(cfg.persist_directory, exist_ok=True)
        self.chroma = Chroma(
            collection_name=cfg.collection_name,
            embedding_function=DashScopeEmbeddings(model=cfg.embedding_model_name),
            persist_directory=cfg.persist_directory,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            separators=cfg.separators,
            length_function=len,
        )

    def list_files(self, page_size: int = 500) -> list[dict[str, Any]]:
        collection = self.chroma._collection
        total = collection.count()
        offset = 0
        stats: dict[str, dict[str, Any]] = {}
        while offset < total:
            got = collection.get(include=["metadatas"], limit=page_size, offset=offset)
            metadatas = got.get("metadatas") or []
            if not metadatas:
                break
            for md in metadatas:
                md = md or {}
                filename = md.get("filename", "unknown")
                s = stats.setdefault(
                    filename,
                    {"filename": filename, "count": 0, "last_upload_time": ""},
                )
                s["count"] += 1
                upload_time = md.get("upload_time", "")
                if upload_time and upload_time > s["last_upload_time"]:
                    s["last_upload_time"] = upload_time
            offset += len(metadatas)
        return sorted(stats.values(), key=lambda x: (-x["count"], x["filename"]))

    def delete_by_filename(self, filename: str) -> int:
        filename = (filename or "").strip()
        if not filename:
            return 0
        collection = self.chroma._collection
        md5_values = set()
        try:
            total = collection.count()
            offset = 0
            page_size = 500
            while offset < total:
                got = collection.get(
                    include=["metadatas"],
                    where={"filename": filename},
                    limit=page_size,
                    offset=offset,
                )
                metadatas = got.get("metadatas") or []
                if not metadatas:
                    break
                for md in metadatas:
                    md = md or {}
                    v = md.get("md5")
                    if v:
                        md5_values.add(str(v))
                offset += len(metadatas)
        except Exception:
            md5_values = set()
        before = collection.count()
        collection.delete(where={"filename": filename})
        after = collection.count()
        removed = before - after
        remove_md5(md5_values=md5_values, filename=filename)
        return max(0, removed)

    def delete_all(self, batch_size: int = 1000) -> int:
        collection = self.chroma._collection
        removed = 0
        while True:
            got = collection.get(include=[], limit=batch_size)
            ids = got.get("ids") or []
            if not ids:
                break
            collection.delete(ids=ids)
            removed += len(ids)
        clear_md5()
        return removed

    def convert_lorebook_json_str(self, json_text: str) -> dict[str, Any]:
        data = json.loads(json_text)
        entries = data.get("entries", [])
        if isinstance(entries, dict):
            entries = list(entries.values())
        world_book_name = data.get("name", "未命名世界书")
        md_lines: list[str] = []
        md_lines.append(f"# 世界书: {world_book_name}")
        md_lines.append("")
        md_lines.append("> 本文档由 Lorebook JSON 转换而成，用于 Agent 知识库测试。")
        md_lines.append("")
        count = 0
        for entry in entries or []:
            if not isinstance(entry, dict):
                continue
            enabled = entry.get("enabled", True)
            if enabled is False:
                continue
            keys = entry.get("keys", [])
            content = entry.get("content", "") or ""
            comment = entry.get("comment", "未命名条目")
            if isinstance(keys, list):
                key_str = ", ".join(str(k) for k in keys)
            else:
                key_str = str(keys)
            md_lines.append(f"## 条目: {comment}")
            md_lines.append(f"- **核心关键词**: `{key_str}`")
            md_lines.append("### 详细设定:")
            md_lines.append(content.strip())
            md_lines.append("")
            md_lines.append("---")
            md_lines.append("")
            count += 1
        return {
            "name": world_book_name,
            "markdown": "\n".join(md_lines).strip() + "\n",
            "count": count,
        }

    def upload_lorebook_json_str(self, json_text: str, filename: str) -> str:
        converted = self.convert_lorebook_json_str(json_text)
        base = os.path.splitext(os.path.basename(filename))[0] or "worldbook"
        target_name = f"{base}.md"
        msg = self.upload_by_str(converted["markdown"], target_name)
        return f"{msg}（世界书条目：{converted['count']}）"

    def upload_by_str(self, data: str, filename: str) -> str:
        md5_hex = get_string_md5(data)
        if check_md5(md5_hex):
            return f"文件{filename}已存在，无需上传"
        if len(data) > cfg.max_split_char_number:
            knowledge_chunks: list[str] = self.splitter.split_text(data)
        else:
            knowledge_chunks = [data]
        total = len(knowledge_chunks)
        upload_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        metadatas: list[dict[str, Any]] = []
        for idx, _ in enumerate(knowledge_chunks, 1):
            metadatas.append(
                {
                    "filename": filename,
                    "upload_time": upload_time,
                    "operator": "system",
                    "chunk_index": idx,
                    "chunk_total": total,
                    "md5": md5_hex,
                }
            )

        self.chroma.add_texts(
            knowledge_chunks,
            metadatas=metadatas,
        )

        save_md5(md5_hex, filename=filename)
        return f"文件{filename}上传成功"


if __name__ == "__main__":
    service = KnowledgeBaseService()
    r = service.upload_by_str("你好", "test.txt")
    print(r)
