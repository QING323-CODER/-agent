import os

base_dir = os.path.dirname(os.path.abspath(__file__))

md5_path = os.path.join(base_dir, "md5.txt")

collection_name = "rag"
persist_directory = os.path.join(base_dir, "chroma_db")
chat_history_directory = os.path.join(base_dir, "chat_history")
chunk_size = 1000
chunk_overlap = 100
separators = ["\n\n", "\n", " ", "", "?", "!", ".", "？", "！", "。", ",", "，"]
max_split_char_number = 1000
search_k = 4
embedding_model_name = "text-embedding-v1"
chat_model_name = "qwen-plus"
