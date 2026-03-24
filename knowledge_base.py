import os
import config_data as cfg
import hashlib
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime

def check_md5(md5_str:str):
    if not os.path.exists(cfg.md5_path):
        open(cfg.md5_path,"w",encoding="utf-8").close()
        return False
    else:
        for line in open(cfg.md5_path,"r",encoding="utf-8").readlines():
            line=line.strip()
            if line==md5_str:
                return True
        return False



def save_md5(md5_str:str):
    with open(cfg.md5_path,"a",encoding="utf-8") as f:
        f.write(md5_str+"\n")




def get_string_md5(input_str:str,encoding:str="utf-8"):
    str_bytes=input_str.encode(encoding)
    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)
    return md5_obj.hexdigest()



class KnowledgeBaseService:
    def __init__(self):
        os.makedirs(cfg.persist_directory,exist_ok=True)
        self.chroma=Chroma(
            collection_name=cfg.collection_name,
            embedding_function=DashScopeEmbeddings(model=cfg.embedding_model_name),
            persist_directory=cfg.persist_directory,
        )
        self.spliter=RecursiveCharacterTextSplitter(
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            separators=cfg.separators,
            length_function=len,
        )

    def upload_by_str(self,data:str,filename:str):
        """
        上传字符串数据向量化知识库
        """
        md5_hex=get_string_md5(data)
        if check_md5(md5_hex):
            return(f"文件{filename}已存在，无需上传")
        if len(data)>cfg.max_split_char_number:
            knowledge_chunks:list[str]=self.spliter.split_text(data)
        else:
            knowledge_chunks=[data]
        metedata={
            "filename":filename,
            "upload_time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator":"system",
        }

        self.chroma.add_texts(
            knowledge_chunks,
            metadatas=[metedata for _ in knowledge_chunks]
        )

        save_md5(md5_hex)
        return(f"文件{filename}上传成功")


if __name__=="__main__":
    service=KnowledgeBaseService()
    r=service.upload_by_str("你好","test.txt")
    print(r)
