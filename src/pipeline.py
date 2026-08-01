from src.vector_store import load_document_to_store, delete_collection, list_all_files
from src.generator import generate_response
from pathlib import Path

class RAG:
    def __init__(self):
        pass

    def _purge_memory(self):
        print(f"Purging Memory...")
        delete_collection()
        print(f"Memory Purged!")

    def get_files_in_memory(self):
        files = list_all_files
        return files

    def ingest(self, file_path: str):
        source = Path(file_path)
        result = {'status': '', 'message': ''}
        if(source.is_dir()):
            files = [file for file in source.iterdir() if file.is_file()]
            for file in files:
                print(f"Loading {file} ...")
                load_document_to_store(str(file))
            print(f"Loaded {len(files)} file(s) in {file_path}")
            result["message"] = f"Loaded {len(files)} file(s) in {file_path}"
        else:
            load_document_to_store(file_path)
            print(f"Loaded {file_path}")
            result["message"] = f"Loaded {file_path}"

        result["status"] = "OK"
        return result
    
    def ask(self, query:str):
        print(f"Question: {query}")
        resp, context = generate_response(query)
        print(f"Answer: {resp}")
        return resp, context