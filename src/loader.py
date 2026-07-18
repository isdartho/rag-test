from pathlib import Path
from PyPDF2 import PdfReader

def load_document(file_path: str):
    try:
        path = Path(file_path)
        print(f"File-Name: {path.stem} File-Type: {path.suffix}")
        match path.suffix:
            case ".txt":
                return load_text_document(file_path)
            case ".pdf":
                return load_pdf_document(file_path)
            case _:
                raise Exception(f"Unsupported Extension: {path.suffix}")
    except Exception as e:
        print(f"Error [load_document]: {e}")


def load_text_document(file_path: str):
    data = None
    with open(file_path, "r") as f:
        data = f.read()
    return data

def load_pdf_document(file_path: str):
    data = None
    reader = PdfReader(file_path)
    data = "\n\n".join([page.extract_text() for page in reader.pages])
    return data