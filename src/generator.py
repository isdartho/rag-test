from src.config import _API_KEY, _BASE_URL, _MODEL
from src.retriever import query_documents
from openai import OpenAI

client = OpenAI(base_url=_BASE_URL, api_key=_API_KEY)


def build_prompt(question: str):
    relevant_context = "\n\n".join(query_documents(question, 3))
    sys_prompt = (
        "You are an assistant for question-answering tasks. Use the "
        "retrieved context to answer the question. If you "
        "dont know say I don't know. "
        "\n\nContext:\n" + relevant_context
    )
    messages = [
        {
            "role": "system",
            "content": sys_prompt
        },
        {
            "role": "user",
            "content": question
        }
    ]
    return messages

def generate_response(question: str):
    messages = build_prompt(question)
    response = client.chat.completions.create(
        model=_MODEL,
        messages=messages
    )
    answer = response.choices[0].message.content
    return answer