from src.config import _API_KEY, _BASE_URL, _MODEL
from src.retriever import query_documents
from openai import OpenAI

client = OpenAI(base_url=_BASE_URL, api_key=_API_KEY)

GREETINGS = {
    "hi", "hello", "hey", "greetings", "good morning", 
    "good afternoon", "good evening", "thanks", "thank you", "bye", "goodbye"
}

def is_greeting(question: str) -> bool:
    cleaned = question.strip().lower().rstrip("!.,?")
    return cleaned in GREETINGS

def build_prompt(question: str):
    if is_greeting(question):
        return {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant. Reply politely and concisely to user greetings."},
                {"role": "user", "content": question}
            ],
            "context": ""
        }

    relevant_chunks = query_documents(question, 3)
    relevant_context = "\n\n".join(relevant_chunks) if relevant_chunks else ""
    
    if relevant_context:
        sys_prompt = (
            "You are a strict question-answering assistant. Answer the question using ONLY the provided context below. "
            "If the answer cannot be found in the context, reply exactly: \"I don't know.\" "
            "Do NOT use any outside knowledge."
            "\n\nContext:\n" + relevant_context
        )
    else:
        sys_prompt = (
            "You are a strict question-answering assistant. Answer the question using ONLY provided context. "
            "No relevant context was found in the database, so reply: \"I don't know.\""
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
    return {"messages": messages, "context": relevant_context}

def generate_response(question: str):
    if not is_greeting(question):
        resp = build_prompt(question)
        messages = resp["messages"]
        context = resp["context"]
        
        # If no context was found in the vector DB for a question, immediately return "I don't know."
        if not context:
            return "I don't know.", ""
    else:
        resp = build_prompt(question)
        messages = resp["messages"]
        context = resp["context"]

    response = client.chat.completions.create(
        model=_MODEL,
        messages=messages
    )
    answer = response.choices[0].message.content
    return answer, context