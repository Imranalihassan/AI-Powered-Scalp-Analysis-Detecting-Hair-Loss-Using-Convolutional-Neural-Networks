import requests
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Lazy loading (IMPORTANT)
vectorstore = None

def load_brain():
    global vectorstore
    if vectorstore is None:
        print("🧠 Loading AI brain...")

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vectorstore = FAISS.load_local(
            "dermatology_index",
            embeddings,
            allow_dangerous_deserialization=True
        )

    return vectorstore


def ask_ai(question):
    db = load_brain()

    docs = db.similarity_search(question, k=2)
    context = " ".join([doc.page_content[:300] for doc in docs])

    prompt = f"""
You are an AI hair specialist.

Answer clearly and briefly.

Context:
{context}

Question:
{question}

Give a short, helpful answer like a doctor.
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]
