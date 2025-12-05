import google.generativeai as genai
import pdfplumber
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("API_KEY")
genai.configure(api_key=api_key)
print("API key loaded:", api_key is not None)

embedding_model = "models/text-embedding-004"
llm_model = "gemini-2.5-flash"

def load_document(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

def chunk_text(text, chunk_size=300):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

def get_embedding(text):
    result = genai.embed_content(
        model=embedding_model,
        content=text
    )
    return result["embedding"]


def build_vector_db(chunks):
    vectors = [get_embedding(chunk) for chunk in chunks]
    print(np.array(vectors))
    return np.array(vectors)


def retrieve(query, chunks, vectors, top_k=3):
    query_vec = np.array(get_embedding(query))

    sims = cosine_similarity([query_vec], vectors)[0]   # cosine_similarity inbuild method in python

    top_indices = sims.argsort()[-top_k:][::-1]

    retrieved = [(chunks[i], sims[i]) for i in top_indices]
    return retrieved

def ask_llm(query, retrieved_chunks):
    context = "\n\n".join([c for c, s in retrieved_chunks])

    prompt = f"""
You are a helpful assistant. Use ONLY the context below to answer the question.

--- CONTEXT ---
{context}

--- QUESTION ---
{query}

If the answer is not in the context, say: "I don't know based on the document".
"""

    response = genai.GenerativeModel(llm_model)
    result = response.generate_content(prompt)
    return result.text

if __name__ == "__main__":

    text = load_document("documents\Hariharasudhan_Profile.pdf")

    print("Splitting into chunks...")
    chunks = chunk_text(text)

    print("Creating embeddings...")
    vectors = build_vector_db(chunks)

    print("RAG is ready!")

    while True:
        query = input("\nAsk something (or type 'exit'): ")

        if query.lower() == "exit":
            break

        retrieved = retrieve(query, chunks, vectors)

        answer = ask_llm(query, retrieved)
        print("\n💡 Answer:", answer)