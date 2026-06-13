import google.generativeai as genai
from pypdf import PdfReader
import numpy as np

genai.configure(api_key="YOUR_GEMINI_API_KEY")

print("Reading PDF...")
reader = PdfReader("campus_data.pdf")
text = ""
for page in reader.pages:
    if page.extract_text():
        text += page.extract_text() + "\n"

chunk_size = 1000
chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

print("Converting text to vectors...")
chunk_embeddings = []
for chunk in chunks:
    result = genai.embed_content(
        model="models/gemini-embedding-001",
        content=chunk,
        task_type="retrieval_document"
    )
    chunk_embeddings.append(result['embedding'])

print("CampusBro is ready.\n" + "-" * 50)

while True:
    question = input("You: ")
    if question.lower() == 'exit':
        break

    question_emb = genai.embed_content(
        model="models/gemini-embedding-001",
        content=question,
        task_type="retrieval_query"
    )['embedding']

    scores = []
    for doc_emb in chunk_embeddings:
        score = np.dot(question_emb, doc_emb) / (np.linalg.norm(question_emb) * np.linalg.norm(doc_emb))
        scores.append(score)

    top_indices = np.argsort(scores)[-3:][::-1]
    best_chunks = [chunks[i] for i in top_indices]
    context = "\n\n---\n\n".join(best_chunks)

    model = genai.GenerativeModel("gemini-2.5-flash")
    prompt = f"You are 'CampusBro', a helpful RAG assistant. Use ONLY the context below to answer. If not in context, say 'I don't have that info, bro.'\n\nContext:\n{context}\n\nQuestion: {question}"
    
    response = model.generate_content(prompt)
    print(f"\nCampusBro: {response.text}\n" + "-" * 50)