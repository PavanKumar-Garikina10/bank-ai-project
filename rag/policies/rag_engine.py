import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

# 1️⃣ Load policy document
policy_path = os.path.join("policies", "lending_policy.txt")

with open(policy_path, "r", encoding="utf-8") as f:
    policy_text = f.read()

# 2️⃣ Split into chunks (simple split by paragraphs)
documents = [chunk.strip() for chunk in policy_text.split("\n\n") if chunk.strip()]

print(f"Loaded {len(documents)} policy chunks.")


# 3️⃣ Create embeddings
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = embedding_model.encode(documents)


# 4️⃣ Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

print("FAISS index created.")

# 5️⃣ Ask question
query = input("\nEnter your compliance question: ")

query_embedding = embedding_model.encode([query])
D, I = index.search(np.array(query_embedding), k=2)

retrieved_docs = [documents[i] for i in I[0]]

print("\nRetrieved Policy Context:")
for doc in retrieved_docs:
    print("-", doc)

# 6️⃣ Send to Llama3 with context
context = "\n".join(retrieved_docs)

prompt = f"""
You are a banking compliance assistant.

Use the following policy context to answer the question.

Policy Context:
{context}

Question:
{query}

Answer clearly and based only on the policy.
"""

response = ollama.chat(
    model="llama3",
    messages=[{"role": "user", "content": prompt}]
)

print("\nLLM Answer:")
print(response["message"]["content"])
