import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load policy once
current_dir = os.path.dirname(os.path.abspath(__file__))
policy_path = os.path.join(current_dir, "policies", "lending_policy.txt")

with open(policy_path, "r", encoding="utf-8") as f:
    policy_text = f.read()

documents = [chunk.strip() for chunk in policy_text.split("\n\n") if chunk.strip()]

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedding_model.encode(documents)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))


def retrieve_policy_context(query, k=2):
    query_embedding = embedding_model.encode([query])
    D, I = index.search(np.array(query_embedding), k)
    retrieved_docs = [documents[i] for i in I[0]]
    return "\n".join(retrieved_docs)
