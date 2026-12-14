"""Dense retrieval with BAAI/bge-m3: embed reports and questions, take top-k by cosine."""
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-m3"


def top_k(reports, questions, k=8):
    """Return {question_id: [report ids, best first]}. Embeds report["text"] as given."""
    model = SentenceTransformer(MODEL, device="cuda")
    model.half()
    r = model.encode([x["text"] for x in reports], normalize_embeddings=True)
    q = model.encode([x["question"] for x in questions], normalize_embeddings=True)
    del model
    torch.cuda.empty_cache()

    sims = q @ r.T  # normalised vectors, so dot product = cosine
    ids = [x["id"] for x in reports]
    return {
        qu["id"]: [ids[j] for j in np.argsort(-sims[i])[:k]]
        for i, qu in enumerate(questions)
    }
