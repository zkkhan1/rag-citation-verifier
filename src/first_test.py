from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

chunks = [
    "The Constitution of India came into effect on 26 January 1950.",
    "Photosynthesis converts sunlight into chemical energy in plants.",
    "PM-KISAN provides income support to farmer families.",
    "The Karnataka capital Bengaluru is known for its tech industry.",
]

chunk_vecs = model.encode(chunks, normalize_embeddings=True)

question = "Which scheme helps farmers financially?"
q_vec = model.encode([question], normalize_embeddings=True)[0]

scores = chunk_vecs @ q_vec
for i in np.argsort(-scores):
    print(f"{scores[i]:.3f}  {chunks[i]}")