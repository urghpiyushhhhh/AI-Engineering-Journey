import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

model = SentenceTransformer('all-MiniLM-L6-v2') #384 ka vector
text= "Machine learning is fun"
embedding = model.encode(text)
# print(embedding[:10]) # print first 10 values of the embedding vector

t1 = "there are 24 paid leaves in a year"
t2 = "there are 24 vacation days in a year"
t3 = "i love to play football"

v1 = model.encode(t1)
v2 = model.encode(t2)
v3 = model.encode(t3)

similarity = cosine_similarity(v1, v2)
print(f"Cosine similarity between the two sentences: {similarity:.4f}")

similarity = cosine_similarity(v1, v3)
print(f"Cosine similarity between the first and third sentences: {similarity:.4f}")