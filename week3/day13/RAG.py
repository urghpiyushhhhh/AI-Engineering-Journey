import os
import time
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
import numpy as np
from sentence_transformers import SentenceTransformer
import sys

model = SentenceTransformer('all-MiniLM-L6-v2') #384 ka vector

load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("API key kaha hai bhai")
client=Groq(api_key=my_api_key)
groqmodel = "openai/gpt-oss-120b"

# knowledge base
documents = [
    "Employee leave policy: Employees are entitled to 24 paid leaves in a year.",

    "employees work from office on tuesday, wednesday and thursdays",
    "Monday and Friday are optional work from home days for employees.",

    "Emplyees recieve 3000 per month for gym reimbursement.",

    "Employees can claim 2000 per month for home internet reimbursement.",

    "Employees have a 90 days noyice period before leaving the company."
]

document_embeddings = model.encode(documents)
print("size of document embeddings:", sys.getsizeof(document_embeddings), "Bytes, means ", sys.getsizeof(document_embeddings)/1024, "KB")

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(qembedding):
    scores = []
    for i, document in enumerate(document_embeddings):
        score = cosine_similarity(qembedding, document)
        scores.append((score, documents[i]))
    scores.sort(reverse=True)
    return scores[0] # 0.3 line

def ask_llm(question, context):
    

    sys_prompt = f"""
    answer in one line only, and answer only on based no this context, DO NOT HALLUCINATE
    Context: {context}
    """
    sys_message = {
        "role" : "system",
        "content" : sys_prompt
    }

    message = {
        "role" : "user",
        "content" : question
    }

    messages = [sys_message, message]
    response = client.chat.completions.create(model = groqmodel, messages = messages)
    ans = response.choices[0].message.content
    return ans


query = "how much vacations do i get in a year?"
qembedding= model.encode(query)

score, context = retrieve(qembedding)

ans = ask_llm(query, context)
print(ans)