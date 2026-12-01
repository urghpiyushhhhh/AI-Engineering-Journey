
# ===========================================================
# PART ONE: IMPORT LIBRARIES
# ===========================================================

import os
import pprint
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer
from groq import Groq


# Load environment variables
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Validate API keys
if not QDRANT_URL or not QDRANT_API_KEY or not GROQ_API_KEY:
    raise ValueError("Missing API keys. Check your .env file!")


# ===========================================================
# PART TWO: CONNECT TO QDRANT
# ===========================================================

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

print("Connected to Qdrant successfully!")


# ===========================================================
# PART THREE: CREATE COLLECTION
# ===========================================================

COLLECTION_NAME = "knowledge"
EMBEDDING_DIMENSION = 384

# Delete existing collection if it exists
if client.collection_exists(COLLECTION_NAME):
    print(f"Deleting existing collection: {COLLECTION_NAME}")
    client.delete_collection(COLLECTION_NAME)

# Create a new collection
client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDING_DIMENSION,
        distance=Distance.COSINE
    )
)

print(f"Created collection: {COLLECTION_NAME}")


# ===========================================================
# PART FOUR: LOAD KNOWLEDGE BASE
# ===========================================================

with open("knowledge_base.txt", "r", encoding="utf-8") as f:
    documents = [
        line.strip()
        for line in f
        if line.strip()
    ]

if not documents:
    raise ValueError("knowledge_base.txt is empty!")

print(f"Loaded {len(documents)} documents from knowledge_base.txt")


# ===========================================================
# PART FIVE: GENERATE EMBEDDINGS
# ===========================================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded successfully!")

print("Generating embeddings...")

embeddings = model.encode(documents)

print(f"Generated embeddings for {len(embeddings)} documents.")


# ===========================================================
# PART SIX: CREATE POINTS
# ===========================================================

points = []

for i, embedding in enumerate(embeddings):

    point = PointStruct(
        id=i + 1,
        vector=embedding.tolist(),
        payload={
            "text": documents[i]
        }
    )

    points.append(point)

print(f"Created {len(points)} Qdrant points.")


# ===========================================================
# PART SEVEN: UPLOAD POINTS TO QDRANT
# ===========================================================

print(f"Uploading points to collection '{COLLECTION_NAME}'...")

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points
)

print(f"Successfully uploaded {len(points)} points!")


# ===========================================================
# PART EIGHT: TEST RETRIEVAL
# ===========================================================

def search(query, top_k=3):

    # Generate embedding for user query
    query_embedding = model.encode(query).tolist()

    # Search similar vectors in Qdrant
    result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k,
        with_payload=True
    ).points

    return result


# ===========================================================
# PART NINE: TEST SEARCH FUNCTION
# ===========================================================

query = "How many vacation days do I get?"

results = search(query, top_k=3)

print("\nSearch results for query:", query)

for result in results:

    print(f"""
    ID: {result.id}
    Score: {result.score}
    Text: {result.payload['text']}
    """)


# ===========================================================
# PART TEN: CONNECT TO GROQ LLM
# ===========================================================

groq_client = Groq(
    api_key=GROQ_API_KEY
)

print("Connected to Groq successfully!")


# ===========================================================
# PART ELEVEN: ASK LLM WITH CONTEXT
# ===========================================================

def ask_llm(question, context):

    sys_prompt = f"""
    You are a helpful AI assistant.

    Answer the user's question using ONLY the provided context.

    Rules:
    1. Answer in one line only.
    2. Do not use outside knowledge.
    3. Do not hallucinate or make up information.
    4. If the answer is not available in the context,
       say: "I don't have enough information to answer this question."

    Context:
    {context}
    """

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

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages
    )

    return response.choices[0].message.content


# ===========================================================
# PART TWELVE: COMPLETE RAG FLOW
# ===========================================================

query = "How many vacation days do I get?"

# Step 1: Retrieve relevant documents
results = search(query, top_k=3)

# Step 2: Extract context
context = "\n".join(
    result.payload["text"]
    for result in results
)

# Step 3: Generate answer using LLM
if context.strip():

    answer = ask_llm(query, context)

else:

    answer = "I don't have enough information to answer this question."

# Step 4: Display final answer
print("\n" + "=" * 50)
print("ANSWER FROM RAG SYSTEM")
print("=" * 50)

print(answer)
