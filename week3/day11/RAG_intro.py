import os
import time
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field

load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai bhai")

client=Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"


#step 1 - knowledge base

knowledge_base = {
    "vanshaj" : "vanshaj singh is an indian IRL streamer",
    "net worth" : "net worth of vansahj is 20 lakhs",
    "age" : "age of vanshaj is 24"
}

#step 2 -retrieval
def retrieve_info(question):
    question = question.lower()

    if "age" in question:
        return knowledge_base["age"]
    elif "net worth" in question:
        return knowledge_base["net worth"]
    elif "vanshaj" in question:
        return knowledge_base["vanshaj"]
    else:
        return None



def ask_llm(question):
    context = retrieve_info(question)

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

    messages = [message, sys_message]
    response = client.chat.completions.create(model = model, messages = messages)
    ans = response.choices[0].message.content
    return ans

question = "do you know vanshaj singh's net worth"


print(ask_llm(question))