import os
import json
import gradio as gr
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

# Load and build vectorstore
with open("shl_catalog.json", "r", encoding="utf-8") as f:
    data = json.load(f)

docs = []
for item in data:
    text = f"""
    Assessment Name: {item.get('name', '')}
    Description: {item.get('description', '')}
    Job Levels: {', '.join(item.get('job_levels', []))}
    Categories: {', '.join(item.get('keys', []))}
    """
    doc = Document(
        page_content=text,
        metadata={
            "id": item.get("entity_id"),
            "name": item.get("name"),
            "link": item.get("link"),
            "adaptive": item.get("adaptive")
        }
    )
    docs.append(doc)

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

llm = ChatGroq(
    api_key=os.environ.get("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",
    temperature=0
)

def chat(user_message, history):
    try:
        results = retriever.invoke(user_message)
        context = "\n\n".join([r.page_content[:500] for r in results])
        prompt = f"""You are an SHL assessment recommendation assistant.
Use the context below to answer the user's question.
Be specific and mention assessment names.
If you don't know, say so honestly.

Context:
{context}

Question:
{user_message}
"""
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        return f"❌ Error: {str(e)}"

demo = gr.ChatInterface(
    fn=chat,
    title="🧠 SHL Assessment Recommender",
    description="Ask me anything about SHL assessments — for hiring, leadership, job levels, and more.",
    examples=[
        "What assessments are best for leadership hiring?",
        "Which tests are suitable for graduate recruitment?",
        "Recommend assessments for sales roles",
        "What cognitive ability tests does SHL offer?",
    ],
    type="messages",
    theme=gr.themes.Soft()
)

demo.launch(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))




