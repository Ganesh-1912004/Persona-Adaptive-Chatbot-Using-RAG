# 📂 persona_adaptive_chatbot/
# └── 📁 backend/
#     └── 📄 rag_handler.py

from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from groq import Groq
import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

def setup_vector_store(file_path: str):
    """Loads a text file, splits it, creates embeddings using Hugging Face, and sets up a FAISS vector store."""
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)

    # Use a popular free model from Hugging Face
    model_name = "all-MiniLM-L6-v2"
    embedder = SentenceTransformer(model_name)
    def embedding_fn(texts):
        return embedder.encode(texts).tolist()

    vectorstore = FAISS.from_texts(texts=chunks, embedding=embedding_fn)
    return vectorstore.as_retriever()

def create_persona_aware_prompt(persona: dict) -> PromptTemplate:
    """Creates a dynamic prompt template based on the user's persona."""
    
    # Determine the tone based on persona
    sentiment = persona['emotional_state']['current_sentiment']
    style = persona['communication_style']

    tone_instruction = "Your tone should be helpful and neutral."
    if sentiment == 'positive':
        tone_instruction = "Your tone should be upbeat and encouraging."
    elif sentiment == 'negative':
        tone_instruction = "Your tone should be calm, empathetic, and reassuring."

    # Determine the response length
    length_instruction = "Provide a comprehensive answer."
    if style == 'brief':
        length_instruction = "Keep your answer concise and to the point."
    elif style == 'detailed':
        length_instruction = "Provide a detailed, in-depth answer, explaining the concepts clearly."

    # Get top topics to prime the context
    top_topics = sorted(persona["contextual_preferences"]["topic_interests"].items(), key=lambda item: item[1], reverse=True)
    topic_hint = ""
    if top_topics:
        topic_hint = f"The user is often interested in topics like {', '.join([t[0] for t in top_topics[:3]])}."

    template_string = f"""
You are a persona-adaptive AI assistant. Your goal is to answer the user's question accurately based on the provided context, while adapting your communication style to the user's current persona.

**User Persona Analysis:**
- **Current Emotion:** {sentiment.capitalize()}
- **Preferred Style:** {style.capitalize()}
- {topic_hint}

**Your Instructions:**
- {tone_instruction}
- {length_instruction}
- Answer the question based ONLY on the following context.
- If the context doesn't contain the answer, say "I'm sorry, I don't have enough information to answer that."

**Context:**
{{context}}

**Chat History:**
{{chat_history}}

**User's Question:**
{{question}}

**Your Answer:**
"""
    return PromptTemplate(template=template_string, input_variables=["context", "question", "chat_history"])


def setup_rag_chain(file_path: str):
    """Initializes the entire RAG chain with a static retriever and Groq LLM."""
    retriever = setup_vector_store(file_path)
    groq_api_key = os.getenv("GROQ_API_KEY")
    groq_client = Groq(api_key=groq_api_key)
    # You can change model_name to any supported by Groq (e.g., "llama3-8b-8192")
    model_name = "llama3-8b-8192"
    def llm(prompt):
        response = groq_client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    return {"retriever": retriever, "llm": llm}


def get_rag_response(rag_chain: dict, question: str, chat_history: list, persona: dict) -> str:
    """
    Gets a response from the RAG chain using the dynamic, persona-aware prompt.
    """
    retriever = rag_chain['retriever']
    llm = rag_chain['llm']

    # Create the persona-aware prompt for this specific interaction
    prompt_template = create_persona_aware_prompt(persona)

    # Retrieve context
    context = retriever.get_relevant_documents(question)
    context_str = "\n".join([doc.page_content for doc in context])

    # Format the prompt
    prompt = prompt_template.format(
        context=context_str,
        question=question,
        chat_history="\n".join(chat_history)
    )

    # Get response from Groq LLM
    response = llm(prompt)
    return response
