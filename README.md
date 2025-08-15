
# **Persona-Adaptive Chatbot Using RAG**

## 📌 Overview

This project is an **AI-powered chatbot** that:

* Adapts its responses based on the **user’s persona** (mood, preferences, communication style).
* Uses **RAG** (Retrieval-Augmented Generation) to provide contextually accurate and relevant answers from a knowledge base.
* Includes **behavioral analysis** to detect tone, sentiment, and personality traits from user input.

Think of it as a chatbot that *actually remembers* how you talk and tailors its personality accordingly.

---

## ⚙️ Project Structure

```
Persona-Adaptive-Chatbot-Using-RAG/
│
├── backend/
│   ├── behavioral_analyzer.py   # Detects mood, sentiment, and personality from user text
│   ├── persona_engine.py        # Builds and updates the user's persona over time
│   ├── rag_handler.py           # Handles Retrieval-Augmented Generation (knowledge search + AI response)
│
├── data/
│   ├── knowledge_base.txt       # Knowledge base used by the chatbot for RAG
│
├── personas/                    # Stores persona profiles (JSON or similar format)
│
├── .env                         # Environment variables (e.g., GROQ API key)
└── requirements.txt             # Python dependencies
```

---

## 🧠 How It Works

### 1. **Behavioral Analysis** (`behavioral_analyzer.py`)

* Uses **TextBlob** (and NLTK) to:

  * Detect sentiment (positive, negative, neutral)
  * Extract keywords
  * Identify tone from the user’s text
* Example:

  ```
  Input: "I'm feeling really stressed about my exams."
  Output: Sentiment: Negative | Keywords: ['stressed', 'exams']
  ```

---

### 2. **Persona Engine** (`persona_engine.py`)

* Maintains a **dynamic profile** of the user’s:

  * Emotional patterns
  * Speaking style
  * Preferences
* This persona is updated after every conversation and stored for long-term adaptation.

---

### 3. **RAG Handler** (`rag_handler.py`)

* Uses **Retrieval-Augmented Generation**:

  * **Retrieve**: Searches `knowledge_base.txt` for relevant info.
  * **Augment**: Adds retrieved context to the chatbot prompt.
  * **Generate**: Sends the prompt to the **GROQ API** (LLM) for a smart, context-aware response.

---

## 🚀 Getting Started

### **1. Clone the Repository**

```bash
git clone https://github.com/yourusername/Persona-Adaptive-Chatbot-Using-RAG.git
cd Persona-Adaptive-Chatbot-Using-RAG
```

### **2. Install Dependencies**

```bash
pip install -r requirements.txt
```

### **3. Set Up Environment Variables**

Create a `.env` file in the project root:

```
GROQ_API_KEY="your_groq_api_key_here"
```

You can get a GROQ API key from [https://console.groq.com/keys](https://console.groq.com/keys).

---

### **4. Download Required NLTK/TextBlob Data**

```bash
python -m textblob.download_corpora
```

---

### **5. Run the Chatbot**

```bash
python app.py
```

---

## 🛠️ Example Workflow

1. User says:
   *"I’m feeling optimistic about my startup idea."*
2. `behavioral_analyzer.py` detects:

   * Sentiment: **Positive**
   * Keywords: \["optimistic", "startup"]
3. `persona_engine.py` updates persona:

   * Confidence score ↑
   * Interest: "business/entrepreneurship"
4. `rag_handler.py` retrieves related info from `knowledge_base.txt` and generates a context-rich AI response.

---

## 📂 Knowledge Base

* Stored in `data/knowledge_base.txt`
* You can edit this file to add more topics the chatbot can answer about.
* Example format:

  ```
  Topic: Machine Learning
  Content: Machine learning is a field of AI that focuses on algorithms that learn from data.
  ```

---

