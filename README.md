# 📊 Business Analytics Chatbot

A Retrieval-Augmented Generation (RAG) powered business analytics chatbot built with **Streamlit**, **LangGraph**, **LangChain**, **Ollama**, and **ChromaDB**.

The chatbot allows users to ask questions about business data such as sales, expenses, and market trends using natural language. It retrieves relevant records from a vector database and generates concise, human-readable reports and insights.

---

## ✨ Features

* 💬 Natural language business analytics
* 📈 Sales report generation
* 💰 Expense analysis
* 📊 Market trend summaries
* 🔍 Semantic search using ChromaDB
* 🤖 Local LLM powered by Ollama (Llama 3.2)
* 🌐 Interactive Streamlit chat interface

---

## 🛠️ Tech Stack

* Python
* Streamlit
* LangChain
* LangGraph
* Ollama (Llama 3.2)
* ChromaDB
* Sentence Transformers
* Pandas

---

## 📂 Project Structure

```text
Business-Analytics-Chatbot/
│
├── data/                    # Business datasets (.txt files)
├── business_database/       # ChromaDB persistent storage
├── app.py                   # Streamlit frontend
├── business_chatbot.py      # RAG pipeline and chatbot logic
├── requirements.txt
└── README.md
```

---

## 📋 Dataset Format

Place all business datasets inside the `data/` folder.

Each file should be a **tab-separated (.txt)** file.

Example:

```text
Date    Department    Sales    Expenses
2026-01-01    Marketing    125000    54000
2026-01-02    Sales        198000    72000
```

Each row is converted into a document and stored in ChromaDB for semantic retrieval.

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/business-analytics-chatbot.git

cd business-analytics-chatbot
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate it

Windows

```bash
.venv\Scripts\activate
```

Linux/Mac

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🤖 Install Ollama

Download and install Ollama from

https://ollama.com/

Pull the required model

```bash
ollama pull llama3.2
```

Make sure the Ollama server is running before starting the application.

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

On the first launch the application:

1. Loads all datasets from the `data/` folder.
2. Converts each row into embeddings.
3. Stores them in ChromaDB.
4. Starts the chatbot interface.

Subsequent launches reuse the stored vector database.

---

## 💬 Example Questions

* Show this week's sales report.
* What were the marketing expenses this month?
* Compare sales between January and February.
* Which department spent the most money?
* Show recent market price trends.
* Summarize company performance.

---

## 🧠 How It Works

1. User enters a question in the Streamlit interface.
2. LangGraph manages the conversation workflow.
3. The LLM decides whether additional information is needed.
4. If required, the `retrieve` tool performs semantic search in ChromaDB.
5. Relevant business records are passed back to the LLM.
6. The model generates a natural-language answer with insights and summaries.

---

## 📦 Main Components

### Streamlit

Provides the interactive chat interface and maintains conversation history.

### ChromaDB

Stores vector embeddings of business records for semantic retrieval.

### Sentence Transformers

Generates embeddings using:

```
all-MiniLM-L6-v2
```

### Ollama + Llama 3.2

Runs the language model locally for privacy and low-cost inference.

### LangGraph

Coordinates the interaction between the LLM and retrieval tool.

---

## 🚀 Future Improvements

* Data visualization with charts and graphs
* CSV and Excel upload support
* Dashboard for KPIs
* PDF report generation
* Multi-user authentication
* Conversation memory persistence
* Advanced analytics and forecasting

---

## License

This project is open-source and available under the MIT License.
