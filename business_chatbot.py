import os
import sys
import re
import pandas as pd
import strip_markdown
from typing import Annotated, Sequence, TypedDict, List, Dict, Any

import chromadb
from chromadb.utils import embedding_functions
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

# === CONFIG ===
db_dir = "./business_database"
collection_name = "Business_Data_Vectorized"
embedding_model = "all-MiniLM-L6-v2"

# === DATA INGESTION ===
def load_text_files_from_data_folder(folder: str) -> List[Dict[str, Any]]:
    """Load all .txt files in the folder and return list of records (one per row)."""
    records = []
    for filename in os.listdir(folder):
        if filename.endswith(".txt"):
            filepath = os.path.join(folder, filename)
            try:
                df = pd.read_csv(filepath, sep="\t")
            except Exception as e:
                print(f"⚠️ Skipping {filename}, error reading: {e}")
                continue

            for i, row in df.iterrows():
                text = " | ".join([f"{col}: {row[col]}" for col in df.columns if col in row])
                records.append({
                    "id": f"{filename}-{i}",
                    "document": text,
                    "metadata": {
                        "source": filename,
                        "row_index": i,
                        "type": filename.replace("_data.txt", "")
                    }
                })
    return records


def vectorize_data():
    if not os.path.exists("./data"):
        print("❌ No data folder found. Please create './data' and add your text files.")
        sys.exit(1)

    print("📂 Loading data from ./data ...")
    records = load_text_files_from_data_folder("./data")

    if not records:
        print("❌ No documents found to insert.")
        sys.exit(1)

    ids = [r["id"] for r in records]
    documents = [r["document"] for r in records]
    metadatas = [r["metadata"] for r in records]

    print(f"✅ Inserting {len(documents)} rows into ChromaDB collection '{collection_name}'...")

    client = chromadb.PersistentClient(path=db_dir)
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)

    try:
        collection = client.get_collection(name=collection_name, embedding_function=embedding_func)
    except Exception:
        collection = client.create_collection(name=collection_name, embedding_function=embedding_func)

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print(f"🎉 Successfully added {len(documents)} rows to ChromaDB collection '{collection_name}'.")


# === RAG RETRIEVAL TOOL ===
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


@tool
def retrieve(search_query: str) -> str:
    """Retrieve relevant documents from ChromaDB based on a search query."""
    n_results = 7
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    client = chromadb.PersistentClient(path=db_dir)
    collection = client.get_collection(name=collection_name, embedding_function=embedding_func)

    results = collection.query(
        query_texts=search_query,
        n_results=n_results,
        include=["documents", "distances", "metadatas"]
    )

    context = ''
    for document_index in range(len(results['documents'][0])):  # type: ignore
        source = results["metadatas"][0][document_index]['source']  # type: ignore
        context = context + '\n' + results['documents'][0][document_index] + f'\nsource : {source}'  # type: ignore

    print('###########\n search query : ', search_query, '\ncontext:\n', context)
    return context


# === LLM + APP ===
tools = [retrieve]

llm = ChatOllama(
    model="llama3.2",
    temperature=0.07,
    num_predict=-1,
)

llm_with_tools = llm.bind_tools(tools)


def model_call(state: AgentState) -> AgentState:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def should_continue(state: AgentState):
    messages = state['messages']
    last_message = messages[-1]
    if not last_message.tool_calls:  # type: ignore
        return "end"
    else:
        return "continue"


class App:
    def __init__(self) -> None:
        self.graph = StateGraph(state_schema=AgentState)
        self.graph.add_node("Agent", model_call)

        self.tool_node = ToolNode(tools=tools)
        self.graph.add_node("tools", self.tool_node)

        self.graph.set_entry_point("Agent")

        self.graph.add_conditional_edges(
            "Agent",
            should_continue,
            {
                "continue": "tools",
                "end": END,
            }
        )

        self.graph.add_edge("tools", "Agent")
        self.app = self.graph.compile()

        self.system_prompt = SystemMessage(content="""You are a helpful business analytics assistant.
        You have access to company data such as sales, expenses, and market price trends.
        When asked, use the retrieve tool to fetch relevant rows and generate:
        - Weekly reports
        - Monthly reports
        - Team/department expenses
        - Market price trend analysis
        Do not mention tools, just answer naturally with summaries and insights.""")

        self.conversation_history = [self.system_prompt]

    def get_first_message(self):
        self.conversation_history.append(
            llm.invoke([SystemMessage("You are a business analytics assistant."), HumanMessage('Hi')])
        )  # type:ignore
        return self.conversation_history[-1].content

    def invoke_app(self, user_input):
        self.conversation_history.append(HumanMessage(content=user_input))  # type: ignore
        ai_msg = self.app.invoke({"messages": self.conversation_history})
        self.conversation_history = ai_msg['messages']
        return self.markdown_stripped_from_code(self.conversation_history[-1].content)

    def markdown_stripped_from_code(self, markdown):
        pattern = r"```(?:(\w+)\n)?(.*?)```"
        for m in re.finditer(pattern, markdown, re.DOTALL | re.MULTILINE):
            md = m.group()[3:-3]
            markdown = markdown.replace(md, '\n' + strip_markdown.strip_markdown(md) + '\n')
        return markdown
