import logging
import uuid
from datetime import datetime
from azure.cosmos import CosmosClient
from langchain_openai import AzureChatOpenAI
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.prompts import PromptTemplate   
from app.core.config import (
    AZURE_OPENAI_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION,
    AZURE_COSMOS_ENDPOINT,
    AZURE_COSMOS_KEY,
    AZURE_COSMOS_DATABASE,
    AZURE_COSMOS_CONTAINER,
    MAX_MEMORY_TURNS
)
from app.chatbot.prompts import SYSTEM_PROMPT
from app.pipeline.indexer import get_retriever

logger = logging.getLogger(__name__)


# ── Cosmos DB ──────────────────────────────────────────────

def get_cosmos_client():
    """
    Returns Cosmos DB client.
    Used for storing and retrieving conversation history.
    """
    return CosmosClient(
        url=AZURE_COSMOS_ENDPOINT,
        credential=AZURE_COSMOS_KEY
    )


def save_session(session_id: str, client_id: str,
                 messages: list) -> None:
    """
    Saves conversation history to Cosmos DB.

    Why Cosmos DB and not in-memory:
    - In-memory dies when app restarts
    - Advisor comes back next day — history is gone
    - Cosmos DB persists forever until explicitly deleted

    Document structure stored:
    {
        id: session_id,
        session_id: session_id,
        client_id: client_id,
        messages: [...],
        updated_at: timestamp
    }
    """
    try:
        client = get_cosmos_client()
        database = client.get_database_client(AZURE_COSMOS_DATABASE)
        container = database.get_container_client(
            AZURE_COSMOS_CONTAINER
        )

        session_doc = {
            "id": session_id,
            "session_id": session_id,
            "client_id": client_id,
            "messages": messages,
            "updated_at": datetime.utcnow().isoformat()
        }

        # upsert = update if exists, insert if not
        # this means same session_id always overwrites
        # no duplicate sessions
        container.upsert_item(session_doc)
        logger.info(f"Session saved: {session_id}")

    except Exception as e:
        logger.error(f"Failed to save session: {str(e)}")
        raise


def load_session(session_id: str) -> list:
    """
    Loads conversation history from Cosmos DB.
    Returns empty list if session not found —
    this means it's a new conversation.
    """
    try:
        client = get_cosmos_client()
        database = client.get_database_client(AZURE_COSMOS_DATABASE)
        container = database.get_container_client(
            AZURE_COSMOS_CONTAINER
        )

        # read item by session_id
        session_doc = container.read_item(
            item=session_id,
            partition_key=session_id
        )

        messages = session_doc.get("messages", [])
        logger.info(
            f"Loaded session {session_id} "
            f"with {len(messages)} messages."
        )
        return messages

    except Exception:
        # session not found — new conversation
        logger.info(f"No existing session found: {session_id}")
        return []


# ── LLM ───────────────────────────────────────────────────

def get_llm():
    """
    Returns GPT-4o-mini as the chat model.
    temperature=0: no creativity, just facts.
    Critical for tax — wrong numbers = compliance risk.
    """
    return AzureChatOpenAI(
        azure_deployment=AZURE_OPENAI_DEPLOYMENT,
        api_version=AZURE_OPENAI_API_VERSION,
        api_key=AZURE_OPENAI_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        temperature=0
    )


# ── Chain ─────────────────────────────────────────────────

def get_chain(client_id: str, session_id: str):
    """
    Builds and returns the full RAG chain.

    Takes client_id and session_id — both mandatory.

    client_id: scopes retrieval to this client only
    session_id: loads correct conversation history

    Why both are mandatory:
    - Without client_id: data isolation breaks
    - Without session_id: conversation history is lost
    """

    # Step 1 — load existing conversation from Cosmos DB
    existing_messages = load_session(session_id)

    # Step 2 — set up memory with existing history
    memory = ConversationBufferWindowMemory(
        k=MAX_MEMORY_TURNS,
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    # reload past messages into memory
    # so advisor continues from where they left off
    for msg in existing_messages:
        if msg["role"] == "user":
            memory.chat_memory.add_user_message(msg["content"])
        elif msg["role"] == "assistant":
            memory.chat_memory.add_ai_message(msg["content"])

    # Step 3 — set up prompt template
    qa_prompt = PromptTemplate(
        template=SYSTEM_PROMPT,
        input_variables=["context", "chat_history", "question"]
    )

    # Step 4 — build chain
    chain = ConversationalRetrievalChain.from_llm(
        llm=get_llm(),
        retriever=get_retriever(client_id),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": qa_prompt},
        verbose=False
    )

    return chain


# ── Ask Question ──────────────────────────────────────────

def ask_question(client_id: str, session_id: str,
                 question: str) -> dict:
    """
    Main function called from API layer.

    Flow:
    1. Build chain with client scope + session history
    2. Ask question
    3. Extract answer and sources
    4. Save updated conversation to Cosmos DB
    5. Return answer + sources

    Returns:
    {
        answer: str,
        sources: list of source chunks,
        session_id: str
    }
    """
    try:
        # Step 1 — get chain
        chain = get_chain(client_id, session_id)

        # Step 2 — ask question
        result = chain({"question": question})
        answer = result["answer"]

        # Step 3 — extract source citations
        sources = []
        for doc in result["source_documents"]:
            sources.append({
                "content": doc.page_content[:200] + "...",
                "metadata": doc.metadata
            })

        # Step 4 — save updated conversation to Cosmos DB
        # get all messages from memory
        messages = []
        for msg in chain.memory.chat_memory.messages:
            role = "user" if msg.type == "human" else "assistant"
            messages.append({
                "role": role,
                "content": msg.content
            })

        save_session(session_id, client_id, messages)

        logger.info(
            f"Question answered for client: {client_id}, "
            f"session: {session_id}"
        )

        return {
            "answer": answer,
            "sources": sources,
            "session_id": session_id
        }

    except Exception as e:
        logger.error(f"Failed to answer question: {str(e)}")
        raise


def create_session_id() -> str:
    """
    Generates a unique session ID.
    Called when advisor starts a new conversation.
    UUID ensures no two sessions ever have the same ID.
    """
    return str(uuid.uuid4())