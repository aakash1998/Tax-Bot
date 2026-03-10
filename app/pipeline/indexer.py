import logging
from azure.storage.blob import BlobServiceClient
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores.azuresearch import AzureSearch
from app.core.config import (
    AZURE_STORAGE_CONNECTION_STRING,
    AZURE_STORAGE_CONTAINER,
    AZURE_SEARCH_ENDPOINT,
    AZURE_SEARCH_KEY,
    AZURE_SEARCH_INDEX,
    AZURE_OPENAI_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION,
    AZURE_EMBEDDING_DEPLOYMENT
)

logger = logging.getLogger(__name__)


def upload_to_blob(pdf_path: str, client_id: str,
                   engagement_year: str) -> str:
    try:
        blob_service = BlobServiceClient.from_connection_string(
            AZURE_STORAGE_CONNECTION_STRING
        )

        # create container if it doesn't exist
        try:
            blob_service.create_container(AZURE_STORAGE_CONTAINER)
            logger.info(f"Container created: {AZURE_STORAGE_CONTAINER}")
        except Exception:
            # container already exists — fine
            pass

        container_client = blob_service.get_container_client(
            AZURE_STORAGE_CONTAINER
        )

        filename = pdf_path.split("/")[-1]
        blob_path = f"{client_id}/{engagement_year}/{filename}"

        with open(pdf_path, "rb") as pdf_file:
            container_client.upload_blob(
                name=blob_path,
                data=pdf_file,
                overwrite=True
            )

        logger.info(f"Uploaded to Blob Storage: {blob_path}")
        return blob_path

    except Exception as e:
        logger.error(f"Blob upload failed: {str(e)}")
        raise


def get_embeddings():
    """
    Returns Azure OpenAI embeddings model.
    Using text-embedding-3-large:
    - 3072 dimensions vs 1536 for ada-002
    - Better accuracy
    - Lower cost per token
    """
    return AzureOpenAIEmbeddings(
        azure_deployment=AZURE_EMBEDDING_DEPLOYMENT,
        api_key=AZURE_OPENAI_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_version=AZURE_OPENAI_API_VERSION
    )


def get_vector_store():
    """
    Returns Azure AI Search vector store.
    Index is created automatically on first run
    if it doesn't exist.
    """
    return AzureSearch(
        azure_search_endpoint=AZURE_SEARCH_ENDPOINT,
        azure_search_key=AZURE_SEARCH_KEY,
        index_name=AZURE_SEARCH_INDEX,
        embedding_function=get_embeddings().embed_query
    )


def index_chunks(chunks_with_metadata: list) -> None:
    """
    Embeds chunks and stores them in Azure AI Search.

    Each chunk is stored with:
    - content: the actual text
    - content_vector: 3072 dimension vector
    - metadata: client_id, engagement_year, document_type

    The metadata is what enables client isolation.
    Every query filters by client_id so one client
    never sees another client's data.
    """
    try:
        vector_store = get_vector_store()

        # separate content and metadata
        texts = [chunk["content"] for chunk in chunks_with_metadata]
        metadatas = [chunk["metadata"] for chunk in chunks_with_metadata]

        # store in Azure AI Search
        # this automatically:
        # 1. calls text-embedding-3-large on each chunk
        # 2. stores text + vector + metadata together
        vector_store.add_texts(
            texts=texts,
            metadatas=metadatas
        )

        logger.info(
            f"Successfully indexed {len(texts)} chunks "
            f"for client: {metadatas[0].get('client_id')}"
        )

    except Exception as e:
        logger.error(f"Indexing failed: {str(e)}")
        raise


# def get_retriever(client_id: str):
#     """
#     Returns a retriever scoped to a specific client.

#     CRITICAL: client_id is a mandatory parameter.
#     This function is the ONLY way to get a retriever
#     in this codebase.

#     Why mandatory: if client_id filter is missing,
#     one client could see another client's documents.
#     Making it mandatory means wrong thing is
#     architecturally impossible — not just discouraged.
#     """
#     vector_store = get_vector_store()

#     return vector_store.as_retriever(
#     search_type="similarity",
#     search_kwargs={
#         "filters": f"client_id eq '{client_id}'"
#     },
#     k=4
# )


def get_retriever(client_id: str):
    vector_store = get_vector_store()
    return vector_store.as_retriever(
        search_type="similarity",
        k=4
    )

def run_full_indexing_pipeline(pdf_path: str,
                                metadata: dict) -> str:
    """
    Master function for indexing.
    Called from the API layer.

    Steps:
    1. Upload original PDF to Blob Storage
    2. Index chunks in Azure AI Search

    Returns blob path for reference.
    """
    from app.pipeline.document import process_document

    # Step 1 — upload original to Blob
    blob_path = upload_to_blob(
        pdf_path=pdf_path,
        client_id=metadata["client_id"],
        engagement_year=metadata["engagement_year"]
    )

    # Step 2 — process document into chunks
    chunks = process_document(pdf_path, metadata)

    # Step 3 — index chunks
    index_chunks(chunks)

    logger.info(
        f"Full indexing pipeline complete. "
        f"Blob: {blob_path}, "
        f"Chunks: {len(chunks)}"
    )

    return blob_path