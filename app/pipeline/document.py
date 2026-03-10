import logging
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.config import (
    AZURE_DOC_INTELLIGENCE_ENDPOINT,
    AZURE_DOC_INTELLIGENCE_KEY,
    MAX_CHUNK_SIZE,
    CHUNK_OVERLAP
)

logger = logging.getLogger(__name__)


def get_doc_intelligence_client():
    return DocumentIntelligenceClient(
        endpoint=AZURE_DOC_INTELLIGENCE_ENDPOINT,
        credential=AzureKeyCredential(AZURE_DOC_INTELLIGENCE_KEY),
        api_version="2024-02-29-preview"
    )


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts text from PDF using Azure Document Intelligence.
    Works on:
    - Digital PDFs
    - Scanned documents
    - Photographed documents
    - Documents with tables and forms
    """
    try:
        client = get_doc_intelligence_client()

        # open the file and send to Azure Document Intelligence
        with open(pdf_path, "rb") as pdf_file:
            poller = client.begin_analyze_document(
                model_id="prebuilt-layout",
                body=pdf_file,
                content_type="application/octet-stream"
            )

        # wait for analysis to complete
        result = poller.result()

        # extract all text from all pages
        extracted_text = ""
        for page in result.pages:
            for line in page.lines:
                extracted_text += line.content + "\n"

        if not extracted_text.strip():
            raise ValueError(
                "No text extracted from document. "
                "Please check the file is not empty or corrupted."
            )

        logger.info(
            f"Successfully extracted {len(extracted_text)} "
            f"characters from {len(result.pages)} pages."
        )

        return extracted_text

    except Exception as e:
        logger.error(f"Document extraction failed: {str(e)}")
        raise


def extract_key_value_pairs(pdf_path: str) -> dict:
    """
    Extracts structured key-value pairs from tax forms.
    Example: Box 14 -> $84,000
    This is what makes tax document processing accurate —
    field names and values stay together.
    """
    try:
        client = get_doc_intelligence_client()

        with open(pdf_path, "rb") as pdf_file:
            poller = client.begin_analyze_document(
                model_id="prebuilt-layout",
                body=pdf_file,
                content_type="application/octet-stream"
            )

        result = poller.result()

        key_value_pairs = {}

        if result.key_value_pairs:
            for kv_pair in result.key_value_pairs:
                # only store pairs with high confidence
                # confidence below 0.7 means extraction was uncertain
                if (kv_pair.key and kv_pair.value
                        and kv_pair.confidence > 0.7):
                    key = kv_pair.key.content.strip()
                    value = kv_pair.value.content.strip()
                    key_value_pairs[key] = value

        logger.info(
            f"Extracted {len(key_value_pairs)} "
            f"key-value pairs from document."
        )

        return key_value_pairs

    except Exception as e:
        logger.error(f"Key-value extraction failed: {str(e)}")
        raise


def convert_kv_to_text(key_value_pairs: dict) -> str:
    """
    Converts key-value pairs to labeled sentences.
    Why: if we store 'Box 14' and '$84,000' separately,
    the vector loses the connection between them.
    Converting to 'Box 14 is $84,000' keeps them together
    in one vector — accurate retrieval guaranteed.
    """
    labeled_text = ""
    for key, value in key_value_pairs.items():
        labeled_text += f"{key} is {value}.\n"
    return labeled_text


def split_into_chunks(text: str, metadata: dict) -> list:
    """
    Splits text into chunks with metadata attached.
    metadata must contain:
    - client_id: which client this document belongs to
    - engagement_year: which tax year
    - document_type: T4, T2200, Invoice etc.

    Metadata travels with every chunk into Azure AI Search.
    This is what enables client isolation at query time.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAX_CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_text(text)

    chunks_with_metadata = []
    for i, chunk in enumerate(chunks):
        chunks_with_metadata.append({
            "content": chunk,
            "metadata": {
                **metadata,
                "chunk_index": i,
                "total_chunks": len(chunks)
            }
        })

    logger.info(
        f"Split into {len(chunks)} chunks "
        f"for client: {metadata.get('client_id')}"
    )

    return chunks_with_metadata


def process_document(pdf_path: str, metadata: dict) -> list:
    """
    Master function — runs the full pipeline:
    1. Extract text using Azure Document Intelligence
    2. Extract key-value pairs for structured fields
    3. Combine both into one text block
    4. Split into chunks with metadata

    This is the only function called from outside this file.
    Everything else is internal.
    """
    logger.info(f"Starting document processing for: {pdf_path}")

    # Step 1 — extract raw text
    raw_text = extract_text_from_pdf(pdf_path)

    # Step 2 — extract structured key-value pairs
    kv_pairs = extract_key_value_pairs(pdf_path)

    # Step 3 — convert kv pairs to labeled sentences
    kv_text = convert_kv_to_text(kv_pairs)

    # Step 4 — combine raw text + structured text
    # structured text goes first — it's more important
    combined_text = kv_text + "\n" + raw_text

    # Step 5 — split into chunks with metadata
    chunks = split_into_chunks(combined_text, metadata)

    logger.info(
        f"Document processing complete. "
        f"{len(chunks)} chunks ready for indexing."
    )

    return chunks