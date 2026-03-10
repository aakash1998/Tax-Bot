import os
import uuid
import logging
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.chatbot.chain import ask_question, create_session_id
from app.pipeline.indexer import run_full_indexing_pipeline
from app.pipeline.document import extract_text_from_pdf
from app.chatbot.chain import get_llm
from app.chatbot.prompts import CLASSIFICATION_PROMPT, SUMMARY_PROMPT
from langchain_core.prompts import PromptTemplate

logger = logging.getLogger(__name__)


# ── Request Models ────────────────────────────────────────

class QuestionRequest(BaseModel):
    """
    What the API expects when advisor asks a question.
    All 3 fields are mandatory — no defaults.
    """
    client_id: str
    session_id: str
    question: str


class NewSessionRequest(BaseModel):
    """
    What the API expects when starting a new session.
    """
    client_id: str


# ── Router ────────────────────────────────────────────────

def create_router():
    from fastapi import APIRouter
    router = APIRouter()

    # ── Health Check ──────────────────────────────────────
    @router.get("/health")
    def health_check():
        """
        Simple endpoint to verify API is running.
        Used by Azure Container Apps to check app health.
        If this returns 200 — app is alive.
        If not — Azure restarts the container automatically.
        """
        return {"status": "healthy", "service": "BPM Client Bot"}

    # ── New Session ───────────────────────────────────────
    @router.post("/session/new")
    def new_session(request: NewSessionRequest):
        """
        Creates a new conversation session.
        Called when advisor opens a new chat.

        Returns a session_id the frontend stores
        and sends with every subsequent question.
        """
        session_id = create_session_id()
        logger.info(
            f"New session created: {session_id} "
            f"for client: {request.client_id}"
        )
        return {
            "session_id": session_id,
            "client_id": request.client_id,
            "message": "Session created. Ready for questions."
        }

    # ── Upload & Process Document ─────────────────────────
    @router.post("/document/upload")
    async def upload_document(
        file: UploadFile = File(...),
        client_id: str = "",
        engagement_year: str = "",
        document_type: str = ""
    ):
        """
        Uploads and indexes a client document.

        Steps:
        1. Save uploaded file temporarily
        2. Classify document to verify it's valid
        3. Generate summary
        4. Run full indexing pipeline
        5. Clean up temp file

        Why temp file:
        Azure Document Intelligence needs a file path.
        We save it temporarily, process it, then delete it.
        Original is stored permanently in Blob Storage.
        """
        # validate inputs
        if not client_id or not engagement_year:
            raise HTTPException(
                status_code=400,
                detail="client_id and engagement_year are required."
            )

        # save uploaded file temporarily
        temp_path = f"/tmp/{uuid.uuid4()}_{file.filename}"
        try:
            with open(temp_path, "wb") as temp_file:
                shutil.copyfileobj(file.file, temp_file)

            # Step 1 — classify document
            doc_type = classify_document(temp_path)
            if doc_type == "Unknown":
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Document not recognized as a valid "
                        "tax document. Please upload a T4, "
                        "T2200, Invoice, or similar document."
                    )
                )

            # Step 2 — generate summary
            summary = generate_summary(temp_path)

            # Step 3 — run indexing pipeline
            metadata = {
                "client_id": client_id,
                "engagement_year": engagement_year,
                "document_type": doc_type,
                "filename": file.filename
            }

            blob_path = run_full_indexing_pipeline(
                pdf_path=temp_path,
                metadata=metadata
            )

            return {
                "message": "Document processed successfully.",
                "document_type": doc_type,
                "summary": summary,
                "blob_path": blob_path,
                "client_id": client_id,
                "engagement_year": engagement_year
            }

        finally:
            # always delete temp file
            # even if something fails above
            if os.path.exists(temp_path):
                os.remove(temp_path)
                logger.info(f"Temp file deleted: {temp_path}")

    # ── Ask Question ──────────────────────────────────────
    @router.post("/chat/ask")
    def ask(request: QuestionRequest):
        """
        Main chat endpoint.
        Called every time advisor asks a question.

        Requires session_id — ensures conversation
        history is maintained correctly.
        """
        if not request.question.strip():
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty."
            )

        result = ask_question(
            client_id=request.client_id,
            session_id=request.session_id,
            question=request.question
        )

        return result

    return router


# ── Helper Functions ──────────────────────────────────────

def classify_document(pdf_path: str) -> str:
    """
    Classifies document type before indexing.
    Uses first 500 characters — enough to identify type.
    Returns one word: T4, T2200, Invoice etc.
    """
    try:
        text = extract_text_from_pdf(pdf_path)
        first_500 = text[:500]

        llm = get_llm()
        prompt = CLASSIFICATION_PROMPT.format(text=first_500)
        response = llm.invoke(prompt)
        doc_type = response.content.strip()

        logger.info(f"Document classified as: {doc_type}")
        return doc_type

    except Exception as e:
        logger.error(f"Classification failed: {str(e)}")
        return "Unknown"


def generate_summary(pdf_path: str) -> str:
    """
    Generates structured summary of document.
    Shown to advisor immediately after upload.
    Saves them from reading the full document.
    """
    try:
        text = extract_text_from_pdf(pdf_path)
        first_2000 = text[:2000]

        llm = get_llm()
        prompt = SUMMARY_PROMPT.format(text=first_2000)
        response = llm.invoke(prompt)

        return response.content

    except Exception as e:
        logger.error(f"Summary generation failed: {str(e)}")
        return "Summary could not be generated."