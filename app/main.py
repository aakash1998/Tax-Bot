import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import create_router

# configure logging
# in production this goes to Azure Monitor
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    app = FastAPI(
        title="BPM Client Intelligence Bot",
        description=(
            "AI-powered document assistant for BPM LLP tax advisors. "
            "Upload client documents and ask questions in natural language."
        ),
        version="1.0.0"
    )

    # CORS middleware
    # allows Copilot Studio and other frontends to call this API
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # include routes
    router = create_router()
    app.include_router(router, prefix="/api/v1")

    @app.on_event("startup")
    async def startup():
        logger.info("BPM Client Bot starting up...")
        logger.info("All services connected.")

    return app


app = create_app()