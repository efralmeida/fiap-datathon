from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import joblib
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.llm import (
    LlmIncompleteResponseError,
    LlmNotConfiguredError,
    LlmTimeoutError,
    build_llm_from_env,
)
from app.privacy import mask_personal_data
from app.rag_service import RagService
from rag.retrieval import FaissRetriever


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "tfidf_logistic_regression.joblib"
DOCUMENTS_DIR = ROOT / "documents" / "manuals"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Modelo não encontrado em {MODEL_PATH}. "
            "Execute python training/train_baseline.py antes de iniciar a API."
        )
    app.state.model = joblib.load(MODEL_PATH)
    app.state.retriever = FaissRetriever.from_pdf_directory(DOCUMENTS_DIR)
    app.state.llm_complete = build_llm_from_env()
    yield


app = FastAPI(title="Plataforma de Suporte Híbrido", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    ticket_messages = {
        "missing": "Campo obrigatório ausente.",
        "string_type": "O valor deve ser um texto.",
        "string_too_short": "O texto do chamado não pode estar vazio.",
        "string_too_long": "O texto do chamado deve ter no máximo 1000 caracteres.",
        "value_error": "O texto do chamado não pode estar vazio.",
        "json_invalid": "O corpo da requisição deve conter JSON válido.",
        "model_attributes_type": "O corpo da requisição deve ser um objeto JSON.",
    }
    question_messages = {
        **ticket_messages,
        "string_too_short": "A pergunta não pode estar vazia.",
        "string_too_long": "A pergunta deve ter no máximo 1000 caracteres.",
        "value_error": "A pergunta não pode estar vazia.",
    }
    return JSONResponse(
        status_code=422,
        content={
            "detail": [
                {
                    "type": error["type"],
                    "loc": error["loc"],
                    "msg": (
                        question_messages
                        if error["loc"] and error["loc"][-1] == "question"
                        else ticket_messages
                    ).get(error["type"], "Valor inválido."),
                }
                for error in exc.errors()
            ]
        },
    )


class PredictionRequest(BaseModel):
    ticket: str = Field(strict=True, min_length=1, max_length=1000)

    @field_validator("ticket")
    @classmethod
    def validate_ticket(cls, ticket: str) -> str:
        ticket = ticket.strip()
        if not ticket:
            raise ValueError("O texto do chamado não pode estar vazio.")
        return ticket


class PredictionResponse(BaseModel):
    category: str
    confidence: float = Field(ge=0, le=1)


class ChatRequest(BaseModel):
    question: str = Field(strict=True, min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("A pergunta não pode estar vazia.")
        return question


class SourceResponse(BaseModel):
    document: str
    page: int = Field(ge=1)


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    blocked: bool
    category: str
    confidence: float = Field(ge=0, le=1)


def _classify(model, text: str) -> tuple[str, float]:
    probabilities = model.predict_proba([text])[0]
    index = int(probabilities.argmax())
    return str(model.classes_[index]), float(probabilities[index])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    category, confidence = _classify(request.app.state.model, payload.ticket)
    return PredictionResponse(category=category, confidence=confidence)


@app.exception_handler(LlmNotConfiguredError)
async def llm_not_configured_handler(
    _request: Request, _exc: LlmNotConfiguredError
) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                "O provedor de LLM não está configurado. "
                "Defina GEMINI_API_KEY ou OPENAI_API_KEY antes de consultar os manuais."
            )
        },
    )


@app.exception_handler(LlmTimeoutError)
async def llm_timeout_handler(_request: Request, _exc: LlmTimeoutError) -> JSONResponse:
    return JSONResponse(
        status_code=504,
        content={"detail": "O provedor de LLM excedeu o tempo limite. Tente novamente."},
    )


@app.exception_handler(LlmIncompleteResponseError)
async def llm_incomplete_handler(
    _request: Request, _exc: LlmIncompleteResponseError
) -> JSONResponse:
    return JSONResponse(
        status_code=502,
        content={"detail": "O provedor de LLM retornou uma resposta incompleta. Tente novamente."},
    )


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    minimized = mask_personal_data(payload.question)
    category, confidence = _classify(request.app.state.model, minimized)
    result = RagService(
        request.app.state.retriever,
        request.app.state.llm_complete,
    ).answer(minimized, category, confidence)
    return ChatResponse(
        answer=result.answer,
        sources=[
            SourceResponse(document=source.document, page=source.page)
            for source in result.sources
        ],
        blocked=result.blocked,
        category=result.category,
        confidence=result.confidence,
    )
