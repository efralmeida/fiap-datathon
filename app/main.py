from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import joblib
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "tfidf_logistic_regression.joblib"
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Modelo não encontrado em {MODEL_PATH}. "
            "Execute python training/train_baseline.py antes de iniciar a API."
        )
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="API de Triagem de Chamados", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    messages = {
        "missing": "Campo obrigatório ausente.",
        "string_type": "O valor deve ser um texto.",
        "string_too_short": "O texto do chamado não pode estar vazio.",
        "string_too_long": "O texto do chamado deve ter no máximo 1000 caracteres.",
        "value_error": "O texto do chamado não pode estar vazio.",
        "json_invalid": "O corpo da requisição deve conter JSON válido.",
        "model_attributes_type": "O corpo da requisição deve ser um objeto JSON.",
    }
    return JSONResponse(
        status_code=422,
        content={
            "detail": [
                {
                    "type": error["type"],
                    "loc": error["loc"],
                    "msg": messages.get(error["type"], "Valor inválido."),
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


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    model = request.app.state.model
    probabilities = model.predict_proba([payload.ticket])[0]
    index = int(probabilities.argmax())
    return PredictionResponse(
        category=str(model.classes_[index]),
        confidence=float(probabilities[index]),
    )
