
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from rag_engine import cargar_recursos, responder
import logging

app = FastAPI()

logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

# Cargar los recursos una sola vez
indice, chunks, model = cargar_recursos()


class Consulta(BaseModel):
    pregunta: str = Field(min_length=1, max_length=1000)

    @field_validator("pregunta")
    @classmethod
    def validar_pregunta(cls, valor):
        if not valor.strip():
            raise ValueError("La pregunta no puede estar vacía.")
        return valor


@app.post("/preguntar")
def preguntar(consulta: Consulta):
    try:
        respuesta = responder(
            consulta.pregunta,
            indice,
            chunks,
            model
        )

        return {
            "pregunta": consulta.pregunta,
            "respuesta": respuesta
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        logger.exception("Error al procesar la consulta RAG")

        raise HTTPException(
            status_code=500,
            detail="Error interno al procesar la consulta."
        )
