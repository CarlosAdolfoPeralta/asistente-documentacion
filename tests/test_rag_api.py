
import importlib
import sys
import types

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api(monkeypatch):
    modulo_falso = types.ModuleType("rag_engine")

    modulo_falso.cargar_recursos = lambda: (
        "indice_falso",
        [],
        "modelo_falso",
    )

    modulo_falso.responder = lambda pregunta, indice, chunks, model: (
        "Respuesta simulada"
    )

    monkeypatch.setitem(sys.modules, "rag_engine", modulo_falso)

    sys.modules.pop("rag_api", None)

    import rag_api
    importlib.reload(rag_api)

    yield rag_api

    sys.modules.pop("rag_api", None)


def test_endpoint_responde_correctamente(api):
    cliente = TestClient(api.app)

    respuesta = cliente.post(
        "/preguntar",
        json={"pregunta": "¿Qué es la física?"},
    )

    assert respuesta.status_code == 200
    assert respuesta.json()["respuesta"] == "Respuesta simulada"


def test_endpoint_rechaza_pregunta_vacia(api):
    cliente = TestClient(api.app)

    respuesta = cliente.post(
        "/preguntar",
        json={"pregunta": ""},
    )

    assert respuesta.status_code == 422


def test_endpoint_rechaza_pregunta_con_espacios(api):
    cliente = TestClient(api.app)

    respuesta = cliente.post(
        "/preguntar",
        json={"pregunta": "   "},
    )

    assert respuesta.status_code == 422


def test_endpoint_rechaza_pregunta_demasiado_larga(api):
    cliente = TestClient(api.app)

    respuesta = cliente.post(
        "/preguntar",
        json={"pregunta": "a" * 1001},
    )

    assert respuesta.status_code == 422


def test_endpoint_maneja_error_interno(api, monkeypatch):
    def responder_con_error(*args):
        raise RuntimeError("Error simulado")

    monkeypatch.setattr(
        api,
        "responder",
        responder_con_error,
    )

    cliente = TestClient(api.app)

    respuesta = cliente.post(
        "/preguntar",
        json={"pregunta": "Consulta válida"},
    )

    assert respuesta.status_code == 500
    assert respuesta.json()["detail"] == (
        "Error interno al procesar la consulta."
    )
