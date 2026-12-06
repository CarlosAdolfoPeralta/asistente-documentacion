
import requests
import streamlit as st
import os

API_URL = os.getenv(
    "API_URL",
    "http://localhost:8000/preguntar"
)

st.set_page_config(
    page_title="Asistente de documentación",
    page_icon="📚",
    layout="centered"
)

st.title("Asistente de documentación")
st.caption("Consultá información contenida en tus documentos PDF.")

pregunta = st.text_area(
    "¿Qué querés consultar?",
    placeholder="Escribí tu pregunta...",
    height=120
)

if st.button("Consultar", type="primary"):

    if not pregunta.strip():
        st.warning("Ingresá una pregunta.")
    else:
        with st.spinner("Buscando información..."):

            try:
                respuesta_api = requests.post(
                    API_URL,
                    json={"pregunta": pregunta},
                    timeout=180
                )

                respuesta_api.raise_for_status()

                resultado = respuesta_api.json()

                st.subheader("Respuesta")
                st.markdown(resultado["respuesta"])

            except requests.exceptions.ConnectionError:
                st.error(
                    "No se pudo conectar con el backend."
                )

            except requests.exceptions.Timeout:
                st.error(
                    "La consulta tardó demasiado."
                )

            except requests.exceptions.HTTPError:
                st.error(
                    "El backend devolvió un error."
                )

            except Exception as error:
                st.error(f"Error inesperado: {error}")
