
import json

from rag_engine import (
    cargar_recursos,
    recuperar_chunks,
    generar_respuesta,
    evaluar_respuesta
)

# --------------------------------------------------
# Preguntas de evaluación
# Reemplazá estos ejemplos por preguntas concretas
# que puedan responderse usando tus PDFs.
# --------------------------------------------------

preguntas = [
    {
        "pregunta": "Que es el test de Mach 3?",
        "respuesta_esperada": "El test de Mach 3 es una prueba numérica utilizada para validar códigos hidrodinámicos. Esta prueba consiste en simular el flujo de un gas con número de Mach igual a 3 en un túnnel de viento que presenta una discontinuidad geométrica, representada por un escalón que modifica abruptamente la sección del conducto. Este test es ampliamente utilizado para validar códigos hidrodinámicos, similar al test de túnel de viento Mach 3 presentado en el trabajo de Stone y M. L. Norman, 1992, utilizando el software ZEUS-2D."
    },
    {
        "pregunta": "Las estrellas tienen campos magneticos?",
        "respuesta_esperada": "Sí, las estrellas tienen campos magnéticos. En la tesis de Carlos Peralta Tesis Doctoral comprimida.pdf, página 74, se menciona que en la Fig. 6.20 se distinguen claramente las líneas de campo provenientes del disco de acrecimiento de aquellas asociadas al campo magnético de la estrella. Esto indica que las estrellas tienen campos magnéticos."
    },
    {
        "pregunta": "Que describe la ecuacion de Grad Shafranov?",
        "respuesta_esperada": "La ecuación de Grad-Shafranov es un modelo simplificado en el que el plasma está en equilibrio libre de fuerzas. Es un modelo idealizado y no incorpora efectos como la inercia del plasma, la presión tórmica o los efectos gravitatorios. En este modelo, la evolución del plasma no se puede describir de manera directa y no se puede predecir la velocidad del jet. La principal limitación de este modelo es que es no lineal y bastante más compleja que la ecuación de Laplace. Además, requiere especificar una función Bφ(Ψ), que es la distribución de la componente toroidal del campo magnético en función de la función de flujo Ψ. Esto implica que se debe elegir la relación funcional entre estos parámetros, lo que puede introducir un cierto grado de arbitrariedad o dependencia de supuestos externos."
    },
    {
        "pregunta": "Existen los campos magnéticos semilla?",
        "respuesta_esperada": "Sí, existen campos magnéticos semilla. El documento menciona que la batería de Biermann puede ser el mecanismo conocido para generar estos campos magnéticos semilla. El mecanismo de Biermann indica que los campos magnéticos pueden desarrollarse espontáneamente en presencia de gradientes no paralelas de la presión electrónica pe y de la densidad electrónica ne."
    },
    {
        "pregunta": "Que es un jet?",
        "respuesta_esperada": "Un jet, en el contexto de astrofísica, se refiere a una fuente de alta energía que fluye a través de un disco de accretion o disco de acréscimo, especialmente en los sistemas de estrellas recién formadas. Estos jets son extensiones que salen de las regiones de la estrella donde se forma el disco de acréscimo y se dirigen en una dirección perpendicular al disco. Algunos jets son relativamente lentos, mientras que otros pueden alcanzar velocidades muy elevadas. Los jets pueden ser una característica de sistemas de estrellas recién formadas y de estrellas jóvenes, contribuyendo a la evolución de estos sistemas astronómicos."
    }
]


# --------------------------------------------------
# Evaluación
# --------------------------------------------------

def main():

    indice, chunks, model = cargar_recursos()

    resultados = []

    total_faithfulness = 0
    total_relevancy = 0
    total_comparacion = 0

    for numero, caso in enumerate(preguntas, start=1):

        consulta = caso["pregunta"]
        esperada = caso["respuesta_esperada"]

        print(f"\nEvaluando pregunta {numero}/{len(preguntas)}")
        print(consulta)

        # Recuperar documentos
        chunks_recuperados = recuperar_chunks(
            consulta,
            indice,
            chunks,
            model
        )

        # Generar respuesta
        respuesta = generar_respuesta(
            consulta,
            chunks_recuperados
        )

        # Construir contexto
        contexto = "\n\n".join(
            chunk["texto"]
            for chunk in chunks_recuperados
        )

        # Evaluación de faithfulness y relevancy
        metricas = evaluar_respuesta(
            consulta,
            contexto,
            respuesta
        )

        # Comparación con respuesta esperada
        prompt_comparacion = f"""
        Evaluá si la respuesta generada responde correctamente
        a la pregunta, comparándola con la respuesta esperada.

        No exijas coincidencia literal.
        Considerá equivalentes las respuestas que expresen
        correctamente la misma información.

        Asigná un puntaje de 1 a 5.

        Devolvé exclusivamente JSON:
        {{
            "correctness": 1,
            "justificacion": "..."
        }}

        Pregunta:
        {consulta}

        Respuesta esperada:
        {esperada}

        Respuesta generada:
        {respuesta}
        """

        import ollama

        cliente = ollama.Client()

        evaluacion_correctness = cliente.chat(
            model="qwen2.5:3b",
            messages=[
                {
                    "role": "user",
                    "content": prompt_comparacion
                }
            ],
            format="json"
        )

        correctness = json.loads(
            evaluacion_correctness["message"]["content"]
        )

        metricas["correctness"] = correctness["correctness"]
        metricas["justificacion_correctness"] = (
            correctness.get("justificacion", "")
        )

        total_faithfulness += metricas["faithfulness"]
        total_relevancy += metricas["relevancy"]
        total_comparacion += metricas["correctness"]

        resultados.append({
            "pregunta": consulta,
            "respuesta_esperada": esperada,
            "respuesta_generada": respuesta,
            "metricas": metricas
        })

        print("Faithfulness:", metricas["faithfulness"])
        print("Relevancy:", metricas["relevancy"])
        print("Correctness:", metricas["correctness"])

    # --------------------------------------------------
    # Promedios
    # --------------------------------------------------

    cantidad = len(preguntas)

    promedios = {
        "faithfulness": total_faithfulness / cantidad,
        "relevancy": total_relevancy / cantidad,
        "correctness": total_comparacion / cantidad
    }

    salida = {
        "resultados": resultados,
        "promedios": promedios
    }

    with open(
        "resultados_evaluacion.json",
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            salida,
            archivo,
            ensure_ascii=False,
            indent=4
        )

    print("\nEvaluación finalizada.")
    print("\nPromedios:")
    print(json.dumps(promedios, indent=4))
    print("\nResultados guardados en resultados_evaluacion.json")


if __name__ == "__main__":
    main()
