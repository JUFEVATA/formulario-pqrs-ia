"""Formulario de PQRS que clasifica cada solicitud con el modelo entrenado en las clases 5 y 6.

Para publicarlo en Hugging Face Spaces:
1. Crea un Space con el SDK de Gradio y el hardware gratuito ZeroGPU.
2. Sube este archivo y requirements.txt.
3. Cambia MODEL_ID por el que imprimió el notebook (o créalo como variable del Space).
"""
import os
import random
from datetime import datetime

import gradio as gr
import spaces  # Necesario en hardware ZeroGPU
from transformers import pipeline

# Modelo publicado desde el notebook: "tu-usuario/pqrs-beto-clasificador"
MODEL_ID = os.getenv("MODEL_ID", "TU_USUARIO/pqrs-beto-clasificador")

# Por debajo de esta confianza, la solicitud la revisa una persona
UMBRAL_CONFIANZA = 0.60

# La urgencia se decide con reglas sencillas, no con el modelo
PALABRAS_URGENTES = [
    "sin agua", "sin luz", "sin energia", "sin energía", "fuga", "escape", "olor a gas",
    "cable caido", "cable caído", "cable pelado", "chispas", "explot", "peligro",
    "inund", "urgente", "todo el barrio", "se cayo", "se cayó",
]

ACCION_POR_AREA = {
    "Facturación": "El equipo de facturación revisará tu cuenta.",
    "Daños y fallas": "Una cuadrilla técnica recibirá tu reporte.",
    "Trámites": "Te enviaremos los pasos y documentos del trámite.",
    "Atención al usuario": "Un coordinador de servicio revisará tu caso.",
    "Felicitaciones": "Compartiremos tu mensaje con el equipo.",
}

clasificador = pipeline("text-classification", model=MODEL_ID, top_k=None)


# ZeroGPU exige al menos una función marcada con @spaces.GPU.
# Aquí va la inferencia del modelo.
@spaces.GPU(duration=20)
def clasificar(texto: str):
    return clasificador(texto)


def calcular_urgencia(texto: str, area: str) -> str:
    if area == "Felicitaciones":
        return "Baja"
    t = texto.lower()
    return "Alta" if any(p in t for p in PALABRAS_URGENTES) else "Media"


def procesar(nombre: str, solicitud: str):
    solicitud = (solicitud or "").strip()
    if len(solicitud) < 10:
        raise gr.Error("Escribe tu solicitud con al menos 10 caracteres.")

    puntajes = clasificar(solicitud)[0]
    probabilidades = {p["label"]: float(p["score"]) for p in puntajes}
    area, confianza = max(probabilidades.items(), key=lambda kv: kv[1])
    urgencia = calcular_urgencia(solicitud, area)
    revision_humana = confianza < UMBRAL_CONFIANZA
    radicado = f"PQRS-{datetime.now():%Y%m%d}-{random.randint(1000, 9999)}"

    saludo = f"{nombre.strip()}, tu" if nombre and nombre.strip() else "Tu"
    if revision_humana:
        mensaje_persona = (
            f"### Solicitud recibida\n{saludo} solicitud **{radicado}** fue recibida. "
            "Una persona de nuestro equipo la revisará para enviarla al área correcta."
        )
    else:
        prioridad = " La marcamos como **prioritaria**." if urgencia == "Alta" else ""
        mensaje_persona = (
            f"### Solicitud recibida\n{saludo} solicitud **{radicado}** fue asignada a "
            f"**{area}**. {ACCION_POR_AREA.get(area, '')}{prioridad}"
        )

    estado = "Revisión humana (confianza baja)" if revision_humana else "Asignación automática"
    resumen_interno = (
        f"| Campo | Valor |\n|---|---|\n"
        f"| Radicado | {radicado} |\n"
        f"| Área sugerida | {area} |\n"
        f"| Confianza | {confianza:.0%} |\n"
        f"| Urgencia | {urgencia} |\n"
        f"| Estado | {estado} |"
    )
    return mensaje_persona, resumen_interno, probabilidades


EJEMPLOS = [
    ["María Gómez", "Me llegó la factura con un cobro que no reconozco y está muy alta."],
    ["", "Desde ayer estamos sin agua en todo el barrio y hay una fuga en la calle."],
    ["Carlos", "Quiero saber cómo cambiar el titular del servicio a mi nombre."],
    ["", "Quiero felicitar al técnico que vino hoy, fue muy amable y rápido."],
    ["", "Hola, tengo una duda."],
]

with gr.Blocks(title="Formulario de PQRS") as demo:
    gr.Markdown(
        "# Envía tu solicitud\n"
        "Peticiones, quejas, reclamos y sugerencias. Un modelo de IA sugiere el área "
        "que debe atenderla; si no está seguro, la revisa una persona."
    )
    with gr.Row():
        with gr.Column():
            nombre = gr.Textbox(label="Nombre (opcional)", placeholder="María Gómez")
            solicitud = gr.Textbox(
                label="Describe tu solicitud", lines=5,
                placeholder="Me llegó la factura con un cobro que no reconozco",
            )
            enviar = gr.Button("Enviar solicitud", variant="primary")
            gr.Examples(EJEMPLOS, inputs=[nombre, solicitud])
        with gr.Column():
            salida_persona = gr.Markdown(label="Lo que ve la persona")
            with gr.Accordion("Vista del equipo interno", open=True):
                salida_interna = gr.Markdown()
                salida_probabilidades = gr.Label(label="Probabilidad por área", num_top_classes=5)

    enviar.click(
        procesar,
        inputs=[nombre, solicitud],
        outputs=[salida_persona, salida_interna, salida_probabilidades],
    )

if __name__ == "__main__":
    demo.launch()
