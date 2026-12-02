# Formulario de PQRS con IA

Clasificador de PQRS (peticiones, quejas, reclamos y sugerencias) en español, adaptado con **transfer learning** a partir de BETO y publicado como un formulario web con Gradio. Todo se hace con herramientas gratuitas en la nube: Google Colab, Hugging Face Hub y Hugging Face Spaces.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JUFEVATA/formulario-pqrs-ia/blob/main/clases_5_6_transfer_learning_pqrs.ipynb)

## Qué hace

Una persona escribe su solicitud en el formulario y el modelo la envía a una de cinco áreas:

| Área | Ejemplo |
| --- | --- |
| Facturación | "Me llegó la factura con un cobro que no reconozco" |
| Daños y fallas | "Desde ayer estamos sin agua en todo el barrio" |
| Trámites | "Quiero cambiar el titular del servicio a mi nombre" |
| Atención al usuario | "Agendé una visita y el técnico nunca llegó" |
| Felicitaciones | "El técnico que vino hoy fue muy amable" |

La app muestra el radicado y el área asignada a la persona. El equipo interno ve además la confianza del modelo, la urgencia y si el caso pasa a revisión humana (confianza menor al 60 %).

## Archivos

| Archivo | Para qué sirve |
| --- | --- |
| `clases_5_6_transfer_learning_pqrs.ipynb` | Notebook de Colab: línea base, decisión de transferencia, BETO congelado vs. fine-tuning completo, evaluación y publicación del modelo |
| `pqrs_entrenamiento.csv` | 450 PQRS ficticias etiquetadas por área (dataset de adaptación) |
| `app.py` | Formulario de PQRS hecho con Gradio, para Hugging Face Spaces |
| `requirements.txt` | Librerías de la app |

## Cómo usarlo

1. **Entrenar (clases 5 y 6).** Abre el notebook en Colab con el botón de arriba, activa la GPU T4 y sube `pqrs_entrenamiento.csv` al panel de archivos. Ejecuta las celdas en orden.
2. **Publicar el modelo.** En la sección 11 del notebook inicia sesión con un token **Write** de Hugging Face. El modelo queda en `tu-usuario/pqrs-beto-clasificador`.
3. **Crear la app.** Crea un Space de Gradio con el hardware gratuito **ZeroGPU**, sube `app.py` y `requirements.txt` y agrega la variable `MODEL_ID` con el nombre de tu modelo. El `app.py` ya trae la función `clasificar` marcada con `@spaces.GPU`, que ZeroGPU necesita.

**Demo en vivo:** [huggingface.co/spaces/jufevata/formulario-pqrs](https://huggingface.co/spaces/jufevata/formulario-pqrs) · **Modelo:** [jufevata/pqrs-beto-clasificador](https://huggingface.co/jufevata/pqrs-beto-clasificador)

## Sobre los datos

Todas las PQRS del dataset son ficticias y no contienen datos personales. Cada solicitud aparece en tres variantes; la columna `grupo` las identifica para dividir los datos sin fuga entre entrenamiento, validación y prueba.
