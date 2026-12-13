# Estudio de videos y series animadas para Google Colab

Dos notebooks para Colab con GPU (probado el código de la lógica con modelos simulados; la generación real depende de Colab).

| Notebook | Para qué |
|---|---|
| [notebooks/generador_videos.ipynb](notebooks/generador_videos.ipynb) | Videos sueltos desde texto o foto, con cola, porcentaje y monitor de GPU/RAM |
| [notebooks/estudio_series.ipynb](notebooks/estudio_series.ipynb) | Series por episodios: personajes fijos, guion con memoria, voz, subtítulos, temporada automática y apagado al terminar |

## Abrir directo en Colab

- Generador de videos: [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ap9871888-alt/estudio-videos-colab/blob/main/notebooks/generador_videos.ipynb)
- Estudio de series: [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ap9871888-alt/estudio-videos-colab/blob/main/notebooks/estudio_series.ipynb)

## Uso

Sube el notebook a [Colab](https://colab.research.google.com), elige **A100** o **L4** con **RAM alta** y pulsa **Ejecutar todas**.

## Cómo mantiene la coherencia

- Cada personaje tiene una imagen de referencia que se usa al dibujar cada toma.
- El guionista recibe la premisa, el reparto y el resumen de los episodios anteriores.
- Una escena puede empezar en el último cuadro de la anterior, incluso del episodio pasado.

La coherencia no es perfecta: la cara puede variar un poco y la voz puede cambiar entre escenas.

## Modelos (se descargan de Hugging Face, no van en este repositorio)

| Modelo | Uso | Licencia |
|---|---|---|
| [Wan 2.2 TI2V 5B](https://github.com/Wan-Video/Wan2.2) | video | Apache 2.0 |
| [LTX 2.3 destilado, 4 bits](https://huggingface.co/OzzyGT/LTX-2.3-Distilled-bnb-nf4) | video con audio | [LTX-2 Community](https://huggingface.co/Lightricks/LTX-2.3/blob/main/LICENSE) |
| [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | personajes y cuadros | Apache 2.0 |
| [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B) | guion | Apache 2.0 |

## Desarrollo

```bash
python3 pruebas/probar_estudio.py
python3 pruebas/crear_notebooks.py
```
