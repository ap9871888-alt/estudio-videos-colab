# Estudio de videos y series animadas para Google Colab

Dos notebooks para Colab con GPU (probado el código de la lógica con modelos simulados; la generación real depende de Colab).

| Notebook | Para qué |
|---|---|
| [notebooks/generador_videos.ipynb](notebooks/generador_videos.ipynb) | Videos sueltos desde texto o foto, con cola, porcentaje y monitor de GPU/RAM |
| [notebooks/estudio_series.ipynb](notebooks/estudio_series.ipynb) | Series por episodios: personajes fijos, guion con memoria, voces fijas por personaje, música, subtítulos, temporada automática y apagado al terminar |

## Abrir directo en Colab

- Generador de videos: [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ap9871888-alt/estudio-videos-colab/blob/main/notebooks/generador_videos.ipynb)
- Estudio de series: [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ap9871888-alt/estudio-videos-colab/blob/main/notebooks/estudio_series.ipynb)

## AP Voces (clonador de voz)

Cuaderno aparte: [clonar_voz.ipynb](https://colab.research.google.com/github/ap9871888-alt/estudio-videos-colab/blob/main/notebooks/clonar_voz.ipynb). Subes o grabas 7 a 15 segundos de voz y genera audio con esa voz, con [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (Apache 2.0) y el motor acelerado [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) (MIT). Funciona con T4; con L4 es más rápido y usa un editor más grande ([Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B), Apache 2.0).

- **Crear**: voz nueva, guardada, conversación o el mismo texto con hasta 5 voces; tres niveles de calidad (el máximo prueba 3 tomas por frase y se queda con la que mejor dice el texto y más se parece a la voz); emoción por frase elegida por la IA entre tus propias muestras, con tu risa y tu suspiro reales, e instrucción de emoción al modelo cuando no hay muestra (experimental); prueba a ciegas entre dos tomas; volumen para redes y pódcast o para audiolibro; plantillas de texto, duración estimada, idioma y estilo automáticos (con un editor de texto con IA, [Qwen3 1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), Apache 2.0), efectos, nota de voz para WhatsApp, música de fondo, subtítulos, video vertical, cuadrado u horizontal, y oír cada frase en cuanto está lista, repetir solo la frase que salió mal, mejora automática de las frases flojas y deshacer.
- **Biblioteca**: buscar, escuchar, marcar favoritos, reutilizar el texto, recuperar la versión anterior y borrar.
- **Voces**: calificar la grabación, grabar emociones y risas, renombrar, respaldar e importar.
- **Herramientas**: audio o video a texto y subtítulos, limpiar ruido, unir y convertir.
- **Ayuda**: código QR para abrirlo en el celular.

Usa solo tu voz o una para la que tengas permiso.

## Uso rápido del estudio

En la pestaña **Crear** escribe tu idea y pulsa **Generar video** o **Generar serie**. El estudio inventa la historia y los personajes, los dibuja, escribe el guion, anima y monta.

## Uso

Sube el notebook a [Colab](https://colab.research.google.com), elige **A100** o **L4** con **RAM alta** y pulsa **Ejecutar todas**.

## Cómo mantiene la coherencia

- Cada personaje tiene una imagen de referencia que se usa al dibujar cada toma.
- El guionista recibe la premisa, el reparto y el resumen de los episodios anteriores.
- Una escena puede empezar en el último cuadro de la anterior, incluso del episodio pasado.

La coherencia visual no es perfecta: la cara puede variar un poco. Con las voces fijas cada personaje suena siempre igual, pero la boca no queda sincronizada con exactitud.

## Modelos (se descargan de Hugging Face, no van en este repositorio)

| Modelo | Uso | Licencia |
|---|---|---|
| [Wan 2.2 TI2V 5B](https://github.com/Wan-Video/Wan2.2) | video | Apache 2.0 |
| [LTX 2.3 destilado, 4 bits](https://huggingface.co/OzzyGT/LTX-2.3-Distilled-bnb-nf4) | video con audio | [LTX-2 Community](https://huggingface.co/Lightricks/LTX-2.3/blob/main/LICENSE) |
| [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | personajes y cuadros | Apache 2.0 |
| [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B) | guion | Apache 2.0 |
| [ACE-Step 1.5](https://huggingface.co/ACE-Music/acestep-v15-xl-turbo-diffusers) | música | MIT |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) y [sus voces](https://huggingface.co/rhasspy/piper-voices) | voces | programa GPL-3.0; cada voz trae su propia licencia |

## Desarrollo

```bash
python3 pruebas/probar_estudio.py
python3 pruebas/crear_notebooks.py
```

## Actor y Entrenar (experimentales, dentro de la misma web)

- **Actor:** tú dices la frase y sale con una de tus voces guardadas, con tu intención. Usa [Chatterbox](https://github.com/resemble-ai/chatterbox) (MIT).
- **Entrenar:** ajusta Qwen3-TTS con tus grabaciones usando el script oficial y compara con la clonación normal. Necesita L4 o A100.

Cada uno se instala en su propio entorno la primera vez. Se probaron con las bibliotecas reales sobre modelos reducidos en CPU; no en una GPU con los modelos completos.

## Estudio en una sola celda

`notebooks/estudio_series.ipynb` tiene una sola celda: baja este repositorio, instala y abre la web. Los modelos se descargan a la vez mientras la web ya está abierta, y la pestaña Actividad muestra cuánto tardó cada cosa. No se ha medido todavía en una GPU real.
