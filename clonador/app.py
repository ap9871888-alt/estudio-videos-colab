"""Clonador de voz: sube una muestra, escribe lo que quieras y se escucha con esa voz."""
import os
import secrets
import tempfile
import time

import gradio as gr

from logica import MAX_REFERENCIA, Voces, guardar_audio, nombre_archivo, partir_texto, preparar_referencia

RAIZ = os.environ.get("CARPETA_VOCES", "/content/voces")
MODELO = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
REVISION = "fd4b254389122332181a7c3db7f27e918eec64e3"
OIDO = "openai/whisper-large-v3-turbo"  # escribe lo que dice la muestra
IDIOMAS = {"Español": "Spanish", "Inglés": "English", "Portugués": "Portuguese", "Francés": "French",
           "Alemán": "German", "Italiano": "Italian", "Japonés": "Japanese", "Coreano": "Korean",
           "Chino": "Chinese", "Ruso": "Russian"}
SALIDAS = os.path.join(RAIZ, "audios")
os.makedirs(SALIDAS, exist_ok=True)
voces = Voces(RAIZ)


class Modelos:
    def __init__(self):
        self._voz = self._oido = None

    @property
    def voz(self):
        if self._voz is None:
            import torch
            from huggingface_hub import snapshot_download
            from qwen_tts import Qwen3TTSModel

            carpeta = snapshot_download(MODELO, revision=REVISION)
            # la T4 no tiene bfloat16 y en float16 este modelo falla: ahí se usa float32
            tipo = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
            self._voz = Qwen3TTSModel.from_pretrained(
                carpeta, device_map="cuda:0", dtype=tipo, attn_implementation="sdpa"
            )
        return self._voz

    def transcribir(self, ruta):
        if self._oido is None:
            import torch
            from transformers import pipeline

            self._oido = pipeline("automatic-speech-recognition", model=OIDO, dtype=torch.float16, device="cuda:0")
        return self._oido(ruta, return_timestamps=True)["text"].strip()

    def preparar_voz(self, audio, texto):
        """Con la transcripción copia timbre, acento y forma de hablar; sin ella, solo el timbre."""
        return self.voz.create_voice_clone_prompt(
            ref_audio=audio, ref_text=texto or None, x_vector_only_mode=not texto
        )

    def hablar(self, texto, idioma, voz_preparada, semilla):
        import torch

        torch.manual_seed(semilla)
        audios, frecuencia = self.voz.generate_voice_clone(text=texto, language=idioma, voice_clone_prompt=voz_preparada)
        return audios[0], frecuencia


modelos = Modelos()


def nueva_muestra(archivo):
    """Al subir o grabar: limpia el audio y escribe lo que dice."""
    if not archivo:
        return None, "", ""
    destino = os.path.join(tempfile.gettempdir(), f"muestra_{int(time.time() * 1000)}.wav")
    try:
        segundos = preparar_referencia(archivo, destino)
    except ValueError as e:
        raise gr.Error(str(e))
    try:
        texto = modelos.transcribir(destino)
    except Exception as e:
        return destino, "", f"Muestra lista ({segundos:.0f} s), pero no pude transcribirla: escribe tú lo que dice. ({e})"
    aviso = f"Muestra lista: {segundos:.0f} s."
    if segundos < 8:
        aviso += " Con 10 a 20 s la copia suele salir mejor."
    if segundos > MAX_REFERENCIA - 1:
        aviso += f" Solo se usan los primeros {MAX_REFERENCIA} s."
    return destino, texto, aviso + " Revisa que el texto diga exactamente lo mismo que el audio."


def historial():
    archivos = [os.path.join(SALIDAS, a) for a in os.listdir(SALIDAS) if a.endswith(".mp3")]
    return sorted(archivos, key=os.path.getmtime, reverse=True)[:30]


def generar(muestra, texto_muestra, texto, idioma, versiones, velocidad, semilla, permiso, progress=gr.Progress()):
    if not permiso:
        raise gr.Error("Marca que la voz es tuya o que tienes permiso de la persona.")
    if not muestra:
        raise gr.Error("Sube, graba o elige una voz de muestra.")
    trozos = partir_texto(texto)
    if not trozos:
        raise gr.Error("Escribe lo que quieres que diga.")
    versiones = int(versiones)
    semilla = int(semilla) if semilla not in (None, "") and int(semilla) >= 0 else secrets.randbelow(10**6)
    progress(0, desc="Cargando el modelo (la primera vez tarda)")
    voz_preparada = modelos.preparar_voz(muestra, (texto_muestra or "").strip())
    total, hechos, resultados = len(trozos) * versiones, 0, []
    marca = time.strftime("%Y%m%d_%H%M%S")
    for v in range(versiones):
        piezas, frecuencia = [], 24000
        for i, (trozo, _) in enumerate(trozos):
            progress(hechos / total, desc=f"Versión {v + 1} de {versiones} · parte {i + 1} de {len(trozos)}")
            pieza, frecuencia = modelos.hablar(trozo, IDIOMAS[idioma], voz_preparada, semilla + 1000 * v + i)
            piezas.append(pieza)
            hechos += 1
        base = os.path.join(SALIDAS, f"{marca}_{nombre_archivo(texto)[:25]}_v{v + 1}")
        resultados.append(guardar_audio(piezas, frecuencia, [p for _, p in trozos], base, velocidad))
    progress(1, desc="Listo")
    reproductores = [
        gr.update(value=resultados[i][0], visible=True) if i < len(resultados) else gr.update(value=None, visible=i == 0)
        for i in range(3)
    ]
    modo = "copia completa" if (texto_muestra or "").strip() else "solo timbre (sin transcripción)"
    return (*reproductores, historial(), f"Listo · {modo} · semilla {semilla}")


def guardar_voz(nombre, muestra, texto_muestra, permiso):
    if not permiso:
        raise gr.Error("Marca que tienes permiso antes de guardar la voz.")
    if not muestra:
        raise gr.Error("Primero sube o graba una muestra.")
    try:
        voces.guardar(nombre, muestra, texto_muestra)
    except ValueError as e:
        raise gr.Error(str(e))
    gr.Info(f"Voz «{nombre}» guardada")
    return gr.update(choices=voces.lista(), value=nombre.strip())


def elegir_voz(nombre):
    if not nombre:
        return gr.skip(), gr.skip(), gr.skip()
    audio, texto = voces.abrir(nombre)
    return audio, texto, f"Usando la voz «{nombre}»."


def borrar_voz(nombre):
    if nombre:
        voces.borrar(nombre)
        gr.Info(f"Voz «{nombre}» borrada")
    return gr.update(choices=voces.lista(), value=None)


with gr.Blocks(title="Clonador de voz") as web:
    gr.Markdown("# 🎙️ Clonador de voz\nSube una muestra, escribe lo que quieras y escúchalo con esa voz.")
    muestra = gr.State(None)
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 1. La voz")
            guardadas = gr.Dropdown(voces.lista(), value=None, label="Voces guardadas")
            subida = gr.Audio(sources=["upload", "microphone"], type="filepath",
                              label="Sube o graba la muestra (10 a 20 s, una sola persona, sin música)")
            texto_muestra = gr.Textbox(label="Lo que dice la muestra (corrígelo si hace falta)", lines=3)
            estado = gr.Markdown()
            with gr.Row():
                nombre = gr.Textbox(label="Nombre para guardar esta voz")
                b_guardar = gr.Button("💾 Guardar voz")
            b_borrar = gr.Button("🗑️ Borrar la voz elegida")
        with gr.Column():
            gr.Markdown("### 2. Lo que va a decir")
            texto = gr.Textbox(label="Texto", lines=8, placeholder="Escribe aquí. Los puntos y los párrafos marcan las pausas.")
            with gr.Row():
                idioma = gr.Dropdown(list(IDIOMAS), value="Español", label="Idioma")
                versiones = gr.Slider(1, 3, value=1, step=1, label="Versiones para elegir")
            with gr.Row():
                velocidad = gr.Slider(0.8, 1.25, value=1.0, step=0.05, label="Velocidad")
                semilla = gr.Number(value=-1, precision=0, label="Semilla (-1 = distinta cada vez)")
            permiso = gr.Checkbox(label="Esta voz es mía o tengo permiso de la persona para usarla")
            b_generar = gr.Button("🔊 Generar audio", variant="primary")
            info = gr.Markdown()
            resultados = [gr.Audio(label=f"Versión {i + 1}", type="filepath", visible=i == 0) for i in range(3)]
    anteriores = gr.File(value=historial(), file_count="multiple", label="Audios anteriores (MP3 para descargar)")

    subida.change(nueva_muestra, subida, [muestra, texto_muestra, estado])
    guardadas.change(elegir_voz, guardadas, [muestra, texto_muestra, estado])
    b_guardar.click(guardar_voz, [nombre, muestra, texto_muestra, permiso], guardadas)
    b_borrar.click(borrar_voz, guardadas, guardadas)
    b_generar.click(generar, [muestra, texto_muestra, texto, idioma, versiones, velocidad, semilla, permiso],
                    [*resultados, anteriores, info])


if __name__ == "__main__":
    acceso = None
    if os.environ.get("USAR_PASSWORD", "1") == "1":
        acceso = ("admin", secrets.token_urlsafe(6))
        print("\n" + "=" * 50)
        print(f"  Usuario: {acceso[0]}")
        print(f"  Contraseña: {acceso[1]}")
        print("=" * 50 + "\n", flush=True)
    web.queue().launch(share=True, auth=acceso, allowed_paths=[RAIZ, tempfile.gettempdir()], show_error=True)
