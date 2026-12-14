"""Clonador de voz: sube una muestra, escribe lo que quieras y se escucha con esa voz."""
import hashlib
import os
import secrets
import shutil
import tempfile
import threading
import time
import traceback
import zipfile

import gradio as gr
import numpy as np

from logica import (AUTOMATICO, CARPETA_POR_DEFECTO, CODIGOS, EDITOR, ESTILOS, MAX_REFERENCIA, MODELOS_VOZ, OIDO, Voces,
                    carpeta_destino, detectar_estilo, dice_signos, guardar_audio, guardar_subtitulos, guion,
                    hacer_video, leer_numeros, limpiar, mensajes_editor, mismas_palabras, nombre_libre, parecido,
                    partir_texto, preparar_referencia, pronunciar, quitar_comas, recortar_silencio)

RAIZ = os.environ.get("CARPETA_VOCES", "/content/voces")
IDIOMAS = {"Español": "Spanish", "Inglés": "English", "Portugués": "Portuguese", "Francés": "French",
           "Alemán": "German", "Italiano": "Italian", "Japonés": "Japanese", "Coreano": "Korean",
           "Chino": "Chinese", "Ruso": "Russian"}
# los audios van a la carpeta que se elija dentro de tu Drive; la web muestra copias temporales
BASE = os.environ.get("CARPETA_DRIVE") or RAIZ
TEMP = os.path.join(tempfile.gettempdir(), "clonador")
MARCA_APAGAR = "/content/apagar"
os.makedirs(TEMP, exist_ok=True)
voces = Voces(RAIZ)
DICCIONARIO = os.path.join(RAIZ, "pronunciacion.txt")
PARECIDO_MINIMO = 0.8
apagar = threading.Event()
uso = {"ultimo": time.time(), "ocupado": False}


class Modelos:
    def __init__(self):
        self._voz = self._oido = self._editor = None
        self.cual = None
        self.normal = False  # True si el motor acelerado falla

    def voz(self, cual):
        """El modelo de voz elegido, ya en la GPU y preparado."""
        if self.cual != cual:
            import torch
            from faster_qwen3_tts import FasterQwen3TTS
            from huggingface_hub import snapshot_download

            self._voz = self.cual = None
            torch.cuda.empty_cache()
            repo, version = MODELOS_VOZ[cual]
            carpeta = snapshot_download(repo, revision=version)
            # la T4 no tiene bfloat16 y en float16 este modelo falla: ahí se usa float32
            tipo = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
            self._voz = FasterQwen3TTS.from_pretrained(carpeta, device="cuda", dtype=tipo, attn_implementation="sdpa")
            self.normal = False
            try:
                self._voz.warmup()
            except Exception:
                traceback.print_exc()
                self.normal = True
            self.cual = cual
        return self._voz

    def oido(self):
        if self._oido is None:
            import torch
            from transformers import pipeline

            self._oido = pipeline("automatic-speech-recognition", model=OIDO, dtype=torch.float16, device="cuda:0")
        return self._oido

    def editar(self, mensajes):
        """El editor de texto entra a la GPU solo mientras trabaja."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._editor is None:
            repo, version = EDITOR
            tipo = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            modelo = AutoModelForCausalLM.from_pretrained(repo, revision=version, dtype=tipo)
            self._editor = AutoTokenizer.from_pretrained(repo, revision=version), modelo
        tokenizador, modelo = self._editor
        modelo.to("cuda")
        try:
            entrada = tokenizador.apply_chat_template(
                mensajes, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True
            ).to("cuda")
            tope = int(entrada["input_ids"].shape[1] * 1.3) + 100
            salida = modelo.generate(**entrada, max_new_tokens=tope, do_sample=False)
            return tokenizador.decode(salida[0][entrada["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        finally:
            modelo.to("cpu")
            torch.cuda.empty_cache()

    def transcribir(self, ruta):
        return self.oido()(ruta, return_timestamps=True)["text"].strip()

    def hablar(self, cual, texto, idioma, muestra, texto_muestra, semilla, expresividad=0.9):
        """Con la transcripción copia timbre, acento y forma de hablar; sin ella, solo el timbre."""
        import torch

        motor = self.voz(cual)
        torch.manual_seed(semilla)
        # tope según el largo del texto: evita que el modelo se quede hablando sin parar
        opciones = {"max_new_tokens": max(150, min(2048, 80 + 2 * len(texto))), "temperature": float(expresividad)}
        if not self.normal:
            try:
                audios, frecuencia = motor.generate_voice_clone(
                    text=texto, language=idioma, ref_audio=muestra, ref_text=texto_muestra,
                    xvec_only=not texto_muestra, **opciones,
                )
                return audios[0], frecuencia
            except Exception:
                traceback.print_exc()
                self.normal = True
        audios, frecuencia = motor.model.generate_voice_clone(
            text=texto, language=idioma, ref_audio=muestra, ref_text=texto_muestra or None,
            x_vector_only_mode=not texto_muestra, **opciones,
        )
        return audios[0], frecuencia

    def oir(self, audio, frecuencia, idioma):
        """Lo que dice un audio recién generado, para comprobarlo."""
        datos = {"raw": audio, "sampling_rate": frecuencia}
        return self.oido()(datos, return_timestamps=True, generate_kwargs={"language": idioma.lower()})["text"]


modelos = Modelos()


def precargar():
    """Deja todo en la GPU antes del primer clic."""
    inicio = time.time()
    modelos.voz(next(iter(MODELOS_VOZ)))
    modelos.oido()
    print(f"[tiempo] modelos en la GPU en {time.time() - inicio:.0f} s", flush=True)


def tocar():
    """Anota que se está usando, para no apagar Colab."""
    uso["ultimo"] = time.time()


def nueva_muestra(archivo, desde=0, quitar_ruido=False):
    """Al subir o grabar: limpia el audio y escribe lo que dice."""
    tocar()
    if not archivo:
        return None, "", ""
    destino = os.path.join(TEMP, f"muestra_{int(time.time() * 1000)}.wav")
    try:
        segundos = preparar_referencia(archivo, destino, desde or 0, quitar_ruido)
    except ValueError as e:
        raise gr.Error(str(e))
    try:
        texto = modelos.transcribir(destino)
    except Exception as e:
        return destino, "", f"Muestra lista ({segundos:.0f} s), pero no pude transcribirla: escribe tú lo que dice. ({e})"
    aviso = f"Muestra lista: {segundos:.0f} s."
    if segundos < 7:
        aviso += " Con 7 a 15 s la copia suele salir mejor."
    if segundos > MAX_REFERENCIA - 0.5:
        aviso += f" Solo se usan {MAX_REFERENCIA} s; puedes elegir desde qué segundo."
    return destino, texto, aviso + " Revisa que el texto diga exactamente lo mismo que el audio."


def leer_diccionario():
    if not os.path.exists(DICCIONARIO):
        return ""
    with open(DICCIONARIO, encoding="utf-8") as f:
        return f.read()


def _copia(ruta):
    """Copia temporal para que la web pueda reproducirla sin abrir todo tu Drive."""
    carpeta = os.path.join(TEMP, hashlib.sha1(os.path.dirname(ruta).encode()).hexdigest()[:8])
    os.makedirs(carpeta, exist_ok=True)
    return shutil.copy(ruta, carpeta)


def historial(carpeta):
    donde = carpeta_destino(BASE, carpeta)
    archivos = [os.path.join(donde, a) for a in os.listdir(donde) if a.endswith(".mp3")]
    return [_copia(a) for a in sorted(archivos, key=os.path.getmtime, reverse=True)[:15]]


def _bloques(texto, tamano=1200):
    """Parte un texto largo por líneas para que el editor lo trabaje de a poco."""
    bloque = ""
    for linea in texto.split("\n"):
        if bloque and len(bloque) + len(linea) > tamano:
            yield bloque
            bloque = linea
        else:
            bloque = f"{bloque}\n{linea}" if bloque else linea
    yield bloque


def ordenar(texto, estilo, espanol=True):
    """Devuelve el texto listo para leerse y un aviso de lo que se hizo."""
    guardadas = voces.lista()
    limpio = limpiar(texto, guardadas, espanol)
    if not limpio:
        return "", "No hay texto que leer."
    if estilo == AUTOMATICO:
        estilo = detectar_estilo(limpio, guardadas)
    hechos, fallos = [], 0
    for bloque in _bloques(limpio):
        try:
            nuevo = limpiar(modelos.editar(mensajes_editor(bloque, estilo)), guardadas, espanol)
        except Exception:
            traceback.print_exc()
            nuevo = ""
        if mismas_palabras(bloque, nuevo, guardadas):
            hechos.append(nuevo)
        else:
            hechos.append(bloque)
            fallos += 1
    aviso = f"Texto preparado como **{estilo}**."
    if fallos:
        aviso += " En alguna parte la IA quiso cambiar palabras, así que ahí dejé las tuyas (solo limpias)."
    return "\n".join(hechos), aviso


def preparar_texto(texto, estilo, idioma):
    """Botón «Preparar con IA»: deja ver y corregir el resultado antes de generar."""
    tocar()
    if not (texto or "").strip():
        raise gr.Error("Escribe o sube un texto primero.")
    nuevo, aviso = ordenar(texto, estilo, idioma == "Español")
    return nuevo, texto, aviso + " Puedes corregirlo antes de generar.", nuevo


def recuperar_texto(original):
    return original if original else gr.skip()


def subir_texto(archivo):
    if not archivo:
        return gr.skip()
    for codificacion in ("utf-8-sig", "latin-1"):
        try:
            with open(archivo, encoding=codificacion) as f:
                return f.read()
        except UnicodeDecodeError:
            pass


def ajustes_de_estilo(estilo):
    if estilo not in ESTILOS:
        return 1.0, 0.9
    return ESTILOS[estilo][2], ESTILOS[estilo][3]


def decir(modelo, frase, idioma, voz, semilla, expresividad, revisar, diccionario, sin_comas=False):
    """Genera una frase y, si se pide, la escucha y la repite hasta que salga bien."""
    codigo = CODIGOS.get(idioma)
    hablado = leer_numeros(pronunciar(frase, diccionario), codigo)
    if sin_comas:
        hablado = quitar_comas(hablado)
    mejor, intentos = None, 3 if revisar and len(hablado.split()) >= 4 else 1
    for intento in range(intentos):
        audio, frecuencia = modelos.hablar(
            modelo, hablado, IDIOMAS[idioma], voz[0], voz[1], semilla + 100000 * intento, expresividad
        )
        audio = recortar_silencio(audio, frecuencia)
        nota = 1.0
        if intentos > 1:
            try:
                oido = modelos.oir(audio, frecuencia, IDIOMAS[idioma])
                nota = parecido(hablado, oido, codigo)
                if dice_signos(hablado, oido):  # dijo «coma» o algo así: se repite
                    nota *= 0.5
            except Exception:
                traceback.print_exc()
        if mejor is None or nota > mejor[0]:
            mejor = (nota, audio, frecuencia)
        if nota >= PARECIDO_MINIMO:
            break
    return mejor[1], mejor[2], intento, mejor[0] >= PARECIDO_MINIMO


def generar(muestra, texto_muestra, texto, idioma, modelo, versiones, velocidad, semilla, carpeta, nombre,
            por_parrafos, permiso, solo_timbre=False, expresividad=0.9, revisar=True, diccionario="", parejo=True,
            musica=None, vol_musica=0.15, con_video=False, imagen=None, estilo=AUTOMATICO, con_ia=False,
            sin_comas=True, preparado="", progress=gr.Progress()):
    tocar()
    if not permiso:
        raise gr.Error("Marca que la voz es tuya o que tienes permiso de la persona.")
    guardadas = voces.lista()
    espanol = idioma == "Español"
    texto = limpiar(texto, guardadas, espanol)
    elegido_estilo = detectar_estilo(texto, guardadas) if estilo == AUTOMATICO else estilo
    textos = [p for p in texto.split("\n") if p.strip()] if por_parrafos else [texto]
    aviso_ia = ""
    # si ya se preparó con el botón (y quizá lo corregiste), se respeta tal cual
    if con_ia and texto and texto != limpiar(preparado, guardadas, espanol):
        progress(0, desc="La IA está ordenando el texto")
        ordenados = [ordenar(t, elegido_estilo, espanol) for t in textos]
        textos = [t.replace("\n", " ") if por_parrafos else t for t, _ in ordenados]
        aviso_ia = next((a for _, a in ordenados if "cambiar palabras" in a), "")
    pausa_linea, pausa_estrofa = ESTILOS[elegido_estilo][:2]
    guiones = [g for g in (guion(t, guardadas, pausa_linea, pausa_estrofa) for t in textos) if g]
    if not guiones:
        raise gr.Error("Escribe lo que quieres que diga.")
    usadas = {voz for g in guiones for voz, _, _ in g}
    if None in usadas and not muestra:
        raise gr.Error("Sube, graba o elige una voz de muestra (o empieza cada línea con el nombre de una voz guardada).")

    def fijar(audio, dicho):
        # el nombre de la copia depende del contenido: así no se reutiliza una voz vieja
        with open(audio, "rb") as f:
            fija = os.path.join(TEMP, hashlib.sha1(f.read()).hexdigest()[:16] + ".wav")
        shutil.copy(audio, fija)
        return fija, "" if solo_timbre else (dicho or "").strip()

    reparto = {v: fijar(*voces.abrir(v)) for v in usadas if v}
    if None in usadas:
        reparto[None] = fijar(muestra, texto_muestra)
    with open(DICCIONARIO, "w", encoding="utf-8") as f:
        f.write(diccionario or "")

    versiones = int(versiones)
    semilla = int(semilla) if semilla not in (None, "") and int(semilla) >= 0 else secrets.randbelow(10**6)
    velocidad = float(velocidad)
    donde = carpeta_destino(BASE, carpeta)
    total = sum(len(g) for g in guiones) * versiones
    hechos, repetidas, segundos = 0, 0, 0.0
    resultados, dudosas = [], []
    uso["ocupado"] = True
    try:
        progress(0, desc="Preparando el modelo (la primera vez tarda)")
        modelos.voz(modelo)
        inicio = time.time()
        for n, partes in enumerate(guiones, 1):
            pedido = f"{nombre.strip()}_{n}" if por_parrafos and (nombre or "").strip() else (nombre or "").strip()
            for v in range(versiones):
                piezas, frecuencia = [], 24000
                for i, (voz, frase, _) in enumerate(partes):
                    progress(hechos / total, desc=f"Generando parte {hechos + 1} de {total}")
                    pieza, frecuencia, extra, bien = decir(
                        modelo, frase, idioma, reparto[voz], semilla + 10000 * n + 1000 * v + i,
                        expresividad, revisar, diccionario, sin_comas,
                    )
                    repetidas += extra
                    if not bien:
                        dudosas.append(frase)
                    piezas.append(pieza)
                    hechos += 1
                elegido = nombre_libre(donde, f"{pedido}_v{v + 1}" if versiones > 1 and pedido else pedido,
                                       partes[0][1])
                base = os.path.join(donde, elegido)
                wav, mp3 = guardar_audio(piezas, frecuencia, [p for _, _, p in partes], base, velocidad, parejo,
                                         musica, vol_musica)
                duraciones = [len(p) / frecuencia for p in piezas]
                guardar_subtitulos([(f, p) for _, f, p in partes], duraciones, velocidad, base + ".srt")
                extras = [mp3, base + ".srt"]
                if con_video:
                    progress(hechos / total, desc="Creando el video")
                    extras.append(hacer_video(wav, base + ".srt", base + ".mp4", imagen))
                segundos += sum(duraciones) / velocidad
                resultados.append((wav, extras))
    finally:
        uso.update(ultimo=time.time(), ocupado=False)
    tardo = time.time() - inicio
    progress(1, desc="Listo")
    reproductores = [
        gr.update(value=_copia(resultados[i][0]), visible=True) if i < len(resultados)
        else gr.update(value=None, visible=i == 0)
        for i in range(3)
    ]
    descargas = [_copia(r) for _, extras in resultados for r in extras]
    if len(resultados) > 1:
        paquete = os.path.join(TEMP, f"audios_{time.strftime('%H%M%S')}.zip")
        with zipfile.ZipFile(paquete, "w") as z:
            for ruta in descargas:
                z.write(ruta, os.path.basename(ruta))
        descargas.insert(0, paquete)

    modo = "copia completa" if any(t for _, t in reparto.values()) else "solo timbre"
    motor = " · motor normal (el acelerado falló, mira la celda de Colab)" if modelos.normal else ""
    mensaje = (f"**{len(resultados)} audio(s) guardados en `{os.path.relpath(donde, BASE)}`**\n\n"
               f"{segundos:.0f} s de audio en {tardo:.0f} s · estilo {elegido_estilo} · {modo} · semilla {semilla}{motor}")
    if aviso_ia:
        mensaje += "\n\n" + aviso_ia
    if repetidas:
        mensaje += f"\n\nLa revisión repitió {repetidas} vez/veces una parte que no salió bien."
    if dudosas:
        mensaje += "\n\n**Escucha estas partes, pueden no decir bien el texto:**\n" + "\n".join(
            f"- {d[:80]}" for d in dudosas[:5])
    return (*reproductores, descargas, historial(carpeta), mensaje)


def pedir_apagado():
    apagar.set()
    return "Apagando Colab. Tus audios ya están guardados."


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
    original, preparado = gr.State(""), gr.State("")
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 1. La voz")
            guardadas = gr.Dropdown(voces.lista(), value=None, label="Voces guardadas")
            subida = gr.Audio(sources=["upload", "microphone"], type="filepath",
                              label="Sube o graba la muestra (7 a 15 s, una sola persona, sin música)")
            texto_muestra = gr.Textbox(label="Lo que dice la muestra (corrígelo si hace falta)", lines=3)
            estado = gr.Markdown()
            with gr.Accordion("Ajustar la muestra (opcional)", open=False):
                video_muestra = gr.File(label="Sacar la voz de un video (MP4, MOV…)", file_types=["video"], type="filepath")
                desde = gr.Number(value=0, label="Empezar en el segundo")
                quitar_ruido = gr.Checkbox(label="Quitar ruido de fondo")
                b_rehacer = gr.Button("Volver a preparar la muestra")
            with gr.Row():
                nombre_voz = gr.Textbox(label="Nombre para guardar esta voz")
                b_guardar = gr.Button("💾 Guardar voz")
            b_borrar = gr.Button("🗑️ Borrar la voz elegida")
        with gr.Column():
            gr.Markdown("### 2. Lo que va a decir")
            texto = gr.Textbox(label="Texto", lines=8, placeholder=(
                "Escribe aquí. Los puntos y los párrafos marcan las pausas.\n"
                "[pausa 1.5] deja un silencio.\n"
                "Para un diálogo, empieza la línea con el nombre de una voz guardada:  Ana: ¿ya comiste?"))
            archivo_texto = gr.File(label="O sube un archivo de texto (.txt)", file_types=[".txt", ".md"],
                                    type="filepath")
            estilo = gr.Radio([AUTOMATICO, *ESTILOS], value=AUTOMATICO, label="¿Cómo se lee?")
            with gr.Row():
                b_preparar = gr.Button("✨ Preparar texto con IA")
                b_original = gr.Button("↩ Volver a mi texto")
            con_ia = gr.Checkbox(value=True, label="Que la IA ordene el texto antes de leerlo (no cambia tus palabras)")
            sin_comas = gr.Checkbox(value=True, label="Quitar las comas al leer (desmárcalo si suena muy corrido)")
            with gr.Row():
                nombre = gr.Textbox(label="Nombre del audio", placeholder="intro_video_tacos")
                carpeta = gr.Textbox(value=CARPETA_POR_DEFECTO, label="Carpeta de tu Drive donde se guarda")
            por_parrafos = gr.Checkbox(label="Cada línea es un audio aparte (para hacer muchos de una vez)")
            with gr.Row():
                idioma = gr.Dropdown(list(IDIOMAS), value="Español", label="Idioma")
                modelo = gr.Radio(list(MODELOS_VOZ), value=next(iter(MODELOS_VOZ)), label="Modelo")
            with gr.Row():
                versiones = gr.Slider(1, 3, value=1, step=1, label="Versiones para elegir")
                velocidad = gr.Slider(0.8, 1.25, value=1.0, step=0.05, label="Velocidad")
                semilla = gr.Number(value=-1, precision=0, label="Semilla (-1 = distinta)")
            with gr.Accordion("Calidad de la voz", open=False):
                revisar = gr.Checkbox(value=True, label="Revisar que diga bien el texto y repetir lo que salga mal")
                solo_timbre = gr.Checkbox(label="Copiar solo el timbre (si tu muestra tiene titubeos o muletillas)")
                expresividad = gr.Slider(0.5, 1.2, value=0.9, step=0.05, label="Expresividad (bajo = más estable)")
                diccionario = gr.Textbox(value=leer_diccionario(), lines=3, label="Cómo se pronuncia (una por línea)",
                                         placeholder="Nike = Naiki\nWiFi = guaifai")
            with gr.Accordion("Para publicar", open=False):
                parejo = gr.Checkbox(value=True, label="Igualar el volumen (como en redes)")
                musica = gr.Audio(type="filepath", label="Música de fondo (baja sola cuando hablas)")
                vol_musica = gr.Slider(0.05, 0.6, value=0.15, step=0.05, label="Volumen de la música")
                con_video = gr.Checkbox(label="Crear también un video vertical con ondas y subtítulos")
                imagen = gr.Image(type="filepath", label="Imagen de fondo del video (opcional)")
            permiso = gr.Checkbox(label="Esta voz es mía o tengo permiso de la persona para usarla")
            b_generar = gr.Button("🔊 Generar audio", variant="primary")
            info = gr.Markdown()
            resultados = [gr.Audio(label=f"Audio {i + 1}", type="filepath", visible=i == 0) for i in range(3)]
            descargas = gr.File(file_count="multiple", label="Descargar (MP3, subtítulos y video)")
    anteriores = gr.File(file_count="multiple", label="Audios anteriores de esa carpeta")
    with gr.Row():
        b_ver = gr.Button("🔄 Ver los audios de la carpeta")
        b_apagar = gr.Button("⏻ Apagar Colab (para no gastar unidades)", variant="stop")

    salida_muestra = [muestra, texto_muestra, estado]
    subida.change(nueva_muestra, [subida, desde, quitar_ruido], salida_muestra)
    video_muestra.change(nueva_muestra, [video_muestra, desde, quitar_ruido], salida_muestra)
    b_rehacer.click(lambda v, a, d, l: nueva_muestra(v or a, d, l), [video_muestra, subida, desde, quitar_ruido], salida_muestra)
    guardadas.change(elegir_voz, guardadas, [muestra, texto_muestra, estado])
    b_guardar.click(guardar_voz, [nombre_voz, muestra, texto_muestra, permiso], guardadas)
    b_borrar.click(borrar_voz, guardadas, guardadas)
    b_generar.click(generar, [muestra, texto_muestra, texto, idioma, modelo, versiones, velocidad, semilla,
                              carpeta, nombre, por_parrafos, permiso, solo_timbre, expresividad, revisar,
                              diccionario, parejo, musica, vol_musica, con_video, imagen, estilo, con_ia, sin_comas,
                              preparado], [*resultados, descargas, anteriores, info])
    b_ver.click(historial, carpeta, anteriores)
    archivo_texto.change(subir_texto, archivo_texto, texto)
    estilo.change(ajustes_de_estilo, estilo, [velocidad, expresividad])
    b_preparar.click(preparar_texto, [texto, estilo, idioma], [texto, original, info, preparado])
    b_original.click(recuperar_texto, original, texto)
    b_apagar.click(pedir_apagado, None, info)


if __name__ == "__main__":
    precargar()
    acceso = None
    if os.environ.get("USAR_PASSWORD", "1") == "1":
        acceso = ("admin", secrets.token_urlsafe(6))
        print("\n" + "=" * 50)
        print(f"  Usuario: {acceso[0]}")
        print(f"  Contraseña: {acceso[1]}")
        print("=" * 50 + "\n", flush=True)
    web.queue().launch(share=True, auth=acceso, allowed_paths=[TEMP], show_error=True, prevent_thread_lock=True)
    minutos = float(os.environ.get("APAGAR_SIN_USO_MIN", "0"))
    uso["ultimo"] = time.time()
    while not apagar.wait(20):
        if minutos and not uso["ocupado"] and time.time() - uso["ultimo"] > minutos * 60:
            print(f"Sin uso por {minutos:.0f} minutos: apagando Colab.", flush=True)
            break
    open(MARCA_APAGAR, "w").close()
    time.sleep(3)  # que la web alcance a mostrar el aviso
    web.close()
