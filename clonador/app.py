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

from logica import (AUTOMATICO, _ffmpeg, nombre_archivo, CARPETA_POR_DEFECTO, CODIGOS, EDITOR, ESTILOS, MODELOS_VOZ, OIDO, Voces,
                    carpeta_destino, detectar_estilo, detectar_idioma, dice_signos, guardar_audio, guardar_subtitulos, guion,
                    hacer_video, leer_numeros, limpiar, mensajes_editor, mismas_palabras, nombre_libre, parecido,
                    partir_texto, preparar_referencia, pronunciar, quitar_comas, recortar_silencio)
from extras import (EFECTOS, FORMATOS, PLANTILLAS, VIDEOS, Biblioteca, aplicar_efecto, contador, convertir,
                    exportar_voces, importar_voces, informe_calidad, limpiar_audio, subtitulos_de, unir)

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
biblioteca = Biblioteca(RAIZ)
ultimos = []  # lo necesario para repetir una frase de la última generación
DICCIONARIO = os.path.join(RAIZ, "pronunciacion.txt")
PARECIDO_MINIMO = 0.8

NUEVA, GUARDADA, VARIAS = "🎙️ Voz nueva", "📚 Mis voces", "👥 Varias voces"
# textos cortos para leer al grabar: el tono de la muestra es el tono que tendrá la voz
LECTURAS = {
    "Natural": "Hola, qué gusto saludarte. Hoy quiero contarte algo que me pasó esta semana y que todavía "
               "me hace pensar. Ponte cómodo, que empieza así.",
    "Alegre": "¡No te lo vas a creer! Por fin salió todo como lo había soñado. Estoy tan feliz que quiero "
              "contárselo a todo el mundo. ¡Qué día tan bonito!",
    "Poema": "La tarde cae despacio sobre el río, y el viento me devuelve tu nombre. Hay recuerdos que no "
             "se van, solo aprenden a hablar más bajo.",
    "Anuncio": "¡Atención! Solo por esta semana llega lo que estabas esperando. Más fácil, más rápido y al "
               "mejor precio. ¡No te quedes fuera, ven hoy mismo!",
    "Serio": "Lo que voy a decir es importante. Durante meses revisamos cada detalle, y el resultado es claro. "
             "Conviene escuchar con calma antes de decidir.",
}
TEMA = gr.themes.Soft(primary_hue="violet", secondary_hue="fuchsia", neutral_hue="slate", radius_size="lg")
ESTILO_WEB = """
.gradio-container { width: 100% !important; max-width: 880px !important; margin: 0 auto !important; min-width: 0; }
#portada { display: flex; align-items: center; gap: 18px; padding: 22px 26px; border-radius: 22px; color: white;
           background: linear-gradient(120deg, #4c1d95 0%, #7c3aed 45%, #db2777 100%);
           box-shadow: 0 14px 40px -14px rgba(124, 58, 237, .65); }
#portada .logo { font-weight: 800; font-size: 1.5rem; width: 62px; height: 62px; border-radius: 18px;
                 display: grid; place-items: center; background: rgba(255,255,255,.18); flex: none; }
#portada h1 { color: white; margin: 0; font-size: 2rem; letter-spacing: -.02em; }
#portada p { color: white; margin: 2px 0 0; opacity: .9; }
#portada .ondas { margin-left: auto; display: flex; gap: 5px; align-items: center; height: 46px; }
#portada .ondas i { width: 5px; border-radius: 3px; background: white; opacity: .85; height: 30%;
                    animation: onda 1.1s ease-in-out infinite; }
#portada .ondas i:nth-child(2n) { animation-delay: .25s; }
#portada .ondas i:nth-child(3n) { animation-delay: .5s; }
@keyframes onda { 50% { height: 100%; } }
@media (max-width: 600px) { #portada .ondas { display: none; } #portada h1 { font-size: 1.5rem; } }
@media (prefers-reduced-motion: reduce) { #portada .ondas i { animation: none; } }
.paso { padding: 18px !important; border-radius: 20px !important;
        border: 1px solid var(--border-color-primary) !important; }
.tab-nav button, button[role="tab"] { font-weight: 700 !important; font-size: 1rem !important; }
#generar { font-size: 1.15rem; padding: 14px; background: linear-gradient(120deg, #7c3aed, #db2777);
           color: white; border: none; }
#voz_activa { font-size: 1.05rem; text-align: center; }
footer { display: none !important; }
"""
PORTADA = ("<div id='portada'><div class='logo'>AP</div><div><h1>AP Voces</h1>"
           "<p>Tu voz, tus guiones y tus audios en un solo lugar.</p></div>"
           "<div class='ondas'>" + "<i></i>" * 9 + "</div></div>")
APARIENCIA = {"theme": TEMA, "css": ESTILO_WEB}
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

    def detallar(self, ruta):
        """Texto y trozos con tiempos de cualquier audio."""
        r = self.oido()(ruta, return_timestamps=True)
        return r["text"].strip(), r.get("chunks", [])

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
        return destino, "", f"Muestra lista ({segundos:.0f} s), pero no pude transcribirla: escribe lo que dice en «Opciones avanzadas». ({e})"
    aviso = f"✅ Muestra lista ({segundos:.0f} s). Ya puedes escribir tu texto."
    if segundos < 7:
        aviso += " Si puedes, usa una de 7 a 15 s: la copia sale mejor."
    return destino, texto, aviso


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
    if idioma == AUTOMATICO:
        idioma = detectar_idioma(texto)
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
            sin_comas=True, preparado="", formatos=None, efecto="Ninguno", forma_video=None,
            progress=gr.Progress()):
    tocar()
    if not permiso:
        raise gr.Error("Marca que la voz es tuya o que tienes permiso de la persona.")
    guardadas = voces.lista()
    if idioma == AUTOMATICO:
        idioma = detectar_idioma(texto)
    espanol = idioma == "Español"
    escrito = (texto or "").strip()  # tal como lo escribiste, para la biblioteca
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
    guiones = [g for g in (guion(t, guardadas, pausa_linea, pausa_estrofa, seguir=muestra is None)
                           for t in textos) if g]
    if not guiones:
        raise gr.Error("Escribe lo que quieres que diga.")
    usadas = {voz for g in guiones for voz, _, _ in g}
    if None in usadas and not muestra:
        raise gr.Error("Falta la voz: graba una, elige una de «Mis voces» o, en «Varias voces», "
                       "empieza la primera línea con el nombre de la voz.")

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
    # cada estilo trae su ritmo y expresividad; los controles solo lo suben o lo bajan
    velocidad = float(velocidad) * ESTILOS[elegido_estilo][2]
    expresividad = min(1.2, max(0.5, ESTILOS[elegido_estilo][3] * float(expresividad) / 0.9))
    donde = carpeta_destino(BASE, carpeta)
    total = sum(len(g) for g in guiones) * versiones
    hechos, repetidas, segundos = 0, 0, 0.0
    resultados, dudosas = [], []
    uso["ocupado"] = True
    ultimos.clear()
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
                trabajo = dict(
                    base=os.path.join(donde, elegido), piezas=piezas, partes=partes, frecuencia=frecuencia,
                    velocidad=velocidad, parejo=parejo, musica=musica, vol_musica=vol_musica, efecto=efecto,
                    formatos=list(formatos or []), con_video=con_video, imagen=imagen, forma_video=forma_video,
                    modelo=modelo, idioma=idioma, reparto=reparto, expresividad=expresividad, revisar=revisar,
                    diccionario=diccionario, sin_comas=sin_comas,
                    ficha=dict(voz=_quienes(usadas, muestra), estilo=elegido_estilo,
                               texto="\n".join(f"{q}: {f}" if q else f for q, f, _ in partes)
                               if por_parrafos else escrito),
                )
                if con_video:
                    progress(hechos / total, desc="Creando el video")
                wav, extras, duraron = _escribir_resultado(trabajo)
                ultimos.append(trabajo)
                segundos += duraron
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
               f"{segundos:.0f} s de audio en {tardo:.0f} s · {idioma.lower()} · estilo {elegido_estilo} · {modo} · semilla {semilla}{motor}")
    if aviso_ia:
        mensaje += "\n\n" + aviso_ia
    if repetidas:
        mensaje += f"\n\nLa revisión repitió {repetidas} vez/veces una parte que no salió bien."
    if dudosas:
        mensaje += "\n\n**Escucha estas partes, pueden no decir bien el texto:**\n" + "\n".join(
            f"- {d[:80]}" for d in dudosas[:5])
    return (*reproductores, descargas, historial(carpeta), mensaje)


def _quienes(usadas, muestra):
    """Nombre de las voces usadas, para la biblioteca."""
    nombres = sorted(v for v in usadas if v)
    if None in usadas:
        guardada = next((v for v in voces.lista() if voces.abrir(v)[0] == muestra), None)
        nombres.insert(0, guardada or "Voz nueva")
    return ", ".join(nombres)


def _escribir_resultado(t):
    """Arma los archivos de un resultado y lo anota en la biblioteca."""
    base, piezas, partes = t["base"], t["piezas"], t["partes"]
    wav, mp3 = guardar_audio(piezas, t["frecuencia"], [p for _, _, p in partes], base, t["velocidad"], t["parejo"],
                             t["musica"], t["vol_musica"])
    aplicar_efecto(wav, mp3, t["efecto"])
    duraciones = [len(p) / t["frecuencia"] for p in piezas]
    guardar_subtitulos([(f, p) for _, f, p in partes], duraciones, t["velocidad"], base + ".srt")
    extras = [mp3, base + ".srt"]
    extras += [convertir(wav, base, formato) for formato in t["formatos"]]
    if t["con_video"]:
        extras.append(hacer_video(wav, base + ".srt", base + ".mp4", t["imagen"],
                                  VIDEOS.get(t["forma_video"], (1080, 1920))))
    segundos = sum(duraciones) / t["velocidad"]
    biblioteca.guardar(base, segundos=segundos, **t["ficha"])
    return wav, extras, segundos


def frases_del_ultimo():
    """Opciones para «repetir una frase»."""
    opciones = [(f"{f'Versión {i + 1} · ' if len(ultimos) > 1 else ''}{n + 1}. {frase[:70]}", f"{i}:{n}")
                for i, t in enumerate(ultimos) for n, (_, frase, _) in enumerate(t["partes"])]
    return gr.update(choices=opciones, value=None), gr.update(visible=bool(opciones))


def rehacer_frase(eleccion, progress=gr.Progress()):
    """Vuelve a decir una sola frase y arma de nuevo el audio, sin repetir lo demás."""
    tocar()
    if not eleccion or not ultimos:
        raise gr.Error("Elige la frase que quieres repetir.")
    i, n = (int(x) for x in eleccion.split(":"))
    t = ultimos[i]
    voz, frase, _ = t["partes"][n]
    uso["ocupado"] = True
    try:
        progress(0.2, desc="Repitiendo la frase")
        t["piezas"][n], t["frecuencia"], _, _ = decir(
            t["modelo"], frase, t["idioma"], t["reparto"][voz], secrets.randbelow(10**6), t["expresividad"],
            t["revisar"], t["diccionario"], t["sin_comas"],
        )
        progress(0.8, desc="Armando el audio")
        wav, extras, _ = _escribir_resultado(t)
    finally:
        uso.update(ultimo=time.time(), ocupado=False)
    reproductores = [gr.update(value=_copia(wav), visible=True) if k == i else gr.skip() for k in range(3)]
    return (*reproductores, [_copia(r) for r in extras], f"✅ Repetí la frase {n + 1}. Escucha cómo quedó.")


# ---------------- biblioteca

def lista_biblioteca(buscar="", solo_favoritos=False, elegido=None):
    fichas = biblioteca.listar(buscar, solo_favoritos)
    valor = elegido if any(f["id"] == elegido for f in fichas) else None
    return gr.update(choices=[(biblioteca.titulo(f), f["id"]) for f in fichas], value=valor)


def ver_audio(id):
    ficha = biblioteca.abrir(id) if id else None
    if not ficha or not os.path.exists(ficha["base"] + ".mp3"):
        return None, "", None, gr.update(visible=False)
    return (_copia(ficha["base"] + ".mp3"), ficha.get("texto", ""),
            [_copia(r) for r in biblioteca.archivos(ficha)], gr.update(visible=False))


def marcar_favorito(id, buscar, solo_favoritos):
    if not biblioteca.favorito(id):
        raise gr.Error("Elige un audio de la lista.")
    return lista_biblioteca(buscar, solo_favoritos, id)


def usar_texto(id):
    """Lleva el texto de un audio anterior a la pestaña Crear."""
    ficha = biblioteca.abrir(id) if id else None
    if not ficha:
        raise gr.Error("Elige un audio de la lista.")
    return ficha.get("texto", ""), gr.update(selected="crear")


def pedir_borrar_audio(id):
    if not biblioteca.abrir(id):
        raise gr.Error("Elige un audio de la lista.")
    return gr.update(visible=True)


def borrar_audio(id, buscar, solo_favoritos):
    biblioteca.borrar(id)
    gr.Info("Audio borrado")
    return lista_biblioteca(buscar, solo_favoritos), gr.update(visible=False)


# ---------------- administrar voces

def ver_voz(nombre):
    if not nombre or nombre not in voces.lista():
        return None, "", ""
    audio, texto = voces.abrir(nombre)
    return _copia(audio), informe_calidad(audio), nombre


def renombrar_voz(nombre, nuevo):
    if not nombre:
        raise gr.Error("Elige primero una voz.")
    try:
        nuevo = voces.renombrar(nombre, nuevo)
    except ValueError as e:
        raise gr.Error(str(e))
    gr.Info(f"Ahora se llama «{nuevo}»")
    return gr.update(choices=voces.lista(), value=nuevo)


def respaldar_voces():
    try:
        return exportar_voces(voces, os.path.join(_salida(), "mis_voces.zip"))
    except ValueError as e:
        raise gr.Error(str(e))


def traer_voces(archivo):
    if not archivo:
        return gr.skip()
    try:
        cuantas = importar_voces(voces, archivo)
    except ValueError as e:
        raise gr.Error(str(e))
    gr.Info(f"Se agregaron {cuantas} voz/voces")
    return gr.update(choices=voces.lista(), value=voces.reciente())


def listas_de_voces():
    """Pone al día las listas de la pestaña Crear cuando cambian las voces."""
    return gr.update(choices=voces.lista(), value=voces.reciente()), gr.update(choices=voces.lista(), value=None)


# ---------------- herramientas

def _salida():
    """Carpeta temporal nueva para lo que producen las herramientas."""
    os.makedirs(TEMP, exist_ok=True)
    return tempfile.mkdtemp(dir=TEMP)


def _herramienta(funcion, *datos):
    tocar()
    uso["ocupado"] = True
    try:
        return funcion(*datos)
    except ValueError as e:
        raise gr.Error(str(e))
    finally:
        uso.update(ultimo=time.time(), ocupado=False)


def a_texto(archivo):
    if not archivo:
        raise gr.Error("Sube un audio o un video.")

    def hacer():
        carpeta = _salida()
        wav = os.path.join(carpeta, "audio.wav")
        preparar = ["-i", archivo, "-vn", "-ac", "1", "-ar", "16000", wav]
        _ffmpeg(preparar)
        texto, trozos = modelos.detallar(wav)
        nombre = nombre_archivo(os.path.splitext(os.path.basename(archivo))[0]) or "transcripcion"
        txt = os.path.join(carpeta, nombre + ".txt")
        with open(txt, "w", encoding="utf-8") as f:
            f.write(texto + "\n")
        return texto, [txt, subtitulos_de(trozos, os.path.join(carpeta, nombre + ".srt"))]

    return _herramienta(hacer)


def limpiar_archivo(archivo):
    if not archivo:
        raise gr.Error("Sube un audio o un video.")
    return _herramienta(limpiar_audio, archivo, os.path.join(_salida(), "limpio.mp3"))


def unir_archivos(archivos, pausa):
    return _herramienta(unir, archivos, os.path.join(_salida(), "unido.mp3"), pausa)


def convertir_archivo(archivo, formato):
    if not archivo:
        raise gr.Error("Sube un audio o un video.")
    return _herramienta(convertir, archivo, os.path.join(_salida(), "convertido"), formato)


def codigo_qr(direccion):
    import qrcode

    return qrcode.make(direccion).get_image().convert("RGB")


def enlace_movil():
    """El enlace público como código QR, para abrir la app en el celular."""
    direccion = getattr(web, "share_url", None)
    if not direccion:
        return None, "El código QR aparece cuando la app está abierta con su enlace `gradio.live`."
    return codigo_qr(direccion), f"**Tu enlace:** {direccion}\n\nEntra con el mismo usuario y contraseña."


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
    return gr.update(choices=voces.lista(), value=nombre.strip(), visible=True)


def cartel(modo, nombre=None, muestra=None):
    """Dice sin lugar a dudas qué voz se va a usar."""
    if modo == VARIAS:
        return "👥 **Varias voces:** cada línea usa la voz del nombre que lleva delante."
    if not muestra:
        falta = "elige una voz de la lista" if modo == GUARDADA else "graba o sube tu voz"
        return f"⚠️ Todavía no hay voz: {falta}."
    quien = f"«{nombre}»" if modo == GUARDADA else "la que acabas de grabar o subir"
    return f"✅ **Voz que se va a usar:** {quien}"


def elegir_voz(nombre):
    """Devuelve (muestra, texto de la muestra, cartel, reproductor)."""
    if not nombre or nombre not in voces.lista():
        return None, "", cartel(GUARDADA), None
    audio, texto = voces.abrir(nombre)
    return audio, texto, cartel(GUARDADA, nombre, audio), _copia(audio)


def cambiar_modo(modo, nombre, nueva):
    """Muestra solo lo del modo elegido y activa la voz que le toca."""
    zonas = [gr.update(visible=modo == m) for m in (NUEVA, GUARDADA, VARIAS)]
    escucha = None
    if modo == GUARDADA:
        nombre = nombre if nombre in voces.lista() else voces.reciente()
        muestra, texto, aviso, escucha = elegir_voz(nombre)
    elif modo == NUEVA:
        muestra, texto = nueva
        aviso = cartel(NUEVA, muestra=muestra)
    else:
        muestra, texto, aviso = None, "", cartel(VARIAS)
    return (*zonas, muestra, texto, aviso, escucha, gr.update(choices=voces.lista(), value=nombre if nombre in voces.lista() else None))


def al_grabar(archivo, desde, quitar_ruido):
    muestra, texto, aviso = nueva_muestra(archivo, desde, quitar_ruido)
    if archivo:
        try:
            aviso += "\n\n" + informe_calidad(archivo)
        except ValueError:
            traceback.print_exc()
    return muestra, texto, aviso, (muestra, texto), cartel(NUEVA, muestra=muestra)


def agregar_linea(nombre, texto):
    """En «Varias voces»: añade al texto una línea que dirá esa voz."""
    if not nombre:
        return gr.skip(), gr.skip()
    antes = (texto or "").rstrip()
    return (f"{antes}\n{nombre}: " if antes else f"{nombre}: "), gr.update(value=None)


def pedir_borrado(nombre):
    if not nombre:
        raise gr.Error("Elige primero la voz que quieres borrar.")
    return gr.update(visible=True, value=f"Sí, borrar «{nombre}» para siempre")


def borrar_voz(nombre):
    if nombre:
        voces.borrar(nombre)
        gr.Info(f"Voz «{nombre}» borrada")
    return gr.update(choices=voces.lista(), value=voces.reciente()), gr.update(visible=False)


def voces_al_dia():
    """Al abrir o recargar la web: las voces que hay ahora en tu Drive."""
    lista = voces.lista()
    modo = GUARDADA if lista else NUEVA
    return gr.update(value=modo), gr.update(choices=lista, value=voces.reciente()), gr.update(choices=lista, value=None)


with gr.Blocks(title="AP Voces") as web:
    gr.HTML(PORTADA)
    muestra = gr.State(None)          # la voz que se va a usar
    nueva = gr.State((None, ""))      # la última grabada o subida
    original, preparado = gr.State(""), gr.State("")
    al_abrir = GUARDADA if voces.lista() else NUEVA

    with gr.Tabs(selected="crear") as pestanas:
        with gr.Tab("✨ Crear", id="crear"):

            with gr.Column(variant="panel", elem_classes="paso"):
                gr.Markdown("## 1 · La voz")
                modo = gr.Radio([NUEVA, GUARDADA, VARIAS], value=al_abrir, show_label=False)
                with gr.Column(visible=al_abrir == NUEVA) as zona_nueva:
                    tono = gr.Radio(list(LECTURAS), value="Natural",
                                    label="¿Con qué tono quieres que suene? Graba leyendo esto con ese sentimiento")
                    lectura = gr.Markdown(f"> {LECTURAS['Natural']}")
                    subida = gr.Audio(sources=["microphone", "upload"], type="filepath",
                                      label="Graba o sube unos 10 segundos (una sola persona, sin música)")
                    estado = gr.Markdown()
                    with gr.Row(equal_height=True):
                        nombre_voz = gr.Textbox(value="Mi voz", label="Ponle nombre (ej. Yo alegre, Mamá, Narrador)", scale=3)
                        b_guardar = gr.Button("💾 Guardar en Mis voces", scale=2)
                with gr.Column(visible=al_abrir == GUARDADA) as zona_guardada:
                    elegida = gr.Radio(voces.lista(), value=voces.reciente(), label="Toca la voz que quieres usar")
                    escucha = gr.Audio(label="Así suena su muestra", type="filepath", interactive=False)
                    b_borrar = gr.Button("🗑️ Borrar esta voz", size="sm")
                    b_confirmar = gr.Button("Sí, borrar", visible=False, variant="stop", size="sm")
                with gr.Column(visible=False) as zona_varias:
                    gr.Markdown("Para conversaciones o para cambiar de tono a media lectura. Guarda primero cada voz "
                                "en «Voz nueva», luego toca un nombre aquí para añadir su línea y escribe lo que dice.")
                    turno = gr.Radio(voces.lista(), value=None, label="Añadir una línea de…")
                voz_activa = gr.Markdown(elem_id="voz_activa")
                permiso = gr.Checkbox(label="Las voces que uso son mías o tengo permiso de esas personas")

            with gr.Column(variant="panel", elem_classes="paso"):
                gr.Markdown("## 2 · Lo que va a decir")
                plantilla = gr.Dropdown(list(PLANTILLAS), value=None, label="¿Sin ideas? Empieza con una plantilla")
                texto = gr.Textbox(show_label=False, lines=8,
                                   placeholder="Pega aquí tu poema, cuento, anuncio o lo que quieras.")
                cuenta = gr.Markdown(contador(""))
                estilo = gr.Radio([AUTOMATICO, *ESTILOS], value=AUTOMATICO, label="¿Cómo se lee?")

            with gr.Column(variant="panel", elem_classes="paso"):
                gr.Markdown("## 3 · Tu audio")
                with gr.Accordion("🎚️ Efectos, formatos, música y video", open=False):
                    efecto = gr.Radio(list(EFECTOS), value="Ninguno", label="Efecto de la voz")
                    formatos = gr.CheckboxGroup(list(FORMATOS), label="Descargar también como")
                    musica = gr.Audio(type="filepath", label="Música de fondo (baja sola cuando hablas)")
                    vol_musica = gr.Slider(0.05, 0.6, value=0.15, step=0.05, label="Volumen de la música")
                    con_video = gr.Checkbox(label="Crear también un video con ondas y subtítulos")
                    forma_video = gr.Radio(list(VIDEOS), value=next(iter(VIDEOS)), label="Forma del video")
                    imagen = gr.Image(type="filepath", label="Imagen de fondo del video (opcional)")
                b_generar = gr.Button("🔊 Generar audio", variant="primary", size="lg", elem_id="generar")
                info = gr.Markdown()
                resultados = [gr.Audio(label=f"Audio {i + 1}", type="filepath", visible=i == 0) for i in range(3)]
                descargas = gr.File(file_count="multiple", label="Descargar (MP3, subtítulos y lo que hayas pedido)")
                with gr.Column(visible=False) as zona_arreglo:
                    frase = gr.Dropdown([], label="🔁 ¿Una frase salió mal? Elígela y repite solo esa")
                    b_frase = gr.Button("Repetir solo esa frase")

            with gr.Accordion("⚙️ Opciones avanzadas (no hace falta tocar nada)", open=False):
                gr.Markdown("### Lectura")
                idioma = gr.Dropdown([AUTOMATICO, *IDIOMAS], value=AUTOMATICO, label="Idioma")
                archivo_texto = gr.File(label="Cargar el texto desde un archivo (.txt)", file_types=[".txt", ".md"],
                                        type="filepath")
                with gr.Row():
                    b_preparar = gr.Button("✨ Ver cómo queda el texto")
                    b_original = gr.Button("↩ Volver a mi texto")
                con_ia = gr.Checkbox(value=True, label="Que la IA ordene el texto antes de leerlo (no cambia tus palabras)")
                sin_comas = gr.Checkbox(value=True, label="Quitar las comas al leer (desmárcalo si suena muy corrido)")
                with gr.Row():
                    velocidad = gr.Slider(0.8, 1.25, value=1.0, step=0.05, label="Velocidad (1 = la del estilo)")
                    versiones = gr.Slider(1, 3, value=1, step=1, label="Versiones para elegir")

                gr.Markdown("### La muestra")
                texto_muestra = gr.Textbox(label="Lo que dice la muestra (se escribe solo)", lines=3)
                video_muestra = gr.File(label="Sacar la voz de un video (MP4, MOV…)", file_types=["video"], type="filepath")
                desde = gr.Number(value=0, label="Empezar en el segundo")
                quitar_ruido = gr.Checkbox(label="Forzar la limpieza de ruido (ya se hace sola si lo detecta)")
                b_rehacer = gr.Button("Volver a preparar la muestra")

                gr.Markdown("### Calidad")
                modelo = gr.Radio(list(MODELOS_VOZ), value=next(iter(MODELOS_VOZ)), label="Modelo")
                revisar = gr.Checkbox(value=True, label="Revisar que diga bien el texto y repetir lo que salga mal")
                solo_timbre = gr.Checkbox(label="Copiar solo el timbre (si tu muestra tiene titubeos o muletillas)")
                with gr.Row():
                    expresividad = gr.Slider(0.5, 1.2, value=0.9, step=0.05, label="Expresividad (0.9 = la del estilo)")
                    semilla = gr.Number(value=-1, precision=0, label="Semilla (-1 = distinta)")
                diccionario = gr.Textbox(value=leer_diccionario(), lines=3, label="Cómo se pronuncia (una por línea)",
                                         placeholder="Nike = Naiki\nWiFi = guaifai")

                gr.Markdown("### Guardado y publicación")
                with gr.Row():
                    nombre = gr.Textbox(label="Nombre del audio (si lo dejas vacío, usa el inicio del texto)")
                    carpeta = gr.Textbox(value=CARPETA_POR_DEFECTO, label="Carpeta de tu Drive donde se guarda")
                por_parrafos = gr.Checkbox(label="Cada línea es un audio aparte (para hacer muchos de una vez)")
                parejo = gr.Checkbox(value=True, label="Igualar el volumen (como en redes)")

        with gr.Tab("📁 Biblioteca", id="biblioteca") as tab_biblioteca:
            with gr.Row():
                buscar = gr.Textbox(label="Buscar por texto, voz o nombre", scale=4)
                solo_favoritos = gr.Checkbox(label="Solo ⭐ favoritos", scale=1)
            guardados = gr.Dropdown([], label="Tus audios (los más nuevos primero)")
            oir_guardado = gr.Audio(label="Escuchar", type="filepath", interactive=False)
            texto_guardado = gr.Textbox(label="Texto", lines=4, interactive=False)
            with gr.Row():
                b_favorito = gr.Button("⭐ Favorito")
                b_reusar = gr.Button("✏️ Usar este texto otra vez", variant="primary")
                b_tirar = gr.Button("🗑️ Borrar")
            b_tirar_si = gr.Button("Sí, borrar este audio para siempre", visible=False, variant="stop")
            archivos_guardado = gr.File(file_count="multiple", label="Descargar")
            with gr.Accordion("Todos los archivos de la carpeta", open=False):
                anteriores = gr.File(file_count="multiple", label="Archivos")
                b_ver = gr.Button("🔄 Ver los archivos")

        with gr.Tab("🎭 Voces", id="voces") as tab_voces:
            voz_admin = gr.Dropdown(voces.lista(), value=None, label="Elige una voz")
            oir_voz = gr.Audio(label="Su muestra", type="filepath", interactive=False)
            calidad = gr.Markdown()
            with gr.Row(equal_height=True):
                nuevo_nombre = gr.Textbox(label="Cambiarle el nombre", scale=3)
                b_renombrar = gr.Button("✏️ Renombrar", scale=1)
            gr.Markdown("### Respaldo\nGuarda todas tus voces en un archivo, o trae las de otra cuenta. "
                        "El archivo contiene voces reales: no lo compartas con desconocidos.")
            b_respaldo = gr.Button("📦 Descargar mis voces")
            respaldo = gr.File(label="Tu respaldo")
            traer = gr.File(label="Importar un respaldo (.zip)", file_types=[".zip"], type="filepath")

        with gr.Tab("🧰 Herramientas", id="herramientas"):
            with gr.Accordion("📝 Audio o video → texto y subtítulos", open=True):
                para_texto = gr.File(label="Sube un audio o video", file_types=["audio", "video"], type="filepath")
                b_texto = gr.Button("Transcribir", variant="primary")
                transcrito = gr.Textbox(label="Texto", lines=6)
                archivos_texto = gr.File(file_count="multiple", label="Descargar .txt y .srt")
            with gr.Accordion("🧽 Limpiar ruido e igualar volumen", open=False):
                para_limpiar = gr.File(label="Sube un audio o video", file_types=["audio", "video"], type="filepath")
                b_limpiar = gr.Button("Limpiar")
                limpio = gr.Audio(label="Resultado", type="filepath", interactive=False)
            with gr.Accordion("🔗 Unir varios audios en uno", open=False):
                para_unir = gr.File(label="Sube dos o más audios, en orden", file_count="multiple",
                                    file_types=["audio"], type="filepath")
                pausa_union = gr.Slider(0, 3, value=0.5, step=0.1, label="Silencio entre audios (segundos)")
                b_unir = gr.Button("Unir")
                unido = gr.Audio(label="Resultado", type="filepath", interactive=False)
            with gr.Accordion("📲 Convertir para WhatsApp o iPhone", open=False):
                para_convertir = gr.File(label="Sube un audio o video", file_types=["audio", "video"], type="filepath")
                formato_salida = gr.Radio(list(FORMATOS), value=next(iter(FORMATOS)), show_label=False)
                b_convertir = gr.Button("Convertir")
                convertido = gr.File(label="Resultado")

        with gr.Tab("📱 Ayuda", id="ayuda") as tab_ayuda:
            gr.Markdown("### Ábrelo en tu celular\nEscanea el código con la cámara.")
            qr = gr.Image(show_label=False, interactive=False, height=260)
            enlace = gr.Markdown()
            gr.Markdown(
                "### Para que tu voz salga idéntica\n"
                "- Graba de 7 a 15 segundos en un cuarto sin eco, con el micrófono a un palmo.\n"
                "- Habla **con el mismo sentimiento** que quieres en el resultado.\n"
                "- Guarda una voz por tono: «Yo alegre», «Yo serio», «Yo cuentacuentos».\n\n"
                "### Trucos al escribir\n"
                "- `[pausa 2]` deja dos segundos de silencio.\n"
                "- Una línea en blanco separa estrofas.\n"
                "- Si pronuncia mal una palabra, corrígela en «Cómo se pronuncia».\n\n"
                "### Uso responsable\n"
                "Usa solo tu voz o la de quien te dio permiso, y no la uses para hacerte pasar por nadie.")
    b_apagar = gr.Button("⏻ Apagar Colab (para no gastar unidades)", variant="stop")

    zonas = [zona_nueva, zona_guardada, zona_varias, muestra, texto_muestra, voz_activa, escucha, elegida]
    modo.change(cambiar_modo, [modo, elegida, nueva], zonas)
    elegida.input(elegir_voz, elegida, [muestra, texto_muestra, voz_activa, escucha]).then(
        lambda: gr.update(visible=False), None, b_confirmar)
    tono.change(lambda t: f"> {LECTURAS[t]}", tono, lectura)

    salida_muestra = [muestra, texto_muestra, estado, nueva, voz_activa]
    subida.change(al_grabar, [subida, desde, quitar_ruido], salida_muestra)
    video_muestra.change(al_grabar, [video_muestra, desde, quitar_ruido], salida_muestra).then(
        lambda: NUEVA, None, modo)
    b_rehacer.click(lambda v, a, d, l: al_grabar(v or a, d, l), [video_muestra, subida, desde, quitar_ruido],
                    salida_muestra).then(lambda: NUEVA, None, modo)
    texto_muestra.input(lambda t, m, n: (m, t) if m == n[0] else n, [texto_muestra, muestra, nueva], nueva)

    b_guardar.click(guardar_voz, [nombre_voz, muestra, texto_muestra, permiso], elegida).success(
        lambda: GUARDADA, None, modo).then(lambda: gr.update(choices=voces.lista(), value=None), None, turno)
    b_borrar.click(pedir_borrado, elegida, b_confirmar)
    b_confirmar.click(borrar_voz, elegida, [elegida, b_confirmar]).then(
        lambda: GUARDADA if voces.lista() else NUEVA, None, modo).then(
        cambiar_modo, [modo, elegida, nueva], zonas).then(
        lambda: gr.update(choices=voces.lista(), value=None), None, turno)
    turno.input(agregar_linea, [turno, texto], [texto, turno])
    web.load(voces_al_dia, None, [modo, elegida, turno]).then(cambiar_modo, [modo, elegida, nueva], zonas)

    b_generar.click(generar, [muestra, texto_muestra, texto, idioma, modelo, versiones, velocidad, semilla,
                              carpeta, nombre, por_parrafos, permiso, solo_timbre, expresividad, revisar,
                              diccionario, parejo, musica, vol_musica, con_video, imagen, estilo, con_ia, sin_comas,
                              preparado, formatos, efecto, forma_video],
                    [*resultados, descargas, anteriores, info]).success(frases_del_ultimo, None, [frase, zona_arreglo])
    b_frase.click(rehacer_frase, frase, [*resultados, descargas, info])

    plantilla.input(lambda p: PLANTILLAS.get(p) or gr.skip(), plantilla, texto)
    for cambia in (texto.change, estilo.change, velocidad.change):
        cambia(lambda t, e, v: contador(t, v * (ESTILOS[e][2] if e in ESTILOS else 1.0)),
               [texto, estilo, velocidad], cuenta)

    filtros = [buscar, solo_favoritos, guardados]
    tab_biblioteca.select(lista_biblioteca, filtros, guardados)
    buscar.change(lista_biblioteca, filtros, guardados)
    solo_favoritos.change(lista_biblioteca, filtros, guardados)
    guardados.change(ver_audio, guardados, [oir_guardado, texto_guardado, archivos_guardado, b_tirar_si])
    b_favorito.click(marcar_favorito, [guardados, buscar, solo_favoritos], guardados)
    b_reusar.click(usar_texto, guardados, [texto, pestanas])
    b_tirar.click(pedir_borrar_audio, guardados, b_tirar_si)
    b_tirar_si.click(borrar_audio, [guardados, buscar, solo_favoritos], [guardados, b_tirar_si])

    tab_voces.select(lambda v: gr.update(choices=voces.lista(), value=v if v in voces.lista() else None),
                     voz_admin, voz_admin)
    voz_admin.change(ver_voz, voz_admin, [oir_voz, calidad, nuevo_nombre])
    b_renombrar.click(renombrar_voz, [voz_admin, nuevo_nombre], voz_admin).success(
        listas_de_voces, None, [elegida, turno]).then(cambiar_modo, [modo, elegida, nueva], zonas)
    b_respaldo.click(respaldar_voces, None, respaldo)
    traer.upload(traer_voces, traer, voz_admin).success(
        listas_de_voces, None, [elegida, turno]).then(cambiar_modo, [modo, elegida, nueva], zonas)

    b_texto.click(a_texto, para_texto, [transcrito, archivos_texto])
    b_limpiar.click(limpiar_archivo, para_limpiar, limpio)
    b_unir.click(unir_archivos, [para_unir, pausa_union], unido)
    b_convertir.click(convertir_archivo, [para_convertir, formato_salida], convertido)
    tab_ayuda.select(enlace_movil, None, [qr, enlace])
    b_ver.click(historial, carpeta, anteriores)
    archivo_texto.change(subir_texto, archivo_texto, texto)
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
    web.queue().launch(**APARIENCIA, share=True, auth=acceso, allowed_paths=[TEMP], show_error=True, prevent_thread_lock=True)
    if web.share_url:
        import qrcode

        codigo = qrcode.QRCode(border=2)
        codigo.add_data(web.share_url)
        print("\nEscanea para abrirlo en tu celular:", flush=True)
        codigo.print_ascii(invert=True)
        print(web.share_url, flush=True)
    minutos = float(os.environ.get("APAGAR_SIN_USO_MIN", "0"))
    uso["ultimo"] = time.time()
    while not apagar.wait(20):
        if minutos and not uso["ocupado"] and time.time() - uso["ultimo"] > minutos * 60:
            print(f"Sin uso por {minutos:.0f} minutos: apagando Colab.", flush=True)
            break
    open(MARCA_APAGAR, "w").close()
    time.sleep(3)  # que la web alcance a mostrar el aviso
    web.close()
