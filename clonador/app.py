"""Clonador de voz: sube una muestra, escribe lo que quieras y se escucha con esa voz."""
import contextvars
import hashlib
import inspect
import os
import queue
import secrets
import shutil
import tempfile
import threading
import time
import traceback
import wave
import zipfile

import gradio as gr
import numpy as np

from emocion import (EMOCIONES, INSTRUCCIONES, SONIDOS, detectar_emocion, leer_emociones, leer_sonido, mensajes_emocion,
                     preparar_sonido, semejanza)
from iconos import CSS_ICONOS
from talleres import IDIOMAS_ENTRENO, Entrenamiento, actuar
from logica import (AUTOMATICO, _ffmpeg, nombre_archivo, CARPETA_POR_DEFECTO, CODIGOS, ESTILOS, MODELOS_VOZ, OIDO, Voces,
                    editor_elegido, gpu_grande,
                    carpeta_destino, detectar_estilo, detectar_idioma, dice_signos, guardar_audio, guardar_subtitulos, guion,
                    hacer_video, leer_numeros, limpiar, mensajes_editor, mismas_palabras, nombre_libre, parecido,
                    partir_texto, preparar_referencia, pronunciar, quitar_comas, recortar_silencio)
from extras import (EFECTOS, FORMATOS, PLANTILLAS, VIDEOS, Biblioteca, ajustar_audiolibro, aplicar_efecto, medir_volumen, contador, convertir,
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

NUEVA, GUARDADA, VARIAS, COMPARAR = "Voz nueva", "Mis voces", "Conversación", "Hasta 5 voces"
MAX_AUDIOS = 5
# nivel: (modelo, revisar, tomas por frase, ordenar con IA)
NIVELES = {"Rápido": ("Rápido (0.6B)", False, 1, False), "Equilibrado": ("Calidad (1.7B)", True, 1, True),
           "Máxima calidad": ("Calidad (1.7B)", True, 3, True)}
VOLUMENES = {"Redes y pódcast": True, "Audiolibro": "audiolibro", "Sin ajustar": False}
ciego = {}  # la prueba a ciegas en curso
MARCAS = {"Risa": "jajaja", "Suspiro": "[suspiro]", "Pausa": "[pausa 1]",
          **{e.capitalize(): f"[{e}]" for e in EMOCIONES}}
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
TEMA = gr.themes.Base(primary_hue="indigo", neutral_hue="zinc", radius_size="md",
                      font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])
ESTILO_WEB = """
.gradio-container { width: 100% !important; max-width: 760px !important; margin: 0 auto !important; min-width: 0; }
#portada { display: flex; align-items: center; gap: 12px; padding: 8px 2px 14px;
           border-bottom: 1px solid var(--border-color-primary); }
#portada .logo { font-weight: 700; font-size: .95rem; width: 38px; height: 38px; border-radius: 10px; flex: none;
                 display: grid; place-items: center; border: 1px solid var(--body-text-color); }
#portada h1 { margin: 0; font-size: 1.25rem; font-weight: 600; letter-spacing: -.01em; }
#portada p { margin: 0; font-size: .85rem; color: var(--body-text-color-subdued); }
.paso { padding: 16px !important; border-radius: 12px !important; background: transparent !important;
        border: 1px solid var(--border-color-primary) !important; box-shadow: none !important; }
.paso h2 { font-size: .8rem; font-weight: 600; text-transform: uppercase; letter-spacing: .08em;
           color: var(--body-text-color-subdued); }
button[role="tab"] { font-weight: 500 !important; }
#generar { font-size: 1.05rem; padding: 13px; }
footer { display: none !important; }
""" + CSS_ICONOS
PORTADA = ("<div id='portada'><div class='logo'>AP</div><div><h1>AP Voces</h1>"
           "<p>Tu voz, tus guiones y tus audios.</p></div></div>")
APARIENCIA = {"theme": TEMA, "css": ESTILO_WEB}
apagar = threading.Event()
uso = {"ultimo": time.time(), "ocupado": False}
entreno = Entrenamiento(RAIZ)


def libre():
    """El entrenamiento necesita toda la GPU: mientras dura no se usa nada más."""
    if entreno.activo():
        raise gr.Error("Se está entrenando tu voz. Espera a que termine (mira la pestaña Entrenar).")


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

    def soltar(self):
        """Saca los modelos de la GPU para dejarle sitio a otro proceso."""
        self._voz = self._oido = self._editor = self.cual = None
        try:
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()
        except ImportError:
            pass

    def oido(self):
        libre()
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
            repo, version = editor_elegido()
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
            if not gpu_grande():  # con memoria de sobra se queda listo en la GPU
                modelo.to("cpu")
                torch.cuda.empty_cache()

    def cargar_editor(self):
        self.editar([{"role": "user", "content": "hola"}])

    def huella(self, audio, frecuencia):
        """Los rasgos de la voz de un audio, para medir cuánto se parece a tu muestra."""
        if self._voz is None or frecuencia != 24000:
            return None
        import torch

        with torch.no_grad():
            h = self._voz.model.model.extract_speaker_embedding(np.asarray(audio, dtype=np.float32), 24000)
        return h.float().cpu().numpy()

    def detallar(self, ruta):
        """Texto y trozos con tiempos de cualquier audio."""
        r = self.oido()(ruta, return_timestamps=True)
        return r["text"].strip(), r.get("chunks", [])

    def transcribir(self, ruta):
        return self.oido()(ruta, return_timestamps=True)["text"].strip()

    sin_instrucciones = False  # si el motor las rechaza, no se insiste

    def acepta_instruccion(self, cual, texto_muestra):
        return not (self.normal or self.sin_instrucciones) and "1.7B" in cual and bool(texto_muestra)

    def hablar(self, cual, texto, idioma, muestra, texto_muestra, semilla, expresividad=0.9, instruccion=None):
        """Con la transcripción copia timbre, acento y forma de hablar; sin ella, solo el timbre."""
        import torch

        motor = self.voz(cual)
        torch.manual_seed(semilla)
        # tope según el largo del texto: evita que el modelo se quede hablando sin parar
        opciones = {"max_new_tokens": max(150, min(2048, 80 + 2 * len(texto))), "temperature": float(expresividad)}
        if instruccion and self.acepta_instruccion(cual, texto_muestra):
            try:
                audios, frecuencia = motor.generate_voice_clone(
                    text=texto, language=idioma, ref_audio=muestra, ref_text=texto_muestra,
                    xvec_only=False, instruct=instruccion, **opciones,
                )
                return audios[0], frecuencia
            except Exception:
                traceback.print_exc()
                self.sin_instrucciones = True
                torch.manual_seed(semilla)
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
    if gpu_grande():
        modelos.cargar_editor()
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
    aviso = f"Muestra lista ({segundos:.0f} s). Ya puedes escribir tu texto."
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


def huella_de(audio=None, frecuencia=24000, ruta=None, cache={}):
    """Huella de un audio (o de un archivo de muestra); None si no se puede medir."""
    try:
        if ruta is None:
            return modelos.huella(audio, frecuencia)
        if ruta not in cache:
            with wave.open(ruta, "rb") as w:
                datos = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
                h = modelos.huella(datos, w.getframerate())
            if h is None:
                return None
            cache[ruta] = h
        return cache[ruta]
    except Exception:
        traceback.print_exc()
        return None


def mejor_toma(toma):
    """Primero que diga bien el texto; entre esas, la que más se parezca a tu voz."""
    nota, parecida = toma["nota"], toma["voz"]
    return (nota >= PARECIDO_MINIMO, parecida if parecida is not None else 0.0, nota)


def decir(modelo, frase, idioma, voz, semilla, expresividad, revisar, diccionario, sin_comas=False, tomas=1, instruccion=None):
    """Genera una frase: prueba las tomas pedidas, las escucha y se queda con la mejor."""
    codigo = CODIGOS.get(idioma)
    hablado = leer_numeros(pronunciar(frase, diccionario), codigo)
    if sin_comas:
        hablado = quitar_comas(hablado)
    if instruccion and not modelos.acepta_instruccion(modelo, voz[1]):
        instruccion = None
    # con instrucción se revisan también las frases cortas: es experimental y podría leerla
    escuchar = (revisar or tomas > 1) and len(hablado.split()) >= (4 if tomas == 1 and not instruccion else 2)
    maximo = max(tomas, 3 if escuchar else 1)
    referencia = huella_de(ruta=voz[0])
    mejor = None
    for intento in range(maximo):
        # si con la instrucción no dice bien el texto, el último intento va sin ella
        orden = instruccion if intento == 0 or intento < maximo - 1 else None
        audio, frecuencia = modelos.hablar(
            modelo, hablado, IDIOMAS[idioma], voz[0], voz[1], semilla + 100000 * intento, expresividad,
            **({"instruccion": orden} if orden else {})
        )
        audio = recortar_silencio(audio, frecuencia)
        nota = 1.0
        if escuchar:
            try:
                oido = modelos.oir(audio, frecuencia, IDIOMAS[idioma])
                nota = parecido(hablado, oido, codigo)
                if dice_signos(hablado, oido):  # dijo «coma» o algo así: se repite
                    nota *= 0.5
            except Exception:
                traceback.print_exc()
        parecida = semejanza(referencia, huella_de(audio, frecuencia)) if referencia is not None else None
        toma = dict(audio=audio, frecuencia=frecuencia, nota=nota, voz=parecida, instruccion=orden)
        if mejor is None or mejor_toma(toma) > mejor_toma(mejor):
            mejor = toma
        if intento + 1 >= tomas and mejor["nota"] >= PARECIDO_MINIMO:
            break
    return mejor, max(0, intento - (tomas - 1))


def sentir(frases, pedidas, con_ia):
    """Una emoción por frase: la que escribiste con [marca] o la que entiende la IA."""
    libres = [i for i, e in enumerate(pedidas) if e is None]
    if not libres:
        return list(pedidas)
    dichas = [detectar_emocion(frases[i]) for i in libres]
    if con_ia:
        try:
            textos = [frases[i] for i in libres]
            dichas = []
            for i in range(0, len(textos), 25):  # por tandas, para textos largos
                bloque = textos[i:i + 25]
                dichas += leer_emociones(modelos.editar(mensajes_emocion(bloque)), bloque)
        except Exception:
            traceback.print_exc()
            dichas = [detectar_emocion(frases[i]) for i in libres]
    final = list(pedidas)
    for i, emocion in zip(libres, dichas):
        final[i] = emocion
    return final


def generar(muestra, texto_muestra, texto, idioma, modelo, versiones, velocidad, semilla, carpeta, nombre,
            por_parrafos, permiso, solo_timbre=False, expresividad=0.9, revisar=True, diccionario="", parejo=True,
            musica=None, vol_musica=0.15, con_video=False, imagen=None, estilo=AUTOMATICO, con_ia=False,
            sin_comas=True, preparado="", formatos=None, efecto="Ninguno", forma_video=None,
            nivel=None, sentimiento=True, modo_voz=None, comparar=None, instruir=True, progress=gr.Progress(), al_vuelo=None):
    tocar()
    if not permiso:
        raise gr.Error("Marca que la voz es tuya o que tienes permiso de la persona.")
    tomas = 1
    parejo = VOLUMENES.get(parejo, parejo)
    if nivel:
        modelo, revisar, tomas, pide_ia = NIVELES[nivel]
        con_ia = con_ia and pide_ia
    comparadas = []
    if modo_voz == COMPARAR:
        comparadas = [v for v in (comparar or []) if v in voces.lista()][:MAX_AUDIOS]
        if not comparadas:
            raise gr.Error("Marca al menos una voz guardada para comparar.")
        muestra, versiones = None, 1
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
    guiones = []  # (partes, emoción pedida en cada parte)
    for t in textos:
        pedidas = []
        g = guion(t, guardadas, pausa_linea, pausa_estrofa,
                  seguir=muestra is None and not comparadas, emociones=pedidas)
        if g:
            guiones.append((g, pedidas))
    if not guiones:
        raise gr.Error("Escribe lo que quieres que diga.")
    usadas = {voz for g, _ in guiones for voz, _, _ in g}
    if None in usadas and not muestra and not comparadas:
        raise gr.Error("Falta la voz: graba una, elige una de «Mis voces» o, en «Conversación», "
                       "empieza la primera línea con el nombre de la voz.")

    def fijar(audio, dicho):
        # el nombre de la copia depende del contenido: así no se reutiliza una voz vieja
        with open(audio, "rb") as f:
            fija = os.path.join(TEMP, hashlib.sha1(f.read()).hexdigest()[:16] + ".wav")
        shutil.copy(audio, fija)
        return fija, "" if solo_timbre else (dicho or "").strip()

    # la voz sin nombre del texto: la tuya, o una por cada voz que se compara
    elencos = comparadas or [_nombre_guardado(muestra)]
    reparto = {v: fijar(*voces.abrir(v)) for v in usadas if v}
    if None in usadas and not comparadas:
        reparto[None] = fijar(muestra, texto_muestra)
    with open(DICCIONARIO, "w", encoding="utf-8") as f:
        f.write(diccionario or "")

    versiones = int(versiones)
    semilla = int(semilla) if semilla not in (None, "") and int(semilla) >= 0 else secrets.randbelow(10**6)
    # cada estilo trae su ritmo y expresividad; los controles solo lo suben o lo bajan
    velocidad = float(velocidad) * ESTILOS[elegido_estilo][2]
    expresividad = min(1.2, max(0.5, ESTILOS[elegido_estilo][3] * float(expresividad) / 0.9))
    donde = carpeta_destino(BASE, carpeta)
    total = sum(len(g) for g, _ in guiones) * versiones * len(elencos)
    hechos, repetidas, segundos = 0, 0, 0.0
    resultados, dudosas = [], []
    libre()
    uso["ocupado"] = True
    ultimos.clear()
    try:
        progress(0, desc="Preparando el modelo (la primera vez tarda)")
        modelos.voz(modelo)
        inicio = time.time()
        con_emocion = []  # la emoción que se entendió en cada frase (para contarlo)
        for n, (partes, pedidas) in enumerate(guiones, 1):
            pedido = f"{nombre.strip()}_{n}" if por_parrafos and (nombre or "").strip() else (nombre or "").strip()
            quienes = {voz or elencos[0] for voz, _, _ in partes} | set(comparadas)
            tiene = any(set(voces.extras(q)) - set(SONIDOS) for q in quienes if q)
            progress(hechos / total, desc="Entendiendo la emoción de cada frase")
            # la IA solo hace falta si hay muestras con emociones entre las que elegir
            emociones = sentir([f for _, f, _ in partes], pedidas,
                               bool(sentimiento and (tiene or (instruir and "1.7B" in modelo))))
            if sentimiento:
                con_emocion += [(f, e) for (_, f, _), e in zip(partes, emociones) if e not in ("normal", None)]
            else:
                emociones = [e if p else "normal" for e, p in zip(emociones, pedidas)]
            for quien in elencos:
                if comparadas:
                    reparto = {**reparto, None: fijar(*voces.abrir(quien))}
                for v in range(versiones):
                    plan, piezas, notas, frecuencia = [], [], [], 24000
                    for i, ((voz, frase, _), emocion) in enumerate(zip(partes, emociones)):
                        progress(hechos / total, desc=f"Generando parte {hechos + 1} de {total}")
                        dueno = voz or quien  # nombre de la voz guardada, si la tiene
                        clip = voces.extra(dueno, emocion) if emocion in SONIDOS else None
                        sentida = "alegre" if emocion == "risa" else emocion
                        guardada = voces.extra(dueno, sentida) if sentida in EMOCIONES else None
                        paso = dict(
                            muestra=fijar(*guardada) if guardada else reparto[voz],
                            clip=clip[0] if clip else None,
                            expresividad=min(1.2, max(0.5, expresividad + EMOCIONES.get(sentida, ("", 0))[1])),
                            semilla=semilla + 10000 * n + 1000 * v + i,
                            # la instrucción solo hace falta si no grabaste esa emoción
                            instruccion=INSTRUCCIONES.get(sentida) if instruir and not guardada else None,
                        )
                        if paso["clip"]:  # tu risa o tu suspiro de verdad
                            pieza, nota = leer_sonido(paso["clip"], piezas), dict(nota=1.0, voz=None, instruccion=None)
                        else:
                            if emocion == "suspiro":
                                frase = "ay"
                            toma, extra = decir(modelo, frase.strip("[]"), idioma, paso["muestra"], paso["semilla"],
                                                paso["expresividad"], revisar, diccionario, sin_comas, tomas,
                                                paso["instruccion"])
                            pieza, frecuencia = toma["audio"], toma["frecuencia"]
                            nota = dict(nota=toma["nota"], voz=toma["voz"], instruccion=toma["instruccion"])
                            repetidas += extra
                            if toma["nota"] < PARECIDO_MINIMO:
                                dudosas.append(frase)
                        plan.append(paso)
                        piezas.append(pieza)
                        notas.append(nota)
                        if al_vuelo:  # que se oiga ya, sin esperar a las demás
                            al_vuelo(pieza, frecuencia, partes[i][2])
                        hechos += 1
                    pide = f"{pedido}_v{v + 1}" if versiones > 1 and pedido else pedido
                    if comparadas:
                        pide = f"{pide or nombre_archivo(partes[0][1])}_{nombre_archivo(quien)}"
                    elegido = nombre_libre(donde, pide, partes[0][1])
                    trabajo = dict(
                        base=os.path.join(donde, elegido), piezas=piezas, partes=partes, frecuencia=frecuencia,
                        velocidad=velocidad, parejo=parejo, musica=musica, vol_musica=vol_musica, efecto=efecto,
                        formatos=list(formatos or []), con_video=con_video, imagen=imagen, forma_video=forma_video,
                        modelo=modelo, idioma=idioma, plan=plan, notas=notas, historia=[], revisar=revisar,
                        diccionario=diccionario, sin_comas=sin_comas, tomas=tomas,
                        quien=quien if comparadas else None,
                        ficha=dict(voz=quien if comparadas else _quienes(usadas, muestra), estilo=elegido_estilo,
                                   texto="\n".join(f"{q}: {f}" if q else f for q, f, _ in partes)
                                   if por_parrafos else escrito),
                    )
                    if con_video:
                        progress(hechos / total, desc="Creando el video")
                    wav, extras, duraron = _escribir_resultado(trabajo)
                    ultimos.append(trabajo)
                    segundos += duraron
                    resultados.append((wav, extras, trabajo["quien"]))
    finally:
        uso.update(ultimo=time.time(), ocupado=False)
    tardo = time.time() - inicio
    progress(1, desc="Listo")
    reproductores = [
        gr.update(value=_copia(resultados[i][0]), visible=True, label=resultados[i][2] or f"Audio {i + 1}")
        if i < len(resultados) else gr.update(value=None, visible=i == 0)
        for i in range(MAX_AUDIOS)
    ]
    descargas = [_copia(r) for _, extras, _ in resultados for r in extras]
    if len(resultados) > 1:
        paquete = os.path.join(TEMP, f"audios_{time.strftime('%H%M%S')}.zip")
        with zipfile.ZipFile(paquete, "w") as z:
            for ruta in descargas:
                z.write(ruta, os.path.basename(ruta))
        descargas.insert(0, paquete)

    modo = "copia completa" if texto_muestra or comparadas or any(t for _, t in reparto.values()) else "solo timbre"
    if solo_timbre:
        modo = "solo timbre"
    motor = " · motor normal (el acelerado falló, mira la celda de Colab)" if modelos.normal else ""
    mensaje = (f"**{len(resultados)} audio(s) guardados en `{os.path.relpath(donde, BASE)}`**\n\n"
               f"{segundos:.0f} s de audio en {tardo:.0f} s · {idioma.lower()} · estilo {elegido_estilo} · {modo} · semilla {semilla}{motor}")
    parecidas = [n["voz"] for t in ultimos for n in t["notas"] if n["voz"] is not None]
    if parecidas:
        mensaje += f"\n\nParecido con tu voz: {100 * max(0.0, float(np.mean(parecidas))):.0f} de 100."
    if con_emocion:
        mensaje += "\n\n**Cómo lo sentí:** " + " · ".join(
            f"«{f[:30]}» {e}" for f, e in con_emocion[:6])
    guiadas = sum(1 for t in ultimos for n in t["notas"] if n["instruccion"])
    if guiadas:
        mensaje += f"\n\n{guiadas} frase(s) con instrucción de emoción (experimental: escúchalas)."
    if parejo == "audiolibro":
        medio, pico = medir_volumen(resultados[0][0])
        mensaje += f"\n\nAudiolibro: volumen medio {medio:.1f} dB y pico {pico:.1f} dB."
    if aviso_ia:
        mensaje += "\n\n" + aviso_ia
    if repetidas:
        mensaje += f"\n\nLa revisión repitió {repetidas} vez/veces una parte que no salió bien."
    if dudosas:
        mensaje += "\n\n**Escucha estas partes, pueden no decir bien el texto:**\n" + "\n".join(
            f"- {d[:80]}" for d in dudosas[:5])
    return (*reproductores, descargas, historial(carpeta), mensaje)


def en_vivo(*args):
    """Genera y va soltando cada frase en cuanto está lista; al final entrega los archivos."""
    cola = queue.Queue()
    contexto = contextvars.copy_context()  # para que los avisos lleguen a quien lo pidió

    def soltar(pieza, frecuencia, pausa):
        silencio = np.zeros(int(frecuencia * pausa), np.float32)
        audio = np.concatenate([np.asarray(pieza, np.float32).reshape(-1), silencio])
        cola.put(("frase", (frecuencia, (np.clip(audio, -1, 1) * 32767).astype(np.int16))))

    def trabajar():
        try:
            cola.put(("fin", contexto.run(generar, *args, al_vuelo=soltar)))
        except BaseException as error:
            cola.put(("error", error))

    threading.Thread(target=trabajar, daemon=True).start()
    salidas = MAX_AUDIOS + 3  # reproductores, descargas, historial y mensaje
    while True:
        tipo, dato = cola.get()
        if tipo == "error":
            raise dato
        if tipo == "fin":
            yield (gr.skip(), *dato)
            return
        yield (dato, *[gr.skip()] * salidas)


# gradio mira los parámetros para saber dónde poner la barra de progreso
en_vivo.__signature__ = inspect.signature(generar).replace(
    parameters=[p for n, p in inspect.signature(generar).parameters.items() if n != "al_vuelo"])


def _nombre_guardado(muestra):
    """Nombre de la voz guardada que se está usando, o None si es una recién grabada."""
    if not muestra:
        return None
    return next((v for v in voces.lista() if voces.abrir(v)[0] == muestra), None)


def _quienes(usadas, muestra):
    """Nombre de las voces usadas, para la biblioteca."""
    nombres = sorted(v for v in usadas if v)
    if None in usadas:
        nombres.insert(0, _nombre_guardado(muestra) or "Voz nueva")
    return ", ".join(nombres)


def _escribir_resultado(t):
    """Arma los archivos de un resultado y lo anota en la biblioteca."""
    base, piezas, partes = t["base"], t["piezas"], t["partes"]
    if os.path.exists(base + ".mp3"):
        biblioteca.copiar(biblioteca.id_de(base))
    wav, mp3 = guardar_audio(piezas, t["frecuencia"], [p for _, _, p in partes], base, t["velocidad"], t["parejo"] is True,
                             t["musica"], t["vol_musica"])
    aplicar_efecto(wav, mp3, t["efecto"])
    if t["parejo"] == "audiolibro":
        ajustar_audiolibro(wav, mp3)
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


def _repetir(t, n, tomas, instruir=True):
    """Nueva toma de una frase. Devuelve la toma, o None si esa parte es un sonido tuyo."""
    paso, frase = t["plan"][n], t["partes"][n][1]
    if paso["clip"]:
        return None
    toma, _ = decir(t["modelo"], frase.strip("[]"), t["idioma"], paso["muestra"], secrets.randbelow(10**6),
                    paso["expresividad"], t["revisar"], t["diccionario"], t["sin_comas"], tomas,
                    paso["instruccion"] if instruir else None)
    return toma


def _poner(t, cambios):
    """Cambia las frases indicadas, guardando las de antes para poder deshacer."""
    t["historia"].append((list(t["piezas"]), list(t["notas"])))
    for n, toma in cambios.items():
        t["piezas"][n], t["frecuencia"] = toma["audio"], toma["frecuencia"]
        t["notas"][n] = dict(nota=toma["nota"], voz=toma["voz"], instruccion=toma["instruccion"])
    return _escribir_resultado(t)


def _salida_de(cambiados, aviso):
    """Actualiza solo los reproductores que cambiaron."""
    reproductores = [gr.update(value=_copia(cambiados[k][0]), visible=True) if k in cambiados else gr.skip()
                     for k in range(MAX_AUDIOS)]
    extras = [_copia(r) for _, lista in cambiados.values() for r in lista]
    return (*reproductores, extras or gr.skip(), aviso)


def rehacer_frase(eleccion, progress=gr.Progress()):
    """Vuelve a decir una sola frase y arma de nuevo el audio, sin repetir lo demás."""
    tocar()
    if not eleccion or not ultimos:
        raise gr.Error("Elige la frase que quieres repetir.")
    libre()
    i, n = (int(x) for x in eleccion.split(":"))
    uso["ocupado"] = True
    try:
        progress(0.2, desc="Repitiendo la frase")
        toma = _repetir(ultimos[i], n, ultimos[i]["tomas"])
        if toma is None:
            raise gr.Error("Esa parte es tu propio sonido grabado: cámbialo en la sección Voces.")
        progress(0.8, desc="Armando el audio")
        wav, extras, _ = _poner(ultimos[i], {n: toma})
    finally:
        uso.update(ultimo=time.time(), ocupado=False)
    return _salida_de({i: (wav, extras)}, f"Repetí la frase {n + 1}. Si prefieres la de antes, pulsa Deshacer.")


def mejorar_solo(progress=gr.Progress()):
    """Escucha el último resultado, repite las frases flojas y se queda solo con lo que salga mejor."""
    tocar()
    if not ultimos:
        raise gr.Error("Primero genera un audio.")
    libre()
    medidas = [n["voz"] for t in ultimos for n in t["notas"] if n["voz"] is not None]
    normal = float(np.median(medidas)) if medidas else 0.0
    flojas = [(i, n) for i, t in enumerate(ultimos) for n, nota in enumerate(t["notas"])
              if not t["plan"][n]["clip"]
              and (nota["nota"] < 0.95 or (nota["voz"] is not None and nota["voz"] < normal - 0.03))]
    if not flojas:
        return _salida_de({}, "Revisé el resultado y no encontré frases flojas.")
    cambios = {}
    uso["ocupado"] = True
    try:
        for k, (i, n) in enumerate(flojas):
            progress(k / len(flojas), desc=f"Mejorando frase {k + 1} de {len(flojas)}")
            antes = ultimos[i]["notas"][n]
            revisando = dict(ultimos[i], revisar=True)
            toma = _repetir(revisando, n, 2)
            if toma and mejor_toma(toma) > mejor_toma(antes):
                cambios.setdefault(i, {})[n] = toma
        cambiados = {}
        for i, nuevas in cambios.items():
            wav, extras, _ = _poner(ultimos[i], nuevas)
            cambiados[i] = (wav, extras)
    finally:
        uso.update(ultimo=time.time(), ocupado=False)
    mejoradas = sum(len(c) for c in cambios.values())
    return _salida_de(cambiados, f"Revisé {len(flojas)} frase(s) flojas y mejoré {mejoradas}. "
                      "Las demás ya eran la mejor toma, así que las dejé como estaban.")


def deshacer():
    """Vuelve al resultado anterior al último cambio."""
    for i, t in reversed(list(enumerate(ultimos))):
        if t["historia"]:
            piezas, notas = t["historia"].pop()
            t["piezas"], t["notas"] = piezas, notas
            wav, extras, _ = _escribir_resultado(t)
            return _salida_de({i: (wav, extras)}, "Volví a la versión anterior.")
    raise gr.Error("No hay ningún cambio que deshacer.")


def _a_wav(audio, frecuencia, nombre):
    ruta = os.path.join(TEMP, f"{nombre}_{time.time_ns()}.wav")
    with wave.open(ruta, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(frecuencia)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return ruta


def preparar_ciego(eleccion, progress=gr.Progress()):
    """Dos tomas de la misma frase, sin decir cuál es cuál: decide tu oído."""
    tocar()
    if not eleccion or not ultimos:
        raise gr.Error("Elige la frase que quieres comparar.")
    libre()
    i, n = (int(x) for x in eleccion.split(":"))
    t = ultimos[i]
    actual = dict(t["notas"][n], audio=t["piezas"][n], frecuencia=t["frecuencia"])
    uso["ocupado"] = True
    try:
        progress(0.3, desc="Preparando otra toma")
        # si la de ahora lleva instrucción, la otra va sin ella: así sabes si te gusta más
        otra = _repetir(t, n, 1, instruir=not actual["instruccion"])
    finally:
        uso.update(ultimo=time.time(), ocupado=False)
    if otra is None:
        raise gr.Error("Esa parte es tu propio sonido grabado: no hay otra toma que comparar.")
    par = [("la que ya tenías", actual), ("la nueva", otra)]
    if secrets.randbelow(2):
        par.reverse()
    ciego.clear()
    ciego.update(t=t, i=i, n=n, pieza=t["piezas"][n], par=par)
    a, b = (_a_wav(toma["audio"], toma["frecuencia"], f"toma_{letra}") for letra, (_, toma) in zip("AB", par))
    return gr.update(visible=True), a, b, "Escucha las dos y quédate con la que suene mejor."


def elegir_ciego(letra):
    """Aplica la toma elegida y cuenta cuál era."""
    t = ciego.get("t")
    if t is None or not any(t is u for u in ultimos) or t["piezas"][ciego["n"]] is not ciego["pieza"]:
        ciego.clear()
        raise gr.Error("Esa prueba ya no vale porque el audio cambió. Haz otra.")
    quien, toma = ciego["par"]["AB".index(letra)]
    i, n = ciego["i"], ciego["n"]
    ciego.clear()
    detalle = "con instrucción de emoción" if toma["instruccion"] else "sin instrucción de emoción"
    aviso = f"Elegiste {quien}, {detalle}."
    cambiados = {}
    if quien == "la nueva":
        wav, extras, _ = _poner(t, {n: toma})
        cambiados = {i: (wav, extras)}
        aviso += " Ya está en tu audio; puedes usar Deshacer."
    return (*_salida_de(cambiados, aviso), gr.update(visible=False))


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


def restaurar_copia(id):
    """Recupera la versión anterior de un audio de la biblioteca."""
    try:
        biblioteca.restaurar(id)
    except ValueError as e:
        raise gr.Error(str(e))
    gr.Info("Versión anterior recuperada")
    return ver_audio(id)


# ---------------- emociones de cada voz

def guion_emocion(clave):
    if clave in SONIDOS:
        return f"> {SONIDOS[clave]}"
    return f"> Lee esto sintiéndolo de verdad: «{EMOCIONES[clave][2]}»"


def lista_emociones(nombre):
    if not nombre or nombre not in voces.lista():
        return "Elige arriba una voz para añadirle emociones."
    hay = voces.extras(nombre)
    return "Guardadas en esta voz: " + (", ".join(hay) if hay else "ninguna todavía.")


def guardar_emocion(nombre, clave, archivo, permiso):
    tocar()
    if not nombre or nombre not in voces.lista():
        raise gr.Error("Elige primero una voz.")
    if not permiso:
        raise gr.Error("Marca que la voz es tuya o que tienes permiso de la persona.")
    if not archivo:
        raise gr.Error("Graba o sube el audio.")
    destino = os.path.join(_salida(), "emocion.wav")
    texto = ""
    try:
        if clave in SONIDOS:
            preparar_sonido(archivo, destino)
        else:
            preparar_referencia(archivo, destino)
            texto = modelos.transcribir(destino)
        voces.guardar_extra(nombre, clave, destino, texto)
    except ValueError as e:
        raise gr.Error(str(e))
    gr.Info(f"Guardé «{clave}» en «{nombre}»")
    return lista_emociones(nombre), None


def borrar_emocion(nombre, clave):
    voces.borrar_extra(nombre, clave)
    return lista_emociones(nombre)


def poner_marca(marca, texto):
    """Añade al final del texto una emoción, una risa o una pausa."""
    if not marca:
        return gr.skip(), gr.skip()
    antes = (texto or "").rstrip(" ")
    union = "" if not antes or antes.endswith("\n") else " "
    return f"{antes}{union}{MARCAS[marca]} ", gr.update(value=None)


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
        return "**Conversación:** cada línea usa la voz del nombre que lleva delante."
    if modo == COMPARAR:
        return "**Hasta 5 voces:** el mismo texto, un audio por cada voz marcada."
    if not muestra:
        falta = "elige una voz de la lista" if modo == GUARDADA else "graba o sube tu voz"
        return f"Todavía no hay voz: {falta}."
    quien = f"«{nombre}»" if modo == GUARDADA else "la que acabas de grabar o subir"
    return f"**Voz que se va a usar:** {quien}"


def elegir_voz(nombre):
    """Devuelve (muestra, texto de la muestra, cartel, reproductor)."""
    if not nombre or nombre not in voces.lista():
        return None, "", cartel(GUARDADA), None
    audio, texto = voces.abrir(nombre)
    return audio, texto, cartel(GUARDADA, nombre, audio), _copia(audio)


def cambiar_modo(modo, nombre, nueva):
    """Muestra solo lo del modo elegido y activa la voz que le toca."""
    zonas = [gr.update(visible=modo == m) for m in (NUEVA, GUARDADA, VARIAS)]
    comparando = gr.update(visible=modo == COMPARAR)
    escucha = None
    if modo == GUARDADA:
        nombre = nombre if nombre in voces.lista() else voces.reciente()
        muestra, texto, aviso, escucha = elegir_voz(nombre)
    elif modo == NUEVA:
        muestra, texto = nueva
        aviso = cartel(NUEVA, muestra=muestra)
    else:
        muestra, texto, aviso = None, "", cartel(modo)
    return (*zonas, muestra, texto, aviso, escucha, gr.update(choices=voces.lista(), value=nombre if nombre in voces.lista() else None), comparando)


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


def hacer_sitio(gigas):
    """Suelta los modelos solo si no cabe lo que viene."""
    try:
        import torch

        if torch.cuda.mem_get_info()[0] >= gigas * 1024 ** 3:
            return
    except (ImportError, AttributeError, RuntimeError):
        return
    modelos.soltar()


def actor(grabacion, voz, permiso, progress=gr.Progress()):
    tocar()
    libre()
    if not permiso:
        raise gr.Error("Marca que la voz es tuya o que tienes permiso de la persona.")
    if not grabacion:
        raise gr.Error("Graba o sube tu actuación.")
    if not voz:
        raise gr.Error("Elige una voz. Si no tienes, guárdala en la pestaña Crear.")
    uso["ocupado"] = True
    try:
        hacer_sitio(5)
        wav = actuar(grabacion, voces.abrir(voz)[0], lambda texto: progress(0.3, desc=texto))
        final_ = os.path.join(TEMP, f"actor_{nombre_archivo(voz)}_{int(time.time())}.wav")
        os.makedirs(TEMP, exist_ok=True)
        shutil.copy(wav, final_)
        mp3 = final_[:-4] + ".mp3"
        _ffmpeg(["-i", final_, "-b:a", "192k", "-metadata", "comment=Voz generada con IA", mp3])
        try:
            destino = os.path.join(BASE, "audios_actor")
            os.makedirs(destino, exist_ok=True)
            shutil.copy(mp3, destino)
        except OSError:
            traceback.print_exc()
            gr.Warning("No pude guardar la copia en tu carpeta; descárgala aquí.")
    except (RuntimeError, ValueError, OSError) as error:
        raise gr.Error(str(error))
    finally:
        uso.update(ultimo=time.time(), ocupado=False)
    return final_, [mp3, final_]


def entrenar(archivos, nombre, idioma, vueltas, guardar, permiso):
    tocar()
    libre()
    if not permiso:
        raise gr.Error("Marca que la voz es tuya o que tienes permiso de la persona.")
    if uso["ocupado"]:
        raise gr.Error("Espera a que termine lo que se está generando.")
    try:
        import torch

        if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            raise gr.Error("Para entrenar cambia la GPU a L4 o A100 (la T4 no sirve).")
    except ImportError:
        pass
    try:
        modelos.soltar()
        entreno.empezar(archivos, nombre, idioma, vueltas, guardar, al_terminar=tocar)
    except (ValueError, OSError) as error:
        raise gr.Error(str(error))
    return entreno.estado()


def voces_entrenadas(elegida_=None):
    lista = list(entreno.entrenadas())
    return gr.update(choices=lista, value=elegida_ if elegida_ in lista else (lista[-1] if lista else None))


def probar_entrenada(nombre, texto, idioma, progress=gr.Progress()):
    tocar()
    libre()
    if not (texto or "").strip():
        raise gr.Error("Escribe lo que quieres que diga.")
    uso["ocupado"] = True
    try:
        modelos.soltar()
        progress(0.3, desc="Diciendo la frase (tarda un poco)")
        return entreno.probar(nombre, texto, idioma)
    except (RuntimeError, ValueError, OSError) as error:
        raise gr.Error(str(error))
    finally:
        uso.update(ultimo=time.time(), ocupado=False)


with gr.Blocks(title="AP Voces") as web:
    gr.HTML(PORTADA)
    muestra = gr.State(None)          # la voz que se va a usar
    nueva = gr.State((None, ""))      # la última grabada o subida
    original, preparado = gr.State(""), gr.State("")
    al_abrir = GUARDADA if voces.lista() else NUEVA

    with gr.Tabs(selected="crear") as pestanas:
        with gr.Tab("Crear", id="crear", elem_id="t-crear"):

            with gr.Column(variant="panel", elem_classes="paso"):
                gr.Markdown("## 1 · La voz")
                modo = gr.Radio([NUEVA, GUARDADA, VARIAS, COMPARAR], value=al_abrir, show_label=False)
                with gr.Column(visible=al_abrir == NUEVA) as zona_nueva:
                    tono = gr.Radio(list(LECTURAS), value="Natural",
                                    label="¿Con qué tono quieres que suene? Graba leyendo esto con ese sentimiento")
                    lectura = gr.Markdown(f"> {LECTURAS['Natural']}")
                    subida = gr.Audio(sources=["microphone", "upload"], type="filepath",
                                      label="Graba o sube unos 10 segundos (una sola persona, sin música)")
                    estado = gr.Markdown()
                    with gr.Row(equal_height=True):
                        nombre_voz = gr.Textbox(value="Mi voz", label="Ponle nombre (ej. Yo alegre, Mamá, Narrador)", scale=3)
                        b_guardar = gr.Button("Guardar en Mis voces", scale=2, elem_classes=["ic", "ic-guardar"])
                with gr.Column(visible=al_abrir == GUARDADA) as zona_guardada:
                    elegida = gr.Radio(voces.lista(), value=voces.reciente(), label="Toca la voz que quieres usar")
                    escucha = gr.Audio(label="Así suena su muestra", type="filepath", interactive=False)
                    b_borrar = gr.Button("Borrar esta voz", size="sm", elem_classes=["ic", "ic-borrar"])
                    b_confirmar = gr.Button("Sí, borrar", visible=False, variant="stop", size="sm")
                with gr.Column(visible=False) as zona_varias:
                    gr.Markdown("Para conversaciones o para cambiar de tono a media lectura. Guarda primero cada voz "
                                "en «Voz nueva», luego toca un nombre aquí para añadir su línea y escribe lo que dice.")
                    turno = gr.Radio(voces.lista(), value=None, label="Añadir una línea de…")
                with gr.Column(visible=False) as zona_comparar:
                    comparar = gr.CheckboxGroup(voces.lista(), label="Marca hasta 5 voces guardadas")
                voz_activa = gr.Markdown(elem_id="voz_activa")
                permiso = gr.Checkbox(label="Las voces que uso son mías o tengo permiso de esas personas")

            with gr.Column(variant="panel", elem_classes="paso"):
                gr.Markdown("## 2 · Lo que va a decir")
                plantilla = gr.Dropdown(list(PLANTILLAS), value=None, label="¿Sin ideas? Empieza con una plantilla")
                texto = gr.Textbox(show_label=False, lines=8,
                                   placeholder="Pega aquí tu poema, cuento, anuncio o lo que quieras.")
                cuenta = gr.Markdown(contador(""))
                marca = gr.Dropdown(list(MARCAS), value=None, label="Añadir al texto: risa, pausa o emoción")
                sentimiento = gr.Checkbox(value=True, label="Sentir cada frase (la IA elige la emoción)")
                instruir = gr.Checkbox(value=True, label="Pedirle la emoción al modelo (experimental)")
                estilo = gr.Radio([AUTOMATICO, *ESTILOS], value=AUTOMATICO, label="¿Cómo se lee?")

            with gr.Column(variant="panel", elem_classes="paso"):
                gr.Markdown("## 3 · Tu audio")
                nivel = gr.Radio(list(NIVELES), value="Equilibrado", label="Calidad",
                                 info="Máxima calidad prueba 3 tomas de cada frase y tarda unas 3 veces más")
                with gr.Accordion("Efectos, formatos, música y video", open=False):
                    efecto = gr.Radio(list(EFECTOS), value="Ninguno", label="Efecto de la voz")
                    formatos = gr.CheckboxGroup(list(FORMATOS), label="Descargar también como")
                    musica = gr.Audio(type="filepath", label="Música de fondo (baja sola cuando hablas)")
                    vol_musica = gr.Slider(0.05, 0.6, value=0.15, step=0.05, label="Volumen de la música")
                    con_video = gr.Checkbox(label="Crear también un video con ondas y subtítulos")
                    forma_video = gr.Radio(list(VIDEOS), value=next(iter(VIDEOS)), label="Forma del video")
                    imagen = gr.Image(type="filepath", label="Imagen de fondo del video (opcional)")
                b_generar = gr.Button("Generar audio", variant="primary", size="lg", elem_id="generar", elem_classes=["ic", "ic-onda"])
                al_momento = gr.Audio(label="Suena mientras se genera (sin efectos ni música)", streaming=True,
                                      autoplay=True, interactive=False)
                info = gr.Markdown()
                resultados = [gr.Audio(label=f"Audio {i + 1}", type="filepath", visible=i == 0) for i in range(MAX_AUDIOS)]
                descargas = gr.File(file_count="multiple", label="Descargar (MP3, subtítulos y lo que hayas pedido)")
                with gr.Column(visible=False) as zona_arreglo:
                    b_mejorar = gr.Button("Revisar y mejorar solo", variant="primary", elem_classes=["ic", "ic-chispa"])
                    frase = gr.Dropdown([], label="¿Una frase salió mal? Elígela")
                    with gr.Row():
                        b_frase = gr.Button("Repetir esa frase", elem_classes=["ic", "ic-repetir"])
                        b_deshacer = gr.Button("Deshacer", elem_classes=["ic", "ic-deshacer"])
                    b_ciego = gr.Button("Prueba a ciegas de esa frase", elem_classes=["ic", "ic-ayuda"])
                    with gr.Column(visible=False) as zona_ciego:
                        toma_a = gr.Audio(label="Toma A", type="filepath")
                        toma_b = gr.Audio(label="Toma B", type="filepath")
                        with gr.Row():
                            b_toma_a = gr.Button("Me quedo con A")
                            b_toma_b = gr.Button("Me quedo con B")

            with gr.Accordion("Opciones avanzadas", open=False):
                gr.Markdown("### Lectura")
                idioma = gr.Dropdown([AUTOMATICO, *IDIOMAS], value=AUTOMATICO, label="Idioma")
                archivo_texto = gr.File(label="Cargar el texto desde un archivo (.txt)", file_types=[".txt", ".md"],
                                        type="filepath")
                with gr.Row():
                    b_preparar = gr.Button("Ver cómo queda el texto", elem_classes=["ic", "ic-texto"])
                    b_original = gr.Button("Volver a mi texto", elem_classes=["ic", "ic-deshacer"])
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
                modelo, revisar = gr.State(next(iter(MODELOS_VOZ))), gr.State(True)  # los decide «Calidad»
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
                parejo = gr.Radio(list(VOLUMENES), value=next(iter(VOLUMENES)), label="Volumen según dónde lo uses")

        with gr.Tab("Biblioteca", id="biblioteca", elem_id="t-biblioteca") as tab_biblioteca:
            with gr.Row():
                buscar = gr.Textbox(label="Buscar por texto, voz o nombre", scale=4)
                solo_favoritos = gr.Checkbox(label="Solo favoritos", scale=1)
            guardados = gr.Dropdown([], label="Tus audios (los más nuevos primero)")
            oir_guardado = gr.Audio(label="Escuchar", type="filepath", interactive=False)
            texto_guardado = gr.Textbox(label="Texto", lines=4, interactive=False)
            with gr.Row():
                b_favorito = gr.Button("Favorito", elem_classes=["ic", "ic-estrella"])
                b_reusar = gr.Button("Usar este texto", variant="primary", elem_classes=["ic", "ic-texto"])
                b_tirar = gr.Button("Borrar", elem_classes=["ic", "ic-borrar"])
                b_restaurar = gr.Button("Versión anterior", elem_classes=["ic", "ic-deshacer"])
            b_tirar_si = gr.Button("Sí, borrar este audio para siempre", visible=False, variant="stop")
            archivos_guardado = gr.File(file_count="multiple", label="Descargar")
            with gr.Accordion("Todos los archivos de la carpeta", open=False):
                anteriores = gr.File(file_count="multiple", label="Archivos")
                b_ver = gr.Button("Ver los archivos", elem_classes=["ic", "ic-repetir"])

        with gr.Tab("Voces", id="voces", elem_id="t-voces") as tab_voces:
            voz_admin = gr.Dropdown(voces.lista(), value=None, label="Elige una voz")
            oir_voz = gr.Audio(label="Su muestra", type="filepath", interactive=False)
            calidad = gr.Markdown()
            with gr.Row(equal_height=True):
                nuevo_nombre = gr.Textbox(label="Cambiarle el nombre", scale=3)
                b_renombrar = gr.Button("Renombrar", scale=1, elem_classes=["ic", "ic-texto"])
            gr.Markdown("### Emociones y risas\nGraba cómo suenas alegre, triste o riéndote. "
                        "La IA usará cada muestra donde toque.")
            emo_tipo = gr.Radio([*EMOCIONES, *SONIDOS], value="alegre", label="¿Qué vas a grabar?")
            emo_guion = gr.Markdown(guion_emocion("alegre"))
            emo_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Grábalo o súbelo")
            emo_permiso = gr.Checkbox(label="Esta voz es mía o tengo permiso de la persona")
            with gr.Row():
                b_emo = gr.Button("Guardar", variant="primary", elem_classes=["ic", "ic-guardar"])
                b_emo_borrar = gr.Button("Quitar", elem_classes=["ic", "ic-borrar"])
            emo_estado = gr.Markdown(lista_emociones(None))
            gr.Markdown("### Respaldo\nGuarda todas tus voces en un archivo, o trae las de otra cuenta. "
                        "El archivo contiene voces reales: no lo compartas con desconocidos.")
            b_respaldo = gr.Button("Descargar mis voces", elem_classes=["ic", "ic-bajar"])
            respaldo = gr.File(label="Tu respaldo")
            traer = gr.File(label="Importar un respaldo (.zip)", file_types=[".zip"], type="filepath")

        with gr.Tab("Actor", id="actor", elem_id="t-actor") as tab_actor:
            gr.Markdown("Di la frase como quieres que suene: la risa, las pausas y la intención son tuyas, "
                        "y el timbre es el de la voz que elijas. *Experimental.*")
            actuacion = gr.Audio(sources=["microphone", "upload"], type="filepath", label="1 · Tu actuación")
            voz_actor = gr.Dropdown(voces.lista(), value=None, label="2 · Voz de destino (de tus voces guardadas)")
            permiso_actor = gr.Checkbox(label="Esta voz es mía o tengo permiso de la persona")
            b_actor = gr.Button("Convertir", variant="primary")
            actor_salida = gr.Audio(label="Resultado", type="filepath", interactive=False)
            actor_archivos = gr.File(file_count="multiple", label="Descargar")

        with gr.Tab("Entrenar", id="entrenar", elem_id="t-entrenar") as tab_entrenar:
            gr.Markdown("Ajusta el modelo con **tus** grabaciones: de 10 a 30 minutos de una sola voz, sin música "
                        "ni ruido (mínimo 3). Necesita GPU **L4 o A100** y gasta más unidades. Mientras entrena no "
                        "se puede generar. *Experimental: no garantiza sonar mejor, por eso puedes comparar.*")
            grabaciones = gr.File(file_count="multiple", file_types=["audio", "video"], type="filepath",
                                  label="Tus grabaciones")
            with gr.Row():
                nombre_entreno = gr.Textbox(value="mi_voz", label="Nombre")
                idioma_entreno = gr.Dropdown(list(IDIOMAS_ENTRENO), value="Español", label="Idioma")
            vueltas = gr.Slider(3, 20, value=10, step=1, label="Vueltas de entrenamiento")
            guardar_entreno = gr.Checkbox(value=True, label="Guardar la voz entrenada en Drive (unos 4,5 GB)")
            permiso_entreno = gr.Checkbox(label="Esta voz es mía o tengo permiso expreso para entrenar con ella")
            b_entrenar = gr.Button("Entrenar", variant="primary")
            estado_entreno = gr.Markdown(entreno.estado())
            reloj = gr.Timer(5)
            gr.Markdown("### Probar la voz entrenada")
            voz_entrenada = gr.Dropdown(list(entreno.entrenadas()), value=None, label="Voz entrenada")
            texto_prueba = gr.Textbox(label="Qué quieres que diga", lines=3,
                                      value="Hola, esta es una prueba para saber cuál suena más como yo.")
            b_probar = gr.Button("Decirlo")
            with gr.Row():
                sale_entrenada = gr.Audio(label="Entrenada", type="filepath", interactive=False)
                sale_clonada = gr.Audio(label="Clonada (la de siempre)", type="filepath", interactive=False)

        with gr.Tab("Herramientas", id="herramientas", elem_id="t-herramientas"):
            with gr.Accordion("Audio o video a texto y subtítulos", open=True):
                para_texto = gr.File(label="Sube un audio o video", file_types=["audio", "video"], type="filepath")
                b_texto = gr.Button("Transcribir", variant="primary")
                transcrito = gr.Textbox(label="Texto", lines=6)
                archivos_texto = gr.File(file_count="multiple", label="Descargar .txt y .srt")
            with gr.Accordion("Limpiar ruido e igualar volumen", open=False):
                para_limpiar = gr.File(label="Sube un audio o video", file_types=["audio", "video"], type="filepath")
                b_limpiar = gr.Button("Limpiar")
                limpio = gr.Audio(label="Resultado", type="filepath", interactive=False)
            with gr.Accordion("Unir varios audios en uno", open=False):
                para_unir = gr.File(label="Sube dos o más audios, en orden", file_count="multiple",
                                    file_types=["audio"], type="filepath")
                pausa_union = gr.Slider(0, 3, value=0.5, step=0.1, label="Silencio entre audios (segundos)")
                b_unir = gr.Button("Unir")
                unido = gr.Audio(label="Resultado", type="filepath", interactive=False)
            with gr.Accordion("Convertir para WhatsApp o iPhone", open=False):
                para_convertir = gr.File(label="Sube un audio o video", file_types=["audio", "video"], type="filepath")
                formato_salida = gr.Radio(list(FORMATOS), value=next(iter(FORMATOS)), show_label=False)
                b_convertir = gr.Button("Convertir")
                convertido = gr.File(label="Resultado")

        with gr.Tab("Ayuda", id="ayuda", elem_id="t-ayuda") as tab_ayuda:
            gr.Markdown("### Ábrelo en tu celular\nEscanea el código con la cámara.")
            qr = gr.Image(show_label=False, interactive=False, height=260)
            enlace = gr.Markdown()
            gr.Markdown(
                "### Para que tu voz salga idéntica\n"
                "- Graba de 7 a 15 segundos en un cuarto sin eco, con el micrófono a un palmo.\n"
                "- Habla **con el mismo sentimiento** que quieres en el resultado.\n"
                "- En «Voces» graba tus emociones y tu risa: la IA las usa donde toque.\n\n"
                "### Trucos al escribir\n"
                "- `[pausa 2]` deja dos segundos de silencio.\n"
                "- `jajaja` o `[suspiro]` usan tu risa o tu suspiro grabados.\n"
                "- `[triste]`, `[alegre]`, `[susurro]`… mandan la emoción hasta el final de la línea.\n"
                "- Una línea en blanco separa estrofas.\n"
                "- Si pronuncia mal una palabra, corrígela en «Cómo se pronuncia».\n\n"
                "### Uso responsable\n"
                "Usa solo tu voz o la de quien te dio permiso, y no la uses para hacerte pasar por nadie.")
    b_apagar = gr.Button("Apagar Colab", variant="secondary", size="sm", elem_classes=["ic", "ic-apagar"])

    zonas = [zona_nueva, zona_guardada, zona_varias, muestra, texto_muestra, voz_activa, escucha, elegida,
             zona_comparar]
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

    b_generar.click(en_vivo, [muestra, texto_muestra, texto, idioma, modelo, versiones, velocidad, semilla,
                              carpeta, nombre, por_parrafos, permiso, solo_timbre, expresividad, revisar,
                              diccionario, parejo, musica, vol_musica, con_video, imagen, estilo, con_ia, sin_comas,
                              preparado, formatos, efecto, forma_video, nivel, sentimiento, modo, comparar, instruir],
                    [al_momento, *resultados, descargas, anteriores, info]).success(frases_del_ultimo, None, [frase, zona_arreglo])
    b_frase.click(rehacer_frase, frase, [*resultados, descargas, info])
    b_mejorar.click(mejorar_solo, None, [*resultados, descargas, info])
    b_deshacer.click(deshacer, None, [*resultados, descargas, info])
    b_ciego.click(preparar_ciego, frase, [zona_ciego, toma_a, toma_b, info])
    salidas_ciego = [*resultados, descargas, info, zona_ciego]
    b_toma_a.click(lambda: elegir_ciego("A"), None, salidas_ciego)
    b_toma_b.click(lambda: elegir_ciego("B"), None, salidas_ciego)
    marca.input(poner_marca, [marca, texto], [texto, marca])
    modo.change(lambda: gr.update(choices=voces.lista()), None, comparar)
    b_restaurar.click(restaurar_copia, guardados, [oir_guardado, texto_guardado, archivos_guardado, b_tirar_si])
    emo_tipo.change(guion_emocion, emo_tipo, emo_guion)
    voz_admin.change(lista_emociones, voz_admin, emo_estado)
    b_emo.click(guardar_emocion, [voz_admin, emo_tipo, emo_audio, emo_permiso], [emo_estado, emo_audio])
    b_emo_borrar.click(borrar_emocion, [voz_admin, emo_tipo], emo_estado)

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

    tab_actor.select(lambda v: gr.update(choices=voces.lista(), value=v if v in voces.lista() else None),
                     voz_actor, voz_actor)
    b_actor.click(actor, [actuacion, voz_actor, permiso_actor], [actor_salida, actor_archivos])
    b_entrenar.click(entrenar, [grabaciones, nombre_entreno, idioma_entreno, vueltas, guardar_entreno,
                                permiso_entreno], estado_entreno)
    reloj.tick(entreno.estado, None, estado_entreno, show_progress="hidden")
    tab_entrenar.select(voces_entrenadas, voz_entrenada, voz_entrenada)
    b_probar.click(probar_entrenada, [voz_entrenada, texto_prueba, idioma_entreno],
                   [sale_entrenada, sale_clonada])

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
        if minutos and not uso["ocupado"] and not entreno.activo() and time.time() - uso["ultimo"] > minutos * 60:
            print(f"Sin uso por {minutos:.0f} minutos: apagando Colab.", flush=True)
            break
    open(MARCA_APAGAR, "w").close()
    time.sleep(3)  # que la web alcance a mostrar el aviso
    web.close()
