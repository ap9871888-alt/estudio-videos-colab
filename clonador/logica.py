"""Todo lo que no necesita GPU: preparar audios, partir el texto, guardar voces y unir el resultado."""
import difflib
import json
import os
import re
import shutil
import subprocess
import textwrap
import unicodedata
import wave

import numpy as np

MAX_REFERENCIA = 20  # segundos; muestras más largas pueden trabar el modelo
IDEAL_REFERENCIA = 15  # si sobra, se corta en una pausa antes de este punto
CARPETA_POR_DEFECTO = "clonador_voz/audios"
# modelo de voz: (repositorio, versión exacta)
MODELOS_VOZ = {
    "Calidad (1.7B)": ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "fd4b254389122332181a7c3db7f27e918eec64e3"),
    "Rápido (0.6B)": ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "5d83992436eae1d760afd27aff78a71d676296fc"),
}
OIDO = "openai/whisper-large-v3-turbo"  # escribe lo que dice la muestra
EDITOR = ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")  # ordena el texto y siente las frases
EDITOR_GRANDE = ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c")  # con 20 GB de GPU o más

# estilo: (pausa por línea, pausa entre estrofas, velocidad, expresividad, cómo debe ordenarlo la IA)
ESTILOS = {
    "Narración": (0.45, 0.9, 0.96, 0.9, "una narración fluida, con una o dos oraciones por línea"),
    "Cuento": (0.6, 1.2, 0.93, 1.0, "un cuento contado en voz alta, con frases cortas y claras"),
    "Poema": (0.75, 1.5, 0.9, 0.9, "un poema, con un verso por línea y una línea en blanco entre estrofas"),
    "Anuncio": (0.25, 0.5, 1.08, 1.0, "un anuncio con energía, con frases muy cortas y exclamaciones donde den fuerza"),
    "Noticias": (0.35, 0.8, 1.02, 0.7, "un noticiero, con oraciones claras y directas, una por línea"),
    "Meditación": (1.5, 3.0, 0.85, 0.7, "una meditación pausada, con una idea corta por línea"),
    "Diálogo": (0.35, 0.8, 1.0, 1.0, "un diálogo, con cada intervención en su propia línea"),
}
AUTOMATICO = "Automático"


def nombre_archivo(texto):
    limpio = unicodedata.normalize("NFKD", texto or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", limpio).strip("_")[:40]


def carpeta_destino(base, texto):
    """La carpeta que escribe el usuario, siempre dentro de base."""
    partes = [_limpiar(p) for p in (texto or "").replace("\\", "/").split("/")]
    partes = [p for p in partes if p] or CARPETA_POR_DEFECTO.split("/")
    carpeta = os.path.join(base, *partes)
    os.makedirs(carpeta, exist_ok=True)
    return carpeta


def _limpiar(nombre):
    """Quita lo que no puede ir en un nombre de archivo, sin perder espacios ni acentos."""
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]', "", nombre or "").strip(" .")[:80]


def nombre_libre(carpeta, nombre, texto):
    """El nombre pedido (o uno sacado del texto) sin pisar un audio que ya exista."""
    base = _limpiar(nombre) or nombre_archivo(texto) or "audio"
    elegido, n = base, 1
    while any(os.path.exists(os.path.join(carpeta, elegido + e)) for e in (".wav", ".mp3")):
        n += 1
        elegido = f"{base}_{n}"
    return elegido


def guardar_subtitulos(trozos, duraciones, velocidad, destino, ancho=56):
    """Subtítulos cortos: cada parte se divide y su tiempo se reparte según las letras."""
    def marca(s):
        ms = int(round(s * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    t, bloques = 0.0, []
    for (texto, pausa), dura in zip(trozos, duraciones):
        cortos = textwrap.wrap(texto, ancho) or [texto]
        letras = sum(len(c) for c in cortos)
        for corto in cortos:
            parte = dura * len(corto) / letras
            bloques.append(f"{len(bloques) + 1}\n{marca(t / velocidad)} --> {marca((t + parte) / velocidad)}\n{corto}\n")
            t += parte
        t += pausa
    with open(destino, "w", encoding="utf-8") as f:
        f.write("\n".join(bloques))


def _ffmpeg(argumentos):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *argumentos], capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f"No se pudo leer o convertir el audio: {r.stderr[-200:]}")


def duracion(ruta):
    with wave.open(ruta) as w:
        return w.getnframes() / w.getframerate()


def _niveles(senal, ventana):
    """Volumen (dB) de cada trocito de la señal."""
    n = len(senal) // ventana
    if not n:
        return np.full(1, -120.0)
    trozos = senal[: n * ventana].reshape(n, ventana)
    return 20 * np.log10(np.sqrt((trozos ** 2).mean(axis=1)) + 1e-6)


def tiene_ruido(origen):
    """¿Hay un zumbido o soplido constante detrás de la voz?"""
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-t", "60", "-i", origen, "-vn", "-f", "s16le", "-ac", "1",
                        "-ar", "8000", "-"], capture_output=True)
    if r.returncode or len(r.stdout) < 16000:
        return False
    niveles = _niveles(np.frombuffer(r.stdout[: len(r.stdout) // 2 * 2], np.int16) / 32768.0, 400)
    fondo, voz = np.percentile(niveles, 10), np.percentile(niveles, 90)
    return bool(-55 < fondo < -28 and voz - fondo < 35)


def _cortar_en_pausa(ruta):
    """Deja la muestra en unos 9 a 15 s, sin partir una palabra."""
    with wave.open(ruta, "rb") as w:
        parametros, datos = w.getparams(), w.readframes(w.getnframes())
    senal = np.frombuffer(datos, np.int16) / 32768.0
    frecuencia = parametros.framerate
    ventana = frecuencia // 5
    desde, hasta = 9 * frecuencia, IDEAL_REFERENCIA * frecuencia
    if len(senal) <= hasta:
        return
    corte = desde + int(np.argmin(_niveles(senal[desde:hasta], ventana))) * ventana + ventana // 2
    with wave.open(ruta, "wb") as w:
        w.setparams(parametros)
        w.writeframes(datos[: corte * parametros.sampwidth])


def preparar_referencia(origen, destino, desde=0, limpiar=False):
    """Muestra en mono, sin silencios en las puntas, pareja y corta. Sirve audio o video.

    El ruido de fondo se quita solo si se detecta (o si se pide con «limpiar»).
    """
    recorte = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.1"
    ruido = "highpass=f=70,afftdn=nr=14:nf=-35," if limpiar or tiene_ruido(origen) else ""
    filtro = f"{ruido}{recorte},areverse,{recorte},areverse,loudnorm=I=-20:TP=-2"
    salto = ["-ss", str(float(desde))] if desde and float(desde) > 0 else []
    _ffmpeg([*salto, "-i", origen, "-vn", "-af", filtro, "-t", str(MAX_REFERENCIA), "-ac", "1", "-ar", "24000",
             "-c:a", "pcm_s16le", destino])
    _cortar_en_pausa(destino)
    segundos = duracion(destino)
    if segundos < 3:
        raise ValueError("La muestra es muy corta. Usa al menos 3 segundos de voz; lo ideal son 7 a 15.")
    return segundos


def partir_texto(texto, maximo=220):
    """Trozos cortos cortados en puntos y comas. Devuelve (trozo, segundos de pausa después)."""
    trozos = []
    for parrafo in filter(None, (p.strip() for p in (texto or "").split("\n"))):
        actual = ""
        for frase in re.split(r"(?<=[.!?…;:])\s+", parrafo):
            partes = [frase]
            if len(frase) > maximo:
                partes = re.split(r"(?<=,)\s+", frase)
            for parte in partes:
                while len(parte) > maximo:  # sin puntuación: se corta en un espacio
                    corte = parte.rfind(" ", 0, maximo)
                    corte = corte if corte > 0 else maximo
                    if actual:
                        trozos.append((actual, 0.2))
                        actual = ""
                    trozos.append((parte[:corte].strip(), 0.1))
                    parte = parte[corte:].strip()
                if actual and len(actual) + len(parte) + 1 > maximo:
                    trozos.append((actual, 0.2))
                    actual = ""
                actual = f"{actual} {parte}".strip()
        if actual:
            trozos.append((actual, 0.6))  # pausa más larga entre párrafos
    return trozos


# -------------------------------------------------------------------- texto

CODIGOS = {"Español": "es", "Inglés": "en", "Portugués": "pt", "Francés": "fr", "Alemán": "de", "Italiano": "it"}
_MONEDA = {"es": ("peso", "pesos"), "en": ("dollar", "dollars")}
_PORCIENTO = {"es": "por ciento", "en": "percent", "pt": "por cento", "fr": "pour cent", "de": "Prozent", "it": "per cento"}


def _en_palabras(numero, codigo):
    try:
        from num2words import num2words
    except ImportError:
        return None
    limpio = re.sub(r"(?<=\d)[.,](?=\d{3}(\D|$))", "", numero).replace(",", ".")
    try:
        return num2words(float(limpio) if "." in limpio else int(limpio), lang=codigo)
    except (ValueError, NotImplementedError, OverflowError):
        return None


def leer_numeros(texto, codigo):
    """«$25» y «50%» se escriben como se dicen. No toca cosas como MP3 o A100."""
    if not codigo:
        return texto

    def cambiar(m):
        palabras = _en_palabras(m["n"], codigo)
        if palabras is None:
            return m[0]
        if m["moneda"] and codigo in _MONEDA:
            uno, varios = _MONEDA[codigo]
            if palabras in ("uno", "one"):
                return f"{'un' if codigo == 'es' else palabras} {uno}"
            return f"{palabras} {varios}"
        if m["por"]:
            return f"{palabras} {_PORCIENTO[codigo]}"
        return (m["moneda"] or "") + palabras

    return re.sub(r"(?<![\w.,])(?P<moneda>\$)?(?P<n>\d+(?:[.,]\d+)*)(?P<por>\s?%)?(?!\w)", cambiar, texto)


def pronunciar(texto, diccionario):
    """Cambia las palabras del diccionario («Nike = Naiki») por cómo suenan."""
    for linea in (diccionario or "").splitlines():
        palabra, igual, suena = linea.partition("=")
        if igual and palabra.strip():
            texto = re.sub(rf"(?<!\w){re.escape(palabra.strip())}(?!\w)", lambda _: suena.strip(), texto,
                           flags=re.IGNORECASE)
    return texto


def guion(texto, voces_guardadas, pausa_linea=0.6, pausa_estrofa=None, seguir=False, emociones=None):
    """Convierte el texto en partes (voz, frase, pausa).

    Una línea «Ana: hola» usa la voz guardada «Ana». «[pausa 1.5]» deja ese silencio.
    Una línea en blanco separa estrofas o párrafos. Con «seguir», una línea sin nombre
    la dice la misma voz que la anterior. «[triste]» o «[alegre]» cambian la emoción hasta
    el final de la línea, y «jajaja», «[risa]» o «[suspiro]» quedan como un sonido aparte.
    En la lista «emociones» (si se pasa) queda una por parte; None = que la decida la IA.
    """
    conocidas = {nombre_archivo(v): v for v in voces_guardadas}
    partes, anterior = [], None
    emociones = [] if emociones is None else emociones
    for linea in (x.strip() for x in (texto or "").split("\n")):
        if not linea:
            if partes and pausa_estrofa:
                partes[-1] = (*partes[-1][:2], max(partes[-1][2], pausa_estrofa))
            continue
        voz = None
        antes, dos_puntos, resto = linea.partition(":")
        if dos_puntos and nombre_archivo(antes) in conocidas:
            voz, linea = conocidas[nombre_archivo(antes)], resto
        if seguir:
            voz = anterior = voz or anterior
        pedazos = _MARCA.split(linea)  # texto, marca, risa, texto, marca, risa, texto…
        nuevas, emocion, pausado = len(partes), None, False
        for i in range(0, len(pedazos), 3):
            for frase, pausa_ in partir_texto(pedazos[i]):
                if re.search(r"\w", frase):
                    partes.append((voz, frase, pausa_))
                    emociones.append(emocion)
                    pausado = False
            if i + 1 >= len(pedazos):
                break
            marca, risa = (pedazos[i + 1] or "").lower(), pedazos[i + 2]
            if marca.startswith("pausa"):
                if partes:
                    partes[-1] = (*partes[-1][:2], min(10.0, float(marca[5:].strip().replace(",", ".") or 1)))
                    pausado = True
                continue
            if len(partes) > nuevas and not pausado:
                partes[-1] = (*partes[-1][:2], 0.15)
            if risa or marca in MARCAS_SONIDO:
                partes.append((voz, (risa or f"[{marca}]").strip(), 0.15))
                emociones.append(marca or "risa")
                pausado = False
            else:
                emocion = marca
        if len(partes) > nuevas and not pausado:
            partes[-1] = (*partes[-1][:2], pausa_linea)
    return partes


# -------------------------------------------------------------------- lectura natural

MARCAS_EMOCION = ("normal", "alegre", "emocionado", "triste", "enojado", "serio", "susurro")
MARCAS_SONIDO = ("risa", "suspiro")
_MARCA = re.compile(
    r"(?:\[\s*(pausa\s*[\d.,]*|" + "|".join(MARCAS_EMOCION + MARCAS_SONIDO) + r")\s*\]"
    r"|\b((?:ja|je|ji|ha){2,}|ja(?:[ ,]+ja)+)\b[!.…]*)", re.IGNORECASE)
_CORCHETES = re.compile(r"\[\s*(pausa\s*[\d.,]*|" + "|".join(MARCAS_EMOCION + MARCAS_SONIDO) + r")\s*\]", re.IGNORECASE)
_ABREVIATURAS = {"etc.": "etcétera", "sr.": "señor", "sra.": "señora", "srta.": "señorita", "dr.": "doctor",
                 "dra.": "doctora", "p. ej.": "por ejemplo", "ud.": "usted", "uds.": "ustedes"}


def _limpiar_frase(t, espanol):
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    if espanol:
        t = re.sub(r"\s?°\s?C\b|(?<=\d)\s?°", " grados", t)
    t = "".join(c for c in t if unicodedata.category(c) not in ("So", "Sk", "Cf", "Mn") or c in "´`¨"
                or unicodedata.combining(c))
    t = re.sub(r'[*_#`~|<>"«»“”„‘’\^{}]+', " ", t)
    t = re.sub(r"^\s*(?:[-•·]+|\d+[.)])\s+", "", t)          # viñetas y listas numeradas
    if espanol:
        for corta, larga in _ABREVIATURAS.items():
            t = re.sub(rf"(?<!\w){re.escape(corta)}", larga, t, flags=re.IGNORECASE)
        t = re.sub(r"\s*&\s*", " y ", t)
        t = re.sub(r"(?<=\d)\s*\+\s*(?=\d)", " más ", t)
        t = re.sub(r"\s*=\s*", " igual a ", t)
        t = re.sub(r"@", " arroba ", t)
    t = re.sub(r"\s*[()\[\]]\s*|\s+[-–—]+\s+|[–—]", ", ", t)
    t = re.sub(r"(?<!\d):|:(?!\d)|;", ",", t)
    t = re.sub(r"…|\.{2,}", ".", t)
    t = re.sub(r"([!?¡¿])\1+", r"\1", t)
    t = re.sub(r"\b[A-ZÁÉÍÓÚÑ]{5,}\b", lambda m: m[0].capitalize(), t)   # MAYÚSCULAS se deletrean
    t = re.sub(r"\s+([,.!?])", r"\1", re.sub(r"\s+", " ", t))
    t = re.sub(r",(?:\s*,)+", ",", t)
    t = re.sub(r",\s*(?=[.!?]|$)", "", t)
    return t.strip(" ,")


def limpiar(texto, voces_guardadas=(), espanol=True):
    """Quita lo que un lector de voz diría en voz alta o leería mal. Conserva pausas, estrofas y voces."""
    conocidas = {nombre_archivo(v) for v in voces_guardadas}
    lineas = []
    for linea in (texto or "").split("\n"):
        prefijo = ""
        antes, dos_puntos, resto = linea.partition(":")
        if dos_puntos and nombre_archivo(antes) in conocidas:
            prefijo, linea = antes.strip() + ": ", resto
        pedazos = _CORCHETES.split(linea)
        limpia = ""
        for i in range(0, len(pedazos), 2):
            limpia += " " + _limpiar_frase(pedazos[i], espanol)
            if i + 1 < len(pedazos):
                marca = pedazos[i + 1].lower().strip()
                limpia += f" [pausa {marca[5:].strip() or 1}]" if marca.startswith("pausa") else f" [{marca}]"
        limpia = limpia.strip()
        lineas.append(prefijo + limpia if re.search(r"\w", limpia) else "")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lineas)).strip()


_COMUNES = {
    "Español": "el la los las que de y en un una es por con para no se lo su al del yo tú mi como pero más muy",
    "Inglés": "the and of to is in you that it he was for on are with as his they at be this have from not but",
    "Portugués": "o a os as que de e em um uma é não com para você eu meu mais muito mas dos das na no",
    "Francés": "le la les des est et en un une que qui dans pour ne pas je tu il elle nous vous avec sur mais",
    "Alemán": "der die das und ist nicht ein eine ich du er sie es wir mit auf für den dem zu von auch aber",
    "Italiano": "il lo gli che di e un una è non per con sono io tu lui lei noi ma più molto della del nel",
}


def detectar_idioma(texto):
    """Idioma del texto. Ante la duda, español."""
    for idioma, patron in (("Japonés", r"[\u3040-\u30ff]"), ("Coreano", r"[\uac00-\ud7af]"),
                           ("Chino", r"[\u4e00-\u9fff]"), ("Ruso", r"[\u0400-\u04ff]")):
        if re.search(patron, texto or ""):
            return idioma
    palabras = re.findall(r"[^\W\d_]+", (texto or "").lower())
    puntos = {idioma: sum(p in set(comunes.split()) for p in palabras) for idioma, comunes in _COMUNES.items()}
    mejor = max(puntos, key=puntos.get)
    return mejor if puntos[mejor] > puntos["Español"] + 1 else "Español"


def quitar_comas(frase):
    """El modelo nunca ve una coma, salvo las de un número como 1,500."""
    return re.sub(r"\s+", " ", re.sub(r"(?<!\d),|,(?!\d)", " ", frase)).strip()


def detectar_estilo(texto, voces_guardadas=()):
    lineas = [x.strip() for x in (texto or "").split("\n") if x.strip()]
    conocidas = {nombre_archivo(v) for v in voces_guardadas}
    if sum(":" in x and nombre_archivo(x.partition(":")[0]) in conocidas for x in lineas) >= 2 \
            or sum(x.startswith(("—", "–")) for x in lineas) >= 2:
        return "Diálogo"
    if len(lineas) >= 3 and sum(len(x) < 60 for x in lineas) >= 0.7 * len(lineas) \
            and sum(not x.endswith((".", "!", "?")) for x in lineas) >= 0.5 * len(lineas):
        return "Poema"
    if re.search(r"\b(oferta|descuento|promoci[oó]n|compra ya|s[ií]guenos|s[ií]gueme|solo por hoy)\b", texto or "",
                 re.IGNORECASE) or (texto or "").count("!") >= 3:
        return "Anuncio"
    return "Narración"


def mensajes_editor(texto, estilo):
    sistema = (
        "Preparas textos para que una voz los lea en voz alta. "
        f"Ordénalo como {ESTILOS[estilo][4]}. "
        "Reglas estrictas: NO cambies, agregues, quites ni reordenes palabras; solo puedes ajustar la puntuación "
        "y los saltos de línea. Pon signos de interrogación y exclamación donde el sentido lo pida, "
        "para que se lea con intención. Conserva tal cual las marcas entre corchetes (como [pausa 1] o [triste]), las risas y los nombres seguidos de dos puntos "
        "al inicio de una línea. Quita emojis y símbolos. Responde SOLO con el texto ordenado."
    )
    return [{"role": "system", "content": sistema}, {"role": "user", "content": texto}]


def _palabras(texto):
    t = unicodedata.normalize("NFKD", leer_numeros(texto, "es").lower())
    return re.findall(r"\w+", "".join(c for c in t if not unicodedata.combining(c)))


def mismas_palabras(original, nuevo, voces_guardadas=()):
    """La IA solo puede acomodar el texto: si cambió palabras, pausas o voces, no se usa."""
    if [m.lower() for m in _CORCHETES.findall(original)] != [m.lower() for m in _CORCHETES.findall(nuevo)]:
        return False
    conocidas = {nombre_archivo(v) for v in voces_guardadas}

    def hablan(t):
        return [nombre_archivo(x.partition(":")[0]) for x in t.split("\n")
                if ":" in x and nombre_archivo(x.partition(":")[0]) in conocidas]

    if hablan(original) != hablan(nuevo):
        return False
    a, b = _palabras(original), _palabras(nuevo)
    return bool(a) and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.95


def dice_signos(esperado, oido):
    """¿Leyó en voz alta un signo que no estaba escrito como palabra?"""
    signos = r"\b(comas?|punto y coma|dos puntos|comillas|par[eé]ntesis|asterisco|gui[oó]n)\b"
    return len(re.findall(signos, oido.lower())) > len(re.findall(signos, esperado.lower()))


def parecido(esperado, oido, codigo=None):
    """De 0 a 1: cuánto se parece lo que se oyó a lo que debía decir."""
    def plano(t):
        t = unicodedata.normalize("NFKD", leer_numeros(t, codigo).lower())
        return " ".join(re.findall(r"\w+", "".join(c for c in t if not unicodedata.combining(c))))

    return difflib.SequenceMatcher(None, plano(esperado), plano(oido), autojunk=False).ratio()


# -------------------------------------------------------------------- audio

def trozos(muestras, frecuencia, maximo=25, ventana=8.0):
    """Parte una grabación larga por donde hay más silencio, sin perder nada."""
    partes, inicio = [], 0
    tope, margen, paso = int(maximo * frecuencia), int(ventana * frecuencia), max(1, int(0.1 * frecuencia))
    while len(muestras) - inicio > tope:
        desde = inicio + max(paso, tope - margen)
        cortes = range(desde, inicio + tope - paso, paso)
        corte = min(cortes, key=lambda i: float(np.mean(muestras[i:i + paso] ** 2))) + paso // 2
        partes.append(muestras[inicio:corte])
        inicio = corte
    partes.append(muestras[inicio:])
    return partes


def recortar_silencio(audio, frecuencia, margen=0.08):
    """Quita el silencio de las puntas de cada parte para que las pausas salgan parejas."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    fuerte = np.flatnonzero(np.abs(audio) > 0.01)
    if not len(fuerte):
        return audio
    extra = int(margen * frecuencia)
    return audio[max(0, fuerte[0] - extra):fuerte[-1] + extra + 1]


def guardar_audio(piezas, frecuencia, pausas, destino_sin_extension, velocidad=1.0, parejo=True,
                  musica=None, vol_musica=0.15):
    """Une las piezas con sus pausas y guarda WAV y MP3. Puede igualar el volumen y poner música."""
    partes = []
    for i, (pieza, pausa) in enumerate(zip(piezas, pausas)):
        partes.append(np.asarray(pieza, dtype=np.float32).reshape(-1))
        if i < len(piezas) - 1:
            partes.append(np.zeros(int(frecuencia * pausa), dtype=np.float32))
    muestras = (np.clip(np.concatenate(partes), -1, 1) * 32767).astype(np.int16)
    crudo, final, mp3 = (destino_sin_extension + s for s in ("_crudo.wav", ".wav", ".mp3"))
    with wave.open(crudo, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(frecuencia)
        w.writeframes(muestras.tobytes())

    filtros = []
    if abs(velocidad - 1.0) > 0.01:
        filtros.append(f"atempo={float(velocidad):.2f}")
    if parejo:
        filtros.append("loudnorm=I=-16:TP=-1.5")  # volumen habitual de redes y podcast
    voz = ",".join(filtros) or "anull"
    if musica:
        # la música se repite y baja sola mientras se habla
        mezcla = (f"[0:a]{voz},aresample=48000,asplit=2[voz][guia];"
                  f"[1:a]aresample=48000,volume={float(vol_musica):.2f}[m];"
                  "[m][guia]sidechaincompress=threshold=0.02:ratio=8:attack=20:release=400[baja];"
                  "[voz][baja]amix=inputs=2:duration=first:normalize=0[a]")
        _ffmpeg(["-i", crudo, "-stream_loop", "-1", "-i", musica, "-filter_complex", mezcla, "-map", "[a]",
                 "-c:a", "pcm_s16le", final])
    else:
        _ffmpeg(["-i", crudo, "-af", voz, "-ar", "48000", "-c:a", "pcm_s16le", final])
    os.remove(crudo)
    _ffmpeg(["-i", final, "-b:a", "192k", "-metadata", "comment=Voz generada con IA", mp3])
    return final, mp3


def hacer_video(audio, subtitulos, destino, imagen=None, tamano=(1080, 1920)):
    """Video para redes: fondo, ondas de la voz y subtítulos."""
    ancho, alto = tamano
    if imagen:
        fondo = ["-loop", "1", "-i", os.path.abspath(imagen)]
        base = f"[0:v]scale={ancho}:{alto}:force_original_aspect_ratio=increase,crop={ancho}:{alto},setsar=1[f]"
    else:
        fondo = ["-f", "lavfi", "-i", f"color=c=0x14141c:s={ancho}x{alto}:r=30"]
        base = "[0:v]null[f]"
    ondas = (f"{base};[1:a]showwaves=s={int(ancho * 0.84) // 2 * 2}x240:mode=cline:rate=30:colors=white[o];"
             "[f][o]overlay=(W-w)/2:H*0.45")
    estilo = "FontSize=11,Outline=1,Alignment=2,MarginV=55"

    def correr(extra):
        return subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", *fondo, "-i", os.path.abspath(audio),
             "-filter_complex", f"{ondas}{extra}[v]", "-map", "[v]", "-map", "1:a", "-r", "30",
             "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
             "-shortest", os.path.abspath(destino)],
            capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(subtitulos)),
        )

    nombre = os.path.basename(subtitulos).replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
    r = correr(f",subtitles='{nombre}':force_style='{estilo}'")
    if r.returncode:  # sin soporte de subtítulos: el video sale igual, sin ellos
        print(f"Video sin subtítulos: {r.stderr[-200:]}", flush=True)
        r = correr("")
    if r.returncode:
        raise ValueError(f"No se pudo crear el video: {r.stderr[-200:]}")
    return destino


class Voces:
    """Voces guardadas: un audio de muestra y lo que dice."""

    def __init__(self, raiz):
        self.carpeta = os.path.join(raiz, "voces")
        os.makedirs(self.carpeta, exist_ok=True)

    def lista(self):
        return sorted(
            json.load(open(os.path.join(self.carpeta, a), encoding="utf-8"))["nombre"]
            for a in os.listdir(self.carpeta) if a.endswith(".json")
        )

    def _rutas(self, nombre):
        base = os.path.join(self.carpeta, nombre_archivo(nombre))
        return base + ".json", base + ".wav"

    def guardar(self, nombre, audio, texto):
        if not nombre_archivo(nombre):
            raise ValueError("Ponle un nombre a la voz.")
        ficha, wav = self._rutas(nombre)
        if os.path.abspath(audio) != os.path.abspath(wav):
            shutil.copy(audio, wav)
        with open(ficha, "w", encoding="utf-8") as f:
            json.dump({"nombre": nombre.strip(), "texto": (texto or "").strip()}, f, ensure_ascii=False)

    def abrir(self, nombre):
        ficha, wav = self._rutas(nombre)
        with open(ficha, encoding="utf-8") as f:
            return wav, json.load(f)["texto"]

    def reciente(self):
        """La última voz que se guardó, o None."""
        return max(self.lista(), key=lambda n: os.path.getmtime(self._rutas(n)[0]), default=None)

    def renombrar(self, viejo, nuevo):
        nuevo = (nuevo or "").strip()
        if not nombre_archivo(nuevo):
            raise ValueError("Ponle un nombre a la voz.")
        if nombre_archivo(nuevo) != nombre_archivo(viejo) and any(
                nombre_archivo(v) == nombre_archivo(nuevo) for v in self.lista()):
            raise ValueError("Ya tienes una voz con ese nombre.")
        audio, texto = self.abrir(viejo)
        self.guardar(nuevo, audio, texto)
        if nombre_archivo(nuevo) != nombre_archivo(viejo):
            if os.path.isdir(self._carpeta_extras(viejo)):
                shutil.rmtree(self._carpeta_extras(nuevo), ignore_errors=True)
                shutil.move(self._carpeta_extras(viejo), self._carpeta_extras(nuevo))
            self.borrar(viejo)
        return nuevo

    # muestras por emoción, risas y suspiros de cada voz
    def _carpeta_extras(self, nombre):
        return os.path.join(os.path.dirname(self.carpeta), "emociones", nombre_archivo(nombre) or "_")

    def guardar_extra(self, nombre, clave, audio, texto=""):
        if clave not in MARCAS_EMOCION + MARCAS_SONIDO:
            raise ValueError("Esa emoción no existe.")
        carpeta = self._carpeta_extras(nombre)
        os.makedirs(carpeta, exist_ok=True)
        shutil.copy(audio, os.path.join(carpeta, clave + ".wav"))
        with open(os.path.join(carpeta, clave + ".json"), "w", encoding="utf-8") as f:
            json.dump({"texto": (texto or "").strip()}, f, ensure_ascii=False)

    def extra(self, nombre, clave):
        """(audio, texto) de una emoción o sonido guardado, o None."""
        base = os.path.join(self._carpeta_extras(nombre), str(clave))
        if not nombre or not os.path.exists(base + ".wav"):
            return None
        with open(base + ".json", encoding="utf-8") as f:
            return base + ".wav", json.load(f)["texto"]

    def extras(self, nombre):
        return [c for c in MARCAS_EMOCION + MARCAS_SONIDO if self.extra(nombre, c)]

    def borrar_extra(self, nombre, clave):
        for extension in (".wav", ".json"):
            ruta = os.path.join(self._carpeta_extras(nombre), str(clave) + extension)
            if os.path.exists(ruta):
                os.remove(ruta)

    def borrar(self, nombre):
        shutil.rmtree(self._carpeta_extras(nombre), ignore_errors=True)
        for ruta in self._rutas(nombre):
            if os.path.exists(ruta):
                os.remove(ruta)


def gpu_grande():
    """¿Hay memoria de sobra para el editor grande y tenerlo siempre listo?"""
    try:
        import torch

        return torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 20e9
    except Exception:
        return False


def editor_elegido():
    return EDITOR_GRANDE if gpu_grande() else EDITOR


def bajar_modelos():
    """Deja todos los modelos en el disco antes de abrir la web."""
    import time

    from huggingface_hub import snapshot_download

    lista = [(n, r, v) for n, (r, v) in MODELOS_VOZ.items()]
    lista += [("Transcriptor", OIDO, None), ("Editor de texto", *editor_elegido())]
    inicio = time.time()
    for i, (nombre, repo, version) in enumerate(lista, 1):
        print(f"[{i}/{len(lista)}] {nombre}", flush=True)
        snapshot_download(repo, revision=version, ignore_patterns=["*.bin", "*.msgpack", "*.h5", "*fp32*"])
    print(f"Modelos en el disco en {(time.time() - inicio) / 60:.1f} minutos", flush=True)


if __name__ == "__main__":
    bajar_modelos()
