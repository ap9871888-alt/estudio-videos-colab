"""Emociones, risas y la nota de cada toma. La emoción sale de muestras tuyas; la IA elige cuál usar."""
import re
import wave

import numpy as np

from logica import _ffmpeg, duracion

# emoción: (cuándo usarla, cuánto sube o baja la expresividad, qué leer al grabarla)
EMOCIONES = {
    "alegre": ("alegría, buenas noticias, saludos con ánimo", 0.05,
               "¡No te lo vas a creer! Por fin salió todo como lo soñé. ¡Qué día tan bonito!"),
    "emocionado": ("sorpresa, entusiasmo fuerte, anuncios", 0.1,
                   "¡Atención! ¡Esto es increíble! ¡No puedo esperar a que lo veas, de verdad!"),
    "triste": ("pena, nostalgia, despedidas, disculpas", -0.1,
               "Hay días en que todo pesa un poco más. Te extraño, y no sé muy bien cómo decirlo."),
    "enojado": ("enojo, reclamo, firmeza molesta", 0.05,
                "¡Ya basta! Lo dije muchas veces y nadie escuchó. Así no se puede seguir."),
    "serio": ("información importante, advertencias", -0.1,
              "Lo que voy a decir es importante. Revisamos cada detalle y el resultado es claro."),
    "susurro": ("secretos, intimidad, voz muy baja", -0.1,
                "Acércate un poco. Te voy a contar algo, pero que nadie más se entere."),
}
SONIDOS = {
    "risa": "Ríete de verdad, como te ríes con un amigo. Uno o dos segundos.",
    "suspiro": "Suelta un suspiro largo y natural.",
}
# lo que se le pide al modelo (entiende mejor las órdenes en inglés o chino que en español)
INSTRUCCIONES = {
    "alegre": "Speak in a cheerful, warm and smiling tone.",
    "emocionado": "Speak with great excitement and energy.",
    "triste": "Speak in a sad, soft and slow tone.",
    "enojado": "Speak in an angry, firm tone.",
    "serio": "Speak in a serious, calm and measured tone.",
    "susurro": "Whisper very softly.",
}
_PISTAS = [
    ("susurro", r"\b(secreto|shh+|en voz baja|susurr\w*|silencio)\b"),
    ("enojado", r"\b(odio|basta|harto|harta|furios\w+|enojad\w+|rabia|c[aá]llate|nunca m[aá]s)\b"),
    ("triste", r"\b(triste\w*|llor\w+|perd[oó]n|lo siento|extra[nñ]o|lamento|adi[oó]s|duele|soledad|muri[oó])\b"),
    ("emocionado", r"\b(incre[ií]ble|atenci[oó]n|wow|guau|no lo puedo creer)\b"),
    ("alegre", r"\b(feliz|alegr\w+|bienvenid\w+|genial|gracias|me encanta|qu[eé] bonito|felicidades)\b"),
    ("serio", r"\b(importante|advertencia|cuidado|atentamente|se informa)\b"),
]


def detectar_emocion(frase):
    """Pistas sencillas por si la IA no está disponible."""
    for emocion, patron in _PISTAS:
        if re.search(patron, frase or "", re.IGNORECASE):
            return emocion
    return "alegre" if "!" in (frase or "") else "normal"


def mensajes_emocion(frases):
    opciones = "; ".join(f"{n} ({d[0]})" for n, d in EMOCIONES.items())
    sistema = (
        "Eres director de doblaje. Para cada frase numerada decide con qué emoción debe decirse, leyendo el "
        f"texto completo para entender el contexto. Opciones: normal; {opciones}. "
        "Usa normal salvo que el sentido pida claramente otra cosa. "
        "Responde SOLO una línea por frase con el formato «número: emoción»."
    )
    numeradas = "\n".join(f"{i}: {f}" for i, f in enumerate(frases, 1))
    return [{"role": "system", "content": sistema}, {"role": "user", "content": numeradas}]


def leer_emociones(respuesta, frases):
    """Lee la respuesta de la IA; donde no se entienda, usa las pistas."""
    dichas = {}
    for numero, emocion in re.findall(r"^\s*(\d+)\s*[:.\-)]\s*([a-záéíóú]+)", respuesta or "", re.M | re.I):
        emocion = emocion.lower()
        if emocion == "normal" or emocion in EMOCIONES:
            dichas[int(numero)] = emocion
    return [dichas.get(i) or detectar_emocion(f) for i, f in enumerate(frases, 1)]


def preparar_sonido(origen, destino):
    """Una risa o un suspiro tuyo: sin silencio en las puntas, parejo y de pocos segundos."""
    recorte = "silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.05"
    _ffmpeg(["-i", origen, "-vn", "-af", f"{recorte},areverse,{recorte},areverse,loudnorm=I=-20:TP=-2",
             "-t", "5", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", destino])
    segundos = duracion(destino)
    if segundos < 0.3:
        raise ValueError("Casi no se oye nada. Grábalo otra vez, más cerca del micrófono.")
    return segundos


def leer_sonido(ruta, como=()):
    """El sonido guardado, al volumen de las frases que lo rodean."""
    with wave.open(ruta, "rb") as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    volumenes = [float(np.sqrt(np.mean(np.square(p)))) for p in como if len(p)]
    propio = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
    if volumenes and propio > 0:
        audio = np.clip(audio * min(3.0, float(np.median(volumenes)) / propio), -1, 1)
    return audio.astype(np.float32)


def semejanza(a, b):
    """Qué tanto se parecen dos huellas de voz (1 = iguales). None si no hay con qué medir."""
    if a is None or b is None:
        return None
    a, b = np.asarray(a, dtype=np.float32).reshape(-1), np.asarray(b, dtype=np.float32).reshape(-1)
    norma = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / norma if norma else None
