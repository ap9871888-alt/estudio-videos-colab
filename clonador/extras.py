"""Biblioteca, herramientas y extras de AP Voces. Aquí no hay modelos: solo archivos y ffmpeg."""
import hashlib
import json
import os
import re
import tempfile
import time
import wave
import zipfile

import numpy as np

from logica import _ffmpeg, _niveles, duracion, nombre_archivo, tiene_ruido

PLANTILLAS = {
    "Saludo para mi canal": "¡Hola a todos! Bienvenidos a mi canal. Hoy les traigo algo que les va a encantar. "
                            "Quédense hasta el final, porque lo mejor viene al último.\n\n¡Comenzamos!",
    "Anuncio de un negocio": "¡Atención, vecinos! Ya abrimos nuestras puertas. Comida recién hecha, buen precio y "
                             "mejor trato.\n\nTe esperamos de lunes a sábado. ¡Ven con toda tu familia!",
    "Felicitación de cumpleaños": "¡Feliz cumpleaños!\n\nHoy quiero decirte lo mucho que te quiero. Que este año te "
                                  "traiga salud, risas y muchos motivos para celebrar.\n\n¡Un abrazo enorme!",
    "Poema": "Guardo la tarde en un cajón pequeño,\ncon el olor a lluvia del camino.\n\n"
             "Cuando me falte luz abro despacio,\ny vuelve tu risa a sentarse conmigo.",
    "Cuento corto": "Había una vez un farolero que tenía miedo de la oscuridad.\n\nCada noche encendía las luces "
                    "de todo el pueblo, una por una. Y sin darse cuenta, se volvió el hombre más valiente del lugar.",
    "Aviso para un grupo": "Hola a todos, les dejo un aviso rápido. La reunión cambia para el viernes a las 6.\n\n"
                           "Por favor confirmen si pueden asistir. ¡Gracias!",
    "Meditación": "Cierra los ojos.\n\nInhala despacio.\n\nSuelta el aire sin prisa.\n\n"
                  "Deja que tus hombros descansen.\n\nEstás aquí, y eso es suficiente.",
}
EFECTOS = {
    "Ninguno": "",
    "Voz cálida": "bass=g=5:f=180",
    "Más clara": "treble=g=4:f=3500",
    "Radio": "highpass=f=200,lowpass=f=5000,acompressor=threshold=0.1:ratio=4:makeup=2",
    "Teléfono": "highpass=f=300,lowpass=f=3400",
    "Eco suave": "aecho=0.8:0.75:70:0.25",
    "Sala grande": "aecho=0.8:0.85:110|190:0.35|0.2",
}
FORMATOS = {
    "Nota de voz WhatsApp (.ogg)": (".ogg", ["-c:a", "libopus", "-b:a", "48k", "-ac", "1"]),
    "iPhone (.m4a)": (".m4a", ["-c:a", "aac", "-b:a", "192k"]),
}
VIDEOS = {
    "Vertical (TikTok, Reels)": (1080, 1920),
    "Cuadrado (Instagram)": (1080, 1080),
    "Horizontal (YouTube)": (1920, 1080),
}
_EXTENSIONES = (".wav", ".mp3", ".srt", ".mp4", ".ogg", ".m4a")


def estimar(texto, velocidad=1.0):
    """(palabras, segundos aproximados) para saber cuánto va a durar antes de generar."""
    palabras = len(re.findall(r"\w+", re.sub(r"\[\s*pausa[^\]]*\]", " ", texto or "", flags=re.IGNORECASE)))
    return palabras, palabras / (2.5 * max(0.5, velocidad))


def contador(texto, velocidad=1.0):
    palabras, segundos = estimar(texto, velocidad)
    if not palabras:
        return "Escribe algo y aquí verás cuánto va a durar."
    return f"📝 {palabras} palabras · ⏱️ unos {int(segundos // 60)}:{int(segundos % 60):02d} de audio"


def aplicar_efecto(wav, mp3, efecto):
    filtro = EFECTOS.get(efecto)
    if not filtro:
        return
    nuevo = wav + ".efecto.wav"
    _ffmpeg(["-i", wav, "-af", f"{filtro},alimiter=limit=0.95", "-ar", "48000", "-c:a", "pcm_s16le", nuevo])
    os.replace(nuevo, wav)
    _ffmpeg(["-i", wav, "-b:a", "192k", "-metadata", "comment=Voz generada con IA", mp3])


def convertir(origen, destino_sin_extension, formato):
    extension, opciones = FORMATOS[formato]
    destino = destino_sin_extension + extension
    _ffmpeg(["-i", origen, "-vn", *opciones, "-metadata", "comment=Voz generada con IA", destino])
    return destino


def calidad_muestra(ruta):
    """(estrellas de 1 a 5, consejos) sobre la grabación original."""
    crudo = os.path.join(tempfile.mkdtemp(), "c.wav")
    _ffmpeg(["-t", "60", "-i", ruta, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", crudo])
    with wave.open(crudo, "rb") as w:
        senal = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0
    os.remove(crudo)
    segundos = len(senal) / 16000
    niveles = _niveles(senal, 800)
    voz = float(np.percentile(niveles, 90))
    estrellas, consejos = 5, []
    if segundos < 7:
        estrellas -= 1 if segundos >= 5 else 2
        consejos.append("Graba un poco más: lo ideal son 7 a 15 segundos.")
    if voz < -30:
        estrellas -= 1
        consejos.append("Se oye bajito: acerca el micrófono.")
    if np.mean(np.abs(senal) > 0.98) > 0.002:
        estrellas -= 2
        consejos.append("El audio está saturado: aléjate un poco del micrófono.")
    if tiene_ruido(ruta):
        estrellas -= 1
        consejos.append("Hay ruido de fondo: busca un lugar más silencioso (ya intento limpiarlo).")
    if np.mean(niveles < voz - 30) > 0.45:
        estrellas -= 1
        consejos.append("Hay muchos silencios: habla de corrido.")
    return max(1, estrellas), consejos


def informe_calidad(ruta):
    estrellas, consejos = calidad_muestra(ruta)
    texto = f"**Calidad de tu grabación:** {'⭐' * estrellas}{'☆' * (5 - estrellas)}"
    return texto + ("\n" + "\n".join(f"- {c}" for c in consejos) if consejos else " · ¡Excelente muestra!")


class Biblioteca:
    """Una ficha por cada audio creado, para buscarlo, repetirlo o borrarlo después."""

    def __init__(self, raiz):
        self.carpeta = os.path.join(raiz, "biblioteca")
        os.makedirs(self.carpeta, exist_ok=True)

    def _ficha(self, id):
        return os.path.join(self.carpeta, re.sub(r"[^0-9a-f]", "", id or "") + ".json")

    def _escribir(self, ficha):
        with open(self._ficha(ficha["id"]), "w", encoding="utf-8") as f:
            json.dump(ficha, f, ensure_ascii=False)

    def guardar(self, base, **datos):
        id = hashlib.sha1(base.encode()).hexdigest()[:16]
        previa = self.abrir(id) or {}
        ficha = {**datos, "id": id, "base": base, "fecha": time.time(), "favorito": previa.get("favorito", False)}
        self._escribir(ficha)
        return ficha

    def abrir(self, id):
        try:
            with open(self._ficha(id), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def listar(self, buscar="", solo_favoritos=False):
        fichas = (self.abrir(a[:-5]) for a in os.listdir(self.carpeta) if a.endswith(".json"))
        buscar = (buscar or "").lower().strip()
        return sorted(
            (f for f in fichas if f and os.path.exists(f["base"] + ".mp3")
             and (not solo_favoritos or f["favorito"])
             and buscar in f"{os.path.basename(f['base'])} {f.get('texto', '')} {f.get('voz', '')}".lower()),
            key=lambda f: f["fecha"], reverse=True,
        )

    @staticmethod
    def titulo(ficha):
        estrella = "⭐ " if ficha["favorito"] else ""
        dia = time.strftime("%d/%m %H:%M", time.localtime(ficha["fecha"]))
        return f"{estrella}{dia} · {ficha.get('voz', '')} · {os.path.basename(ficha['base'])[:40]}"

    @staticmethod
    def archivos(ficha):
        return [ficha["base"] + e for e in _EXTENSIONES if os.path.exists(ficha["base"] + e)]

    def favorito(self, id):
        ficha = self.abrir(id)
        if ficha:
            ficha["favorito"] = not ficha["favorito"]
            self._escribir(ficha)
        return ficha

    def borrar(self, id):
        ficha = self.abrir(id)
        if ficha:
            for ruta in self.archivos(ficha):
                os.remove(ruta)
            os.remove(self._ficha(id))


def exportar_voces(voces, destino):
    """Todas las voces en un zip, para respaldarlas o pasarlas a otra cuenta."""
    nombres = voces.lista()
    if not nombres:
        raise ValueError("Todavía no tienes voces guardadas.")
    with zipfile.ZipFile(destino, "w") as z:
        for nombre in nombres:
            audio, texto = voces.abrir(nombre)
            z.write(audio, nombre_archivo(nombre) + ".wav")
            z.writestr(nombre_archivo(nombre) + ".json", json.dumps({"nombre": nombre, "texto": texto},
                                                                    ensure_ascii=False))
    return destino


def importar_voces(voces, ruta):
    """Lee un zip de «exportar». No sobrescribe: si el nombre ya existe, le pone un número."""
    cuantas = 0
    try:
        with zipfile.ZipFile(ruta) as z:
            tamanos = {i.filename: i.file_size for i in z.infolist()}
            for entrada, tamano in tamanos.items():
                # solo archivos sueltos y pequeños: nada de rutas ni archivos gigantes
                if not entrada.endswith(".json") or "/" in entrada or "\\" in entrada or tamano > 100_000:
                    continue
                audio = entrada[:-5] + ".wav"
                if not 0 < tamanos.get(audio, 0) <= 20_000_000:
                    continue
                datos = json.loads(z.read(entrada).decode("utf-8"))
                nombre = str(datos.get("nombre", "")).strip()[:60]
                if not nombre_archivo(nombre):
                    continue
                ocupados = {nombre_archivo(v) for v in voces.lista()}
                elegido, n = nombre, 1
                while nombre_archivo(elegido) in ocupados:
                    n += 1
                    elegido = f"{nombre} {n}"
                temporal = os.path.join(tempfile.mkdtemp(), "voz.wav")
                with open(temporal, "wb") as f:
                    f.write(z.read(audio))
                duracion(temporal)  # si no es un WAV de verdad, falla aquí
                voces.guardar(elegido, temporal, str(datos.get("texto", ""))[:2000])
                cuantas += 1
    except (zipfile.BadZipFile, OSError, EOFError, wave.Error, AttributeError, UnicodeDecodeError, ValueError):
        raise ValueError("Ese archivo no es un respaldo de voces válido.")
    if not cuantas:
        raise ValueError("No encontré voces en ese archivo.")
    return cuantas


def unir(rutas, destino, pausa=0.5):
    """Pega varios audios en uno, con un silencio entre ellos."""
    if not rutas or len(rutas) < 2:
        raise ValueError("Elige al menos dos audios.")
    entradas, filtros = [], []
    for i, ruta in enumerate(rutas):
        entradas += ["-i", ruta]
        relleno = f",apad=pad_dur={float(pausa):.2f}" if i < len(rutas) - 1 and pausa > 0 else ""
        filtros.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=mono{relleno}[a{i}]")
    union = "".join(f"[a{i}]" for i in range(len(rutas))) + f"concat=n={len(rutas)}:v=0:a=1[a]"
    _ffmpeg([*entradas, "-filter_complex", ";".join([*filtros, union]), "-map", "[a]", "-b:a", "192k", destino])
    return destino


def limpiar_audio(origen, destino):
    """Quita ruido de fondo y deja el volumen parejo. Sirve también con videos."""
    _ffmpeg(["-i", origen, "-vn", "-af", "highpass=f=70,afftdn=nr=14:nf=-35,loudnorm=I=-16:TP=-1.5",
             "-ar", "48000", "-b:a", "192k", destino])
    return destino


def subtitulos_de(trozos, destino):
    """SRT a partir de los trozos con tiempo que devuelve el transcriptor."""
    def marca(t):
        ms = int(round(t * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    with open(destino, "w", encoding="utf-8") as f:
        fin = 0.0
        for n, trozo in enumerate(trozos, 1):
            inicio, hasta = trozo["timestamp"]
            inicio = fin if inicio is None else inicio
            fin = inicio + 2 if hasta is None else hasta
            f.write(f"{n}\n{marca(inicio)} --> {marca(fin)}\n{trozo['text'].strip()}\n\n")
    return destino
