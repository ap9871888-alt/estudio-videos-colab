"""Todo lo que no necesita GPU: preparar audios, partir el texto, guardar voces y unir el resultado."""
import json
import os
import re
import shutil
import subprocess
import unicodedata
import wave

import numpy as np

MAX_REFERENCIA = 30  # segundos


def nombre_archivo(texto):
    limpio = unicodedata.normalize("NFKD", texto or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", limpio).strip("_")[:40]


def _ffmpeg(argumentos):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *argumentos], capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f"No se pudo leer o convertir el audio: {r.stderr[-200:]}")


def duracion(ruta):
    with wave.open(ruta) as w:
        return w.getnframes() / w.getframerate()


def preparar_referencia(origen, destino):
    """Deja el audio de muestra en mono, sin silencios en las puntas, parejo y de máximo 30 s."""
    recorte = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.1"
    filtro = f"{recorte},areverse,{recorte},areverse,loudnorm=I=-20:TP=-2"
    _ffmpeg(["-i", origen, "-vn", "-af", filtro, "-t", str(MAX_REFERENCIA), "-ac", "1", "-ar", "24000",
             "-c:a", "pcm_s16le", destino])
    segundos = duracion(destino)
    if segundos < 3:
        raise ValueError("La muestra es muy corta. Usa al menos 3 segundos de voz; lo ideal son 10 a 20.")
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


def guardar_audio(piezas, frecuencia, pausas, destino_sin_extension, velocidad=1.0):
    """Une las piezas con sus pausas y guarda WAV y MP3."""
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
    if abs(velocidad - 1.0) > 0.01:
        _ffmpeg(["-i", crudo, "-af", f"atempo={float(velocidad):.2f}", final])
        os.remove(crudo)
    else:
        os.replace(crudo, final)
    _ffmpeg(["-i", final, "-b:a", "192k", "-metadata", "comment=Voz generada con IA", mp3])
    return final, mp3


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

    def borrar(self, nombre):
        for ruta in self._rutas(nombre):
            if os.path.exists(ruta):
                os.remove(ruta)
