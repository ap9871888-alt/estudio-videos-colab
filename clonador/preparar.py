"""Convierte tus grabaciones en los datos que pide el entrenamiento oficial de Qwen3-TTS."""
import argparse
import json
import os
import wave

import numpy as np

from logica import OIDO, _ffmpeg, preparar_referencia, trozos

AUDIOS = (".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".mp4", ".mov", ".webm")
MINIMO_TOTAL = 3 * 60  # segundos; con menos no vale la pena (criterio nuestro, Qwen no da una cifra)


def leer(ruta):
    with wave.open(ruta, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0, w.getframerate()


def guardar(ruta, muestras, frecuencia):
    with wave.open(ruta, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(frecuencia)
        w.writeframes((np.clip(muestras, -1, 1) * 32767).astype(np.int16).tobytes())


def cortar(origen, carpeta):
    """Trozos de 3 a 12 segundos, a 24 kHz y sin los silenciosos."""
    os.makedirs(carpeta, exist_ok=True)
    piezas = []
    archivos = sorted(a for a in os.listdir(origen) if a.lower().endswith(AUDIOS))
    for n, archivo in enumerate(archivos):
        entero = os.path.join(carpeta, f"entero_{n}.wav")
        _ffmpeg(["-i", os.path.join(origen, archivo), "-vn", "-ac", "1", "-ar", "24000",
                 "-af", "loudnorm=I=-20:TP=-2", "-ar", "24000", "-c:a", "pcm_s16le", entero])
        muestras, frecuencia = leer(entero)
        for i, parte in enumerate(trozos(muestras, frecuencia, maximo=12, ventana=6)):
            if len(parte) >= 3 * frecuencia and float(np.sqrt(np.mean(parte ** 2))) > 0.01:
                ruta = os.path.join(carpeta, f"parte_{n:03d}_{i:04d}.wav")
                guardar(ruta, parte, frecuencia)
                piezas.append((ruta, len(parte) / frecuencia))
        os.remove(entero)
    return piezas


def preparar(origen, carpeta, escribir, minimo=MINIMO_TOTAL):
    """Corta, transcribe y escribe el JSONL. «escribir» recibe una ruta y devuelve lo que se dice."""
    piezas = cortar(origen, carpeta)
    total = sum(s for _, s in piezas)
    if total < minimo:
        raise SystemExit(f"Solo hay {total / 60:.1f} minutos de voz útil. Sube al menos {minimo / 60:.0f} "
                         "(mejor de 10 a 30).")
    # la misma muestra de referencia para todo, como recomienda Qwen
    referencia = os.path.join(carpeta, "referencia.wav")
    mejor = max(piezas, key=lambda p: p[1])[0]
    preparar_referencia(mejor, referencia)
    muestra, frecuencia = leer(referencia)
    if frecuencia != 24000:  # el entrenamiento solo admite 24 kHz
        _ffmpeg(["-i", referencia, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", referencia + ".24.wav"])
        os.replace(referencia + ".24.wav", referencia)
    lineas = []
    for ruta, _ in piezas:
        texto = escribir(ruta).strip()
        if len(texto.split()) >= 2:
            lineas.append({"audio": ruta, "text": texto, "ref_audio": referencia})
    if not lineas:
        raise SystemExit("No entendí ninguna frase en las grabaciones.")
    # lo que dice la referencia, para comparar después con la clonación de siempre
    with open(os.path.join(carpeta, "referencia.txt"), "w", encoding="utf-8") as f:
        f.write(escribir(mejor).strip())
    jsonl = os.path.join(carpeta, "train_raw.jsonl")
    with open(jsonl, "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(linea, ensure_ascii=False) + "\n" for linea in lineas))
    print(f"{len(lineas)} frases, {total / 60:.1f} minutos de voz.")
    return jsonl


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--origen", required=True)
    a.add_argument("--carpeta", required=True)
    a.add_argument("--idioma", default="spanish")
    args = a.parse_args()

    import torch
    from transformers import pipeline

    oido = pipeline("automatic-speech-recognition", model=OIDO, torch_dtype=torch.float16, device="cuda:0")
    preparar(args.origen, args.carpeta,
             lambda ruta: oido(ruta, return_timestamps=True, generate_kwargs={"language": args.idioma})["text"])
