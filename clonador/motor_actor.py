"""Modo actor: corre en su propio entorno. Convierte tu actuación a la voz de destino."""
import argparse
import wave

import numpy as np

from logica import trozos

MAXIMO = 25  # segundos por trozo: el modelo no admite grabaciones largas de una vez


def leer(ruta):
    with wave.open(ruta, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0, w.getframerate()


def escribir(ruta, muestras, frecuencia):
    with wave.open(ruta, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(frecuencia)
        w.writeframes((np.clip(muestras, -1, 1) * 32767).astype(np.int16).tobytes())


def convertir(motor, fuente, destino, salida):
    motor.set_target_voice(destino)
    muestras, frecuencia = leer(fuente)
    partes = trozos(muestras, frecuencia, MAXIMO)
    hechas = []
    for i, parte in enumerate(partes):
        print(f"Parte {i + 1} de {len(partes)}", flush=True)
        ruta = f"{salida}.parte.wav"
        escribir(ruta, parte, frecuencia)
        hechas.append(motor.generate(ruta).squeeze(0).numpy())
    escribir(salida, np.concatenate(hechas), motor.sr)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--fuente", required=True)
    a.add_argument("--destino", required=True)
    a.add_argument("--salida", required=True)
    args = a.parse_args()

    import torch
    from chatterbox.vc import ChatterboxVC

    motor = ChatterboxVC.from_pretrained("cuda" if torch.cuda.is_available() else "cpu")
    convertir(motor, args.fuente, args.destino, args.salida)
