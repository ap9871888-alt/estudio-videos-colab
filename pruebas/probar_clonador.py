"""Prueba el clonador sin GPU: modelo simulado, audio real con ffmpeg y gradio simulado."""
import os
import subprocess
import sys
import tempfile
from unittest import mock

import numpy as np

carpeta = tempfile.mkdtemp()
os.environ["CARPETA_VOCES"] = carpeta
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "clonador"))


class Error(Exception):
    pass


gr = mock.MagicMock()
gr.Error = Error
gr.update = lambda **k: k
gr.Progress = lambda: (lambda *a, **k: None)
sys.modules["gradio"] = gr
import app
import logica

# partir texto
trozos = logica.partir_texto("Hola. " * 100 + "\nOtro párrafo sin puntuación " + "palabra " * 60)
assert all(0 < len(t) <= 220 for t, _ in trozos) and len(trozos) > 3
assert " ".join(t for t, _ in trozos).split().count("palabra") == 60
print("partir texto: OK")

# muestra: silencio + tono + silencio queda recortada
tono = os.path.join(carpeta, "tono.mp3")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=220:d=12",
                "-af", "adelay=3000,apad=pad_dur=3", tono], check=True)
app.modelos.transcribir = lambda ruta: "hola esto es una prueba"
muestra, texto, aviso = app.nueva_muestra(tono)
assert texto == "hola esto es una prueba" and 11 < logica.duracion(muestra) < 13.5, logica.duracion(muestra)
corto = os.path.join(carpeta, "corto.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=d=1", corto], check=True)
try:
    app.nueva_muestra(corto)
    raise AssertionError("aceptó una muestra muy corta")
except Error:
    pass
print("preparar muestra: OK")

# voces guardadas
app.guardar_voz("Mi Voz Ñ", muestra, texto, True)
assert app.voces.lista() == ["Mi Voz Ñ"]
assert app.elegir_voz("Mi Voz Ñ")[1] == texto
print("guardar voz: OK")

# generar
llamadas = []
app.modelos.preparar_voz = lambda audio, t: ("voz", bool(t))
app.modelos.hablar = lambda t, idioma, voz, semilla: (llamadas.append((t, idioma, semilla)) or (np.ones(24000) * 0.1, 24000))
salida = app.generar(muestra, texto, "Uno.\nDos.", "Español", 2, 1.0, 7, True)
assert [c[2] for c in llamadas] == [7, 8, 1007, 1008] and llamadas[0][1] == "Spanish"
assert os.path.exists(salida[0]["value"]) and salida[1]["visible"] and not salida[2]["visible"]
assert abs(logica.duracion(salida[0]["value"]) - 2.6) < 0.05 and len(salida[3]) == 2
rapido = app.generar(muestra, "", "Hola.", "Inglés", 1, 1.25, -1, True)
assert abs(logica.duracion(rapido[0]["value"]) - 0.8) < 0.05 and "solo timbre" in rapido[4]
print("generar y velocidad: OK")

for args in ((muestra, texto, "Hola", False), (None, texto, "Hola", True), (muestra, texto, "  ", True)):
    try:
        app.generar(args[0], args[1], args[2], "Español", 1, 1.0, -1, args[3])
        raise AssertionError("debió fallar")
    except Error:
        pass
app.borrar_voz("Mi Voz Ñ")
assert app.voces.lista() == []
print("validaciones y borrar: OK")
