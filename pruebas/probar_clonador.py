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

# generar: nombre y carpeta elegidos, sin pisar lo anterior
llamadas = []
app.modelos.voz = lambda cual: None
app.modelos.hablar = lambda cual, t, idioma, m, tm, semilla, expresividad=0.9: (
    llamadas.append((t, idioma, semilla, tm)) or (np.ones(24000) * 0.1, 24000))


def generar(texto_muestra=texto, t="Uno.\nDos.", versiones=1, velocidad=1.0, carpeta="Mis videos/voz", nombre="intro",
            lineas=False, muestra_=muestra, permiso=True, idioma="Español", revisar=False, **mas):
    return app.generar(muestra_, texto_muestra, t, idioma, "Calidad (1.7B)", versiones, velocidad, 7, carpeta, nombre,
                       lineas, permiso, revisar=revisar, **mas)


destino = os.path.join(carpeta, "Mis videos", "voz")
salida = generar(versiones=2)
assert sorted(os.listdir(destino)) == [f"intro_v{v}.{e}" for v in (1, 2) for e in ("mp3", "srt", "wav")]
assert [c[2] for c in llamadas] == [10007, 10008, 11007, 11008] and llamadas[0][1] == "Spanish"
assert salida[0]["value"].startswith(app.TEMP) and salida[1]["visible"] and len(salida[3]) == 5
assert abs(logica.duracion(os.path.join(destino, "intro_v1.wav")) - 2.45 / 0.96) < 0.05
assert "00:00:01,510 --> 00:00:02,552" in open(os.path.join(destino, "intro_v1.srt"), encoding="utf-8").read()
generar()
generar()
assert os.path.exists(os.path.join(destino, "intro.wav")) and os.path.exists(os.path.join(destino, "intro_2.wav"))
lote = generar(t="Primera línea.\n\nSegunda línea.", lineas=True, nombre="anuncio")
assert {"anuncio_1.mp3", "anuncio_2.mp3"} <= set(os.listdir(destino)) and len(lote[4]) >= 4
rapido = generar(texto_muestra="", t="Hola.", velocidad=1.25, nombre="", carpeta="", idioma="Inglés")
hecho = os.path.join(carpeta, "clonador_voz", "audios", "hola.wav")
assert abs(logica.duracion(hecho) - 0.8) < 0.05 and "solo timbre" in rapido[5]
print("generar, nombre, carpeta, lote y subtítulos: OK")

# la carpeta nunca sale de la base
for peligrosa in ("../../etc", "/etc/x", "..\\..\\y"):
    assert os.path.realpath(logica.carpeta_destino(carpeta, peligrosa)).startswith(os.path.realpath(carpeta))
print("carpeta segura: OK")

# texto: números, pronunciación, pausas y diálogo
assert logica.leer_numeros("Cuesta $25 y es 50% de MP3 en A100.", "es") == (
    "Cuesta veinticinco pesos y es cincuenta por ciento de MP3 en A100.")
assert logica.pronunciar("Mis Nike y nikes", "Nike = Naiki") == "Mis Naiki y nikes"
partes = logica.guion("Hola [pausa 2] adiós.\nMi voz ñ: qué tal.\nNadie: igual.", ["Mi Voz Ñ"])
assert [(v, f, p) for v, f, p in partes] == [(None, "Hola", 2.0), (None, "adiós.", 0.6), ("Mi Voz Ñ", "qué tal.", 0.6),
                                            (None, "Nadie: igual.", 0.6)], partes
assert logica.parecido("Cuesta 25 pesos", "cuesta veinticinco pesos.", "es") == 1.0
assert len(logica.recortar_silencio(np.r_[np.zeros(24000), np.ones(24000) * .5, np.zeros(24000)], 24000)) < 30000
print("números, pronunciación, pausas y diálogo: OK")

# revisión: repite lo que sale mal y avisa si no lo logra
oidos = iter(["cualquier cosa", "esto debe decir exactamente lo pedido"])
app.modelos.oir = lambda audio, f, idioma: next(oidos)
llamadas.clear()
r = generar(t="Esto debe decir exactamente lo pedido", revisar=True, nombre="revisado")
assert len(llamadas) == 2 and llamadas[1][2] != llamadas[0][2] and "repitió 1" in r[5] and "Escucha" not in r[5]
app.modelos.oir = lambda audio, f, idioma: "nada que ver"
llamadas.clear()
r = generar(t="Esto debe decir exactamente lo pedido", revisar=True, nombre="dudoso")
assert len(llamadas) == 3 and "Escucha estas partes" in r[5]
print("revisión automática: OK")

# diálogo sin muestra, música y video
r = generar(t="Mi Voz Ñ: hola a todos, $5.", muestra_=None, nombre="dialogo", musica=tono, con_video=True,
            diccionario="todos = todas")
assert llamadas[-1][0] == "hola a todas cinco pesos." and llamadas[-1][3] == texto
assert os.path.getsize(os.path.join(destino, "dialogo.mp4")) > 0 and any(p.endswith(".mp4") for p in r[3])
assert "hola a todos, $5." in open(os.path.join(destino, "dialogo.srt"), encoding="utf-8").read()
varios = generar(t="Uno.\nDos.", lineas=True, nombre="zip", revisar=False)
assert varios[3][0].endswith(".zip")
assert app.leer_diccionario() == ""
print("diálogo, música, video y zip: OK")

# muestra desde un segundo y con limpieza de ruido
_, _, aviso = app.nueva_muestra(tono, 5, True)
assert "Muestra lista" in aviso

# limpieza: nada que se lea como signo
sucio = '## Hola 😀 **mundo** — (esto es); «raro»... ¡¡Ya!! Sr. Pérez & Cía: ver https://x.com/a\n- Punto uno'
limpio = logica.limpiar(sucio)
assert not any(c in limpio for c in "#*—();:«»😀&") and "https" not in limpio, limpio
assert "señor Pérez y Cía" in limpio and limpio.endswith("Punto uno"), limpio
assert logica.limpiar("Mi Voz Ñ: hola [pausa 2] ya a las 3:30\n\n***\nfin", ["Mi Voz Ñ"]) == (
    "Mi Voz Ñ: hola [pausa 2] ya a las 3:30\n\nfin")
assert logica.quitar_comas("hola, qué tal, son 1,500") == "hola qué tal son 1,500"
assert logica.dice_signos("hola, qué tal", "hola coma qué tal") and not logica.dice_signos("se quedó en coma", "en coma")
poema = "Caminante no hay camino\nse hace camino al andar\nal andar se hace el camino\n\ny al volver la vista atrás"
assert logica.detectar_estilo(poema) == "Poema"
assert logica.detectar_estilo("¡Gran oferta solo por hoy!") == "Anuncio"
assert logica.detectar_estilo("Había una vez un niño. Vivía en un pueblo.") == "Narración"
assert [p for _, _, p in logica.guion("uno\ndos\n\ntres", [], 0.75, 1.5)] == [0.75, 1.5, 0.75]
assert [p for _, _, p in logica.guion("uno [pausa 3]\ndos", [], 0.5)] == [3.0, 0.5]
assert logica.mismas_palabras("hola mundo cruel", "Hola, mundo.\nCruel.")
assert not logica.mismas_palabras("hola mundo cruel", "Hola, querido mundo maravilloso.")
assert logica.detectar_idioma("Hola a todos, este es mi canal de cocina") == "Español"
assert logica.detectar_idioma("This is the story of my life and it was good") == "Inglés"
assert logica.detectar_idioma("Hoje eu vou falar com você sobre o meu canal, não é muito") == "Portugués"
assert logica.detectar_idioma("Привет мир") == "Ruso" and logica.detectar_idioma("Ok") == "Español"
# muestra automática: limpia solo si hay ruido y recorta las largas en una pausa
def sonido(nombre, fuente, *filtros):
    ruta = os.path.join(carpeta, nombre)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", fuente, *filtros, ruta], check=True)
    return ruta
con_soplido = sonido("soplido.wav", "aevalsrc=0.3*sin(2*PI*220*t)*gt(mod(t\\,2)\\,0.7)+0.06*(random(0)-0.5):d=12")
assert logica.tiene_ruido(con_soplido) and not logica.tiene_ruido(tono)
larga = sonido("larga.wav", "aevalsrc=0.3*sin(2*PI*220*t)*not(between(t\\,12\\,12.6)):d=30")
assert 12 <= logica.preparar_referencia(larga, os.path.join(carpeta, "cortada.wav")) <= 12.8
print("automático: idioma, ruido y recorte: OK")
print("limpieza y estilos: OK")

# editor con IA: se usa si respeta las palabras; si no, se queda tu texto
app.modelos.editar = lambda msgs: msgs[1]["content"].replace(" y ", ",\ny ")
nuevo, aviso = app.ordenar("era de noche y llovía mucho", "Narración")
assert nuevo == "era de noche\ny llovía mucho" and "cambiar" not in aviso
app.modelos.editar = lambda msgs: "Otra cosa completamente distinta."
nuevo, aviso = app.ordenar("era de noche 😀 y llovía", "Automático")
assert nuevo == "era de noche y llovía" and "cambiar palabras" in aviso
assert app.preparar_texto("hola a todos", "Poema", "Español")[1] == "hola a todos"
llamadas.clear()
app.modelos.editar = lambda msgs: "Hola, amigos.\nBienvenidos, todos."
r = generar(t="hola amigos bienvenidos todos", estilo="Poema", con_ia=True, nombre="ia")
assert [c[0] for c in llamadas] == ["Hola amigos.", "Bienvenidos todos."] and "estilo Poema" in r[5], llamadas
assert "Hola, amigos." in open(os.path.join(destino, "ia.srt"), encoding="utf-8").read()
print("editor con IA: OK")

for cambios in ({"permiso": False}, {"muestra_": None}, {"t": "  "}):
    try:
        generar(**cambios)
        raise AssertionError("debió fallar")
    except Error:
        pass
app.borrar_voz("Mi Voz Ñ")
assert app.voces.lista() == []
print("validaciones y borrar: OK")
