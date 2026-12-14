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
r = app.cambiar_modo(app.GUARDADA, None, (None, ""))
assert r[1] == {"visible": True} and r[0] == {"visible": False} and r[4] == texto and "«Mi Voz Ñ»" in r[5], r
r = app.cambiar_modo(app.NUEVA, "Mi Voz Ñ", (None, ""))
assert r[3] is None and "graba o sube" in r[5]
assert app.cambiar_modo(app.NUEVA, None, (muestra, "hola"))[3:5] == (muestra, "hola")
assert app.cambiar_modo(app.VARIAS, "Mi Voz Ñ", (muestra, "hola"))[3] is None
assert app.agregar_linea("Ana", "Leo: hola\n")[0] == "Leo: hola\nAna: " and app.agregar_linea("Ana", "")[0] == "Ana: "
assert [v for v, _, _ in logica.guion("Ana: uno\ndos\nLeo: tres", ["Ana", "Leo"], seguir=True)] == ["Ana", "Ana", "Leo"]
assert [v for v, _, _ in logica.guion("Ana: uno\ndos", ["Ana"])] == ["Ana", None]
assert app.voces.reciente() == "Mi Voz Ñ"
print("guardar voz: OK")

# generar: nombre y carpeta elegidos, sin pisar lo anterior
llamadas = []
app.modelos.voz = lambda cual: None
app.modelos.hablar = lambda cual, t, idioma, m, tm, semilla, expresividad=0.9, instruccion=None: (
    llamadas.append((t, idioma, semilla, tm)) or (np.ones(24000) * 0.1, 24000))


def generar(texto_muestra=texto, t="Uno.\nDos.", versiones=1, velocidad=1.0, carpeta="Mis videos/voz", nombre="intro",
            lineas=False, muestra_=muestra, permiso=True, idioma="Español", revisar=False, **mas):
    return app.generar(muestra_, texto_muestra, t, idioma, "Calidad (1.7B)", versiones, velocidad, 7, carpeta, nombre,
                       lineas, permiso, revisar=revisar, **mas)


destino = os.path.join(carpeta, "Mis videos", "voz")
salida = generar(versiones=2)
assert sorted(os.listdir(destino)) == [f"intro_v{v}.{e}" for v in (1, 2) for e in ("mp3", "srt", "wav")]
assert [c[2] for c in llamadas] == [10007, 10008, 11007, 11008] and llamadas[0][1] == "Spanish"
assert salida[0]["value"].startswith(app.TEMP) and salida[1]["visible"] and len(salida[5]) == 5
assert abs(logica.duracion(os.path.join(destino, "intro_v1.wav")) - 2.45 / 0.96) < 0.05
assert "00:00:01,510 --> 00:00:02,552" in open(os.path.join(destino, "intro_v1.srt"), encoding="utf-8").read()
generar()
generar()
assert os.path.exists(os.path.join(destino, "intro.wav")) and os.path.exists(os.path.join(destino, "intro_2.wav"))
lote = generar(t="Primera línea.\n\nSegunda línea.", lineas=True, nombre="anuncio")
assert {"anuncio_1.mp3", "anuncio_2.mp3"} <= set(os.listdir(destino)) and len(lote[6]) >= 4
rapido = generar(texto_muestra="", t="Hola.", velocidad=1.25, nombre="", carpeta="", idioma="Inglés")
hecho = os.path.join(carpeta, "clonador_voz", "audios", "hola.wav")
assert abs(logica.duracion(hecho) - 0.8) < 0.05 and "solo timbre" in rapido[7]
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
assert len(llamadas) == 2 and llamadas[1][2] != llamadas[0][2] and "repitió 1" in r[7] and "Escucha" not in r[7]
app.modelos.oir = lambda audio, f, idioma: "nada que ver"
llamadas.clear()
r = generar(t="Esto debe decir exactamente lo pedido", revisar=True, nombre="dudoso")
assert len(llamadas) == 3 and "Escucha estas partes" in r[7]
print("revisión automática: OK")

# diálogo sin muestra, música y video
r = generar(t="Mi Voz Ñ: hola a todos, $5.", muestra_=None, nombre="dialogo", musica=tono, con_video=True,
            diccionario="todos = todas")
assert llamadas[-1][0] == "hola a todas cinco pesos." and llamadas[-1][3] == texto
assert os.path.getsize(os.path.join(destino, "dialogo.mp4")) > 0 and any(p.endswith(".mp4") for p in r[5])
assert "hola a todos, $5." in open(os.path.join(destino, "dialogo.srt"), encoding="utf-8").read()
varios = generar(t="Uno.\nDos.", lineas=True, nombre="zip", revisar=False)
assert varios[5][0].endswith(".zip")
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
assert [c[0] for c in llamadas] == ["Hola amigos.", "Bienvenidos todos."] and "estilo Poema" in r[7], llamadas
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


# ---------------- AP Voces: biblioteca, frases, efectos, formatos, respaldo y herramientas
import zipfile

import extras

assert extras.estimar("uno dos tres cuatro cinco [pausa 2]") == (5, 2.0)
assert "0:02" in extras.contador("uno dos tres cuatro cinco") and "Escribe" in extras.contador("")
app.guardar_voz("Ana", muestra, "hola soy ana", True)
llamadas.clear()
r = generar(t="Primera frase.\nSegunda frase.", nombre="app", carpeta="ap", efecto="Eco suave",
            formatos=list(extras.FORMATOS), con_video=True, forma_video="Cuadrado (Instagram)")
ap = os.path.join(carpeta, "ap")
assert {"app.wav", "app.mp3", "app.srt", "app.ogg", "app.m4a", "app.mp4"} == set(os.listdir(ap)), os.listdir(ap)
tam = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                      "-of", "csv=p=0", os.path.join(ap, "app.mp4")], capture_output=True, text=True).stdout.strip()
assert tam == "1080,1080", tam
fichas = app.biblioteca.listar("primera frase")
assert len(fichas) == 1 and fichas[0]["voz"] == "Voz nueva" and "Primera frase." in fichas[0]["texto"], fichas
print("efectos, formatos, video y biblioteca: OK")

antes = len(llamadas)
opciones = app.frases_del_ultimo()[0]["choices"]
assert [o[1] for o in opciones] == ["0:0", "0:1"], opciones
rehecho = app.rehacer_frase("0:1")
assert len(llamadas) == antes + 1 and llamadas[-1][0] == "Segunda frase." and "frase 2" in rehecho[-1], llamadas[-2:]
assert len(app.biblioteca.listar("primera frase")) == 1
print("repetir una frase: OK")

id = fichas[0]["id"]
assert app.biblioteca.favorito(id)["favorito"] and app.biblioteca.listar(solo_favoritos=True)[0]["id"] == id
assert app.usar_texto(id)[0] == "Primera frase.\nSegunda frase."
assert app.ver_audio(id)[0].endswith("app.mp3")
app.borrar_audio(id, "", False)
assert not os.listdir(ap) and app.biblioteca.abrir(id) is None
assert app.biblioteca.abrir("../../etc") is None
print("favoritos, reutilizar y borrar: OK")

assert app.voces.renombrar("Ana", "Ana alegre") == "Ana alegre" and "Ana" not in app.voces.lista()
app.guardar_voz("Leo", muestra, "hola soy leo", True)
try:
    app.voces.renombrar("Ana alegre", "Leo")
    raise AssertionError("dejó dos voces con el mismo nombre")
except ValueError:
    pass
paquete = app.respaldar_voces()
otra = logica.Voces(tempfile.mkdtemp())
assert extras.importar_voces(otra, paquete) == 2 and sorted(otra.lista()) == sorted(app.voces.lista())
assert extras.importar_voces(otra, paquete) == 2 and len(otra.lista()) == 4  # no sobrescribe
malo = os.path.join(carpeta, "malo.zip")
with zipfile.ZipFile(malo, "w") as z:
    z.writestr("../fuera.json", '{"nombre": "x"}')
    z.writestr("../fuera.wav", "x")
    z.writestr("roto.json", '{"nombre": "roto"}')
    z.writestr("roto.wav", "no soy un audio")
for ruta in (malo, __file__):
    try:
        extras.importar_voces(otra, ruta)
        raise AssertionError("aceptó un respaldo malo")
    except ValueError:
        pass
assert len(otra.lista()) == 4
print("renombrar y respaldo de voces: OK")

def segundos_de(ruta):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", ruta],
                                capture_output=True, text=True).stdout)


app.modelos.detallar = lambda ruta: ("hola mundo", [{"timestamp": (0.0, 1.5), "text": " hola mundo"}])
texto_t, archivos_t = app.a_texto(tono)
assert texto_t == "hola mundo" and "00:00:01,500" in open(archivos_t[1], encoding="utf-8").read()
assert segundos_de(app.limpiar_archivo(tono)) > 10
assert abs(segundos_de(app.unir_archivos([corto, corto], 0.5)) - 2.5) < 0.15
assert app.convertir_archivo(corto, next(iter(extras.FORMATOS))).endswith(".ogg")
estrellas, consejos = extras.calidad_muestra(corto)
assert estrellas < 5 and any("más" in c for c in consejos), (estrellas, consejos)
assert "★" in extras.informe_calidad(tono)
for nombre_p, plantilla_p in extras.PLANTILLAS.items():
    assert logica.mismas_palabras(plantilla_p, logica.limpiar(plantilla_p)), nombre_p
for filtro in extras.EFECTOS:
    wav_p = os.path.join(carpeta, "efecto.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", corto, wav_p], check=True)
    extras.aplicar_efecto(wav_p, wav_p[:-4] + ".mp3", filtro)
print("herramientas y plantillas: OK")

app.codigo_qr = lambda direccion: "imagen de " + direccion
app.web.share_url = "https://abc.gradio.live"
assert app.enlace_movil()[0] == "imagen de https://abc.gradio.live" and "abc.gradio.live" in app.enlace_movil()[1]
app.web.share_url = None
assert app.enlace_movil()[0] is None
print("enlace para el celular: OK")


# ---------------- emociones, risas, varias tomas, hasta 5 voces, mejorar/deshacer y copias
import emocion

assert [p[1] for p in logica.guion("Hola [triste] me voy. jajaja qué risa [pausa 2]", [])] == [
    "Hola", "me voy.", "jajaja", "qué risa"]
pedidas = []
g = logica.guion("[alegre] Bien.\nNormal [suspiro]", [], emociones=pedidas)
assert pedidas == ["alegre", None, "suspiro"] and [p[1] for p in g] == ["Bien.", "Normal", "[suspiro]"], (g, pedidas)
limpio = logica.limpiar("[Triste] Adiós (amigo) jajaja [pausa 2]")
assert limpio == "[triste] Adiós, amigo, jajaja [pausa 2]", limpio
assert not logica.mismas_palabras("[triste] hola", "hola")
assert emocion.leer_emociones("1: triste\n2) alegre\n3: raro", ["a", "b", "lo siento"]) == ["triste", "alegre", "triste"]
assert emocion.detectar_emocion("¡Qué bien!") == "alegre" and emocion.detectar_emocion("La mesa.") == "normal"
assert abs(emocion.semejanza([1, 0], [1, 0]) - 1) < 1e-6 and emocion.semejanza(None, [1]) is None
print("marcas, risas y emociones: OK")

risa = os.path.join(carpeta, "risa.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=700:duration=0.8", risa], check=True)
app.voces.guardar("Eva", muestra, "hola soy eva")
app.guardar_emocion("Eva", "risa", risa, True)
app.modelos.transcribir = lambda ruta: "estoy triste"
app.guardar_emocion("Eva", "triste", tono, True)
assert app.voces.extras("Eva") == ["triste", "risa"] and "risa" in app.lista_emociones("Eva")
usadas_muestras = []
hablar_antes = app.modelos.hablar
def hablar_anotando(*a, **k):
    usadas_muestras.append((a[1], a[4]))
    return hablar_antes(*a, **k)
app.modelos.hablar = hablar_anotando
app.modelos.editar = lambda m: "1: triste\n2: normal"
muestra_eva = app.voces.abrir("Eva")[0]
r = generar(muestra_=muestra_eva, texto_muestra="hola soy eva", t="Me voy lejos. jajaja Nos vemos.",
            nombre="emo", carpeta="emo")
assert [f for f, _ in usadas_muestras] == ["Me voy lejos.", "Nos vemos."], usadas_muestras  # la risa es la grabada
assert usadas_muestras[0][1] == "estoy triste" and usadas_muestras[1][1] == "hola soy eva", usadas_muestras
assert "Cómo lo sentí" in r[7] and "triste" in r[7]
assert app.ultimos[0]["plan"][1]["clip"].endswith("risa.wav")
print("muestras por emoción y risa real: OK")

# varias tomas: se queda con la que dice bien el texto y más se parece
oidos = iter(["nada que ver", "uno dos tres cuatro", "uno dos tres cuatro"])
parecidos = iter([[1, 0], [0.5, 0.9], [0.2, 1.0], [0.9, 0.1]])
app.modelos.oir = lambda a, f, i: next(oidos)
app.huella_de = lambda audio=None, frecuencia=24000, ruta=None: [1, 0] if ruta else next(parecidos)
contadas = []
app.modelos.hablar = lambda *a, **k: (contadas.append(a) or hablar_antes(*a, **k))
toma, repetidas = app.decir("Calidad (1.7B)", "uno dos tres cuatro", "Español", (muestra_eva, "x"), 1, 0.9, True, "", False, 3)
assert len(contadas) == 3 and toma["nota"] > 0.9 and repetidas == 0, (len(contadas), toma["nota"], repetidas)
assert toma["voz"] == emocion.semejanza([1, 0], [0.5, 0.9])
app.huella_de = lambda audio=None, frecuencia=24000, ruta=None: None
app.modelos.oir = lambda a, f, i: "uno dos tres cuatro"
print("varias tomas y la mejor: OK")

# mejorar solo, deshacer y copias de respaldo
app.modelos.hablar = hablar_antes
app.ultimos[0]["notas"][0] = dict(nota=0.2, voz=None)
pieza_antes = app.ultimos[0]["piezas"][0]
app.modelos.oir = lambda a, f, i: "Me voy lejos."
m = app.mejorar_solo()
assert "mejoré 1" in m[-1] and app.ultimos[0]["notas"][0]["nota"] > 0.9, m[-1]
ficha = app.biblioteca.listar("me voy lejos")[0]
assert len(app.biblioteca.copias(ficha["id"])) == 1
assert "anterior" in app.deshacer()[-1] and app.ultimos[0]["piezas"][0] is pieza_antes
assert len(app.biblioteca.copias(ficha["id"])) == 2
app.restaurar_copia(ficha["id"])
assert len(app.biblioteca.copias(ficha["id"])) == 1
assert app.ultimos[0]["notas"][0]["nota"] == 0.2  # deshacer también devuelve sus notas
print("mejorar solo, deshacer y copias: OK")

# hasta cinco voces con el mismo texto
app.modelos.oir = lambda a, f, i: "hola a todos"
r = generar(t="Hola a todos.", nombre="cinco", carpeta="cinco", muestra_=None,
            modo_voz=app.COMPARAR, comparar=app.voces.lista()[:3] + ["no existe"], nivel="Rápido")
hechos = [a for a in os.listdir(os.path.join(carpeta, "cinco")) if a.endswith(".mp3")]
assert len(hechos) == 3 and [x["visible"] for x in r[:5]] == [True, True, True, False, False], (hechos, r[:5])
assert r[0]["label"] in app.voces.lista() and r[5][0].endswith(".zip")
try:
    generar(t="x", modo_voz=app.COMPARAR, comparar=[])
    raise AssertionError("generó sin voces")
except AssertionError:
    raise
except Exception as e:
    assert "al menos una voz" in str(e)
print("hasta cinco voces: OK")

# las emociones viajan con la voz: renombrar, respaldar, importar y borrar
app.voces.renombrar("Eva", "Eva dos")
assert app.voces.extras("Eva dos") == ["triste", "risa"] and not app.voces.extras("Eva")
paquete = app.respaldar_voces()
nueva_cuenta = logica.Voces(tempfile.mkdtemp())
extras.importar_voces(nueva_cuenta, paquete)
assert nueva_cuenta.extras("Eva dos") == ["triste", "risa"]
app.voces.borrar("Eva dos")
assert not app.voces.extras("Eva dos")
assert app.poner_marca("Risa", "Hola")[0] == "Hola jajaja " and app.poner_marca("Triste", "")[0] == "[triste] "
for n in extras.PLANTILLAS:
    assert logica.guion(extras.PLANTILLAS[n], [])
print("emociones en respaldo y marcas: OK")


# ---------------- instrucción de emoción, prueba a ciegas y volumen de audiolibro
ordenes = []
app.modelos.hablar = lambda *a, **k: (ordenes.append((a[1], k.get("instruccion"))) or hablar_antes(*a))
app.modelos.oir = lambda a, f, i: "me voy"
app.modelos.editar = lambda m: "1: triste"
muestra_voz = app.voces.abrir(app.voces.lista()[0])[0]
r = generar(muestra_=muestra_voz, texto_muestra="hola", t="Me voy.", nombre="orden", carpeta="orden")
assert ordenes == [("Me voy.", emocion.INSTRUCCIONES["triste"])], ordenes
assert "instrucción de emoción" in r[7] and app.ultimos[0]["notas"][0]["instruccion"]
ordenes.clear()
generar(muestra_=muestra_voz, texto_muestra="hola", t="Me voy.", nombre="sin", carpeta="orden", instruir=False)
assert ordenes[0][1] is None
ordenes.clear()
generar(muestra_=muestra_voz, texto_muestra="hola", t="Me voy.", nombre="rapido", carpeta="orden", nivel="Rápido")
assert ordenes[0][1] is None  # el modelo pequeño no acepta instrucciones
ordenes.clear()
app.modelos.oir = lambda a, f, i: "otra cosa distinta"  # la instrucción estropea la frase
generar(muestra_=muestra_voz, texto_muestra="hola", t="Me voy.", nombre="mala", carpeta="orden", revisar=True)
assert [o is not None for _, o in ordenes] == [True, True, False], ordenes
print("instrucción de emoción: OK")

app.modelos.oir = lambda a, f, i: "me voy"
generar(muestra_=muestra_voz, texto_muestra="hola", t="Me voy.", nombre="ciega", carpeta="orden")
for letra_nueva in (True, False):
    ordenes.clear()
    antes = app.ultimos[0]["piezas"][0]
    tenia = app.ultimos[0]["notas"][0]["instruccion"]
    fila, a, b, _ = app.preparar_ciego("0:0")
    assert fila["visible"] and os.path.getsize(a) and os.path.getsize(b)
    assert (ordenes[0][1] is None) == bool(tenia)  # la otra toma va al revés
    letra = "AB"[[q for q, _ in app.ciego["par"]].index("la nueva" if letra_nueva else "la que ya tenías")]
    salida = app.elegir_ciego(letra)
    assert salida[-1]["visible"] is False and ("la nueva" in salida[-2]) == letra_nueva, salida[-2]
    assert (app.ultimos[0]["piezas"][0] is not antes) == letra_nueva
try:
    app.elegir_ciego("A")
    raise AssertionError("eligió sin prueba")
except AssertionError:
    raise
except Exception as e:
    assert "ya no vale" in str(e)
print("prueba a ciegas: OK")

r = generar(muestra_=muestra_voz, texto_muestra="hola", t="Me voy.", nombre="libro", carpeta="orden",
            parejo="Audiolibro")
libro = os.path.join(carpeta, "orden", "libro.wav")
medio, pico = extras.medir_volumen(libro)
assert -23 <= medio <= -18 and pico <= -3, (medio, pico)
info_audio = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate,channels", "-of",
                             "csv=p=0", libro.replace(".wav", ".mp3")], capture_output=True, text=True).stdout.strip()
assert info_audio == "44100,1" and "Audiolibro: volumen medio" in r[7], info_audio
print("volumen de audiolibro: OK")


# ---------------- oír cada frase mientras se genera
import inspect

parametros = inspect.signature(app.generar).parameters
pedidos = dict(muestra=muestra_voz, texto_muestra="hola", texto="Uno.\nDos.", idioma="Español", modelo="Calidad (1.7B)",
               versiones=1, velocidad=1.0, semilla=7, carpeta="vivo", nombre="vivo", por_parrafos=False, permiso=True,
               revisar=False)
argumentos = [pedidos.get(n, p.default) for n, p in parametros.items() if n != "al_vuelo"]
argumentos[list(parametros).index("progress")] = lambda *a, **k: None
tandas = list(app.en_vivo(*argumentos))
assert len(tandas) == 3 and all(t[0][0] == 24000 and len(t[0][1]) > 0 for t in tandas[:2]), [len(t) for t in tandas]
assert len({len(t) for t in tandas}) == 1 and tandas[-1][1]["visible"] and list(inspect.signature(app.en_vivo).parameters)[-1] == "progress"
argumentos[list(parametros).index("permiso")] = False
try:
    list(app.en_vivo(*argumentos))
    raise AssertionError("generó sin permiso")
except AssertionError:
    raise
except Exception as e:
    assert "permiso" in str(e)
print("oír mientras se genera: OK")

# actor y entrenar: cada uno corre en su entorno; aquí un «python» de mentira hace su parte
import shutil
import talleres

entornos = tempfile.mkdtemp()
talleres.ENTORNOS = entornos
falso = f"""#!{sys.executable}
import os, shutil, sys
orden, a = sys.argv[1], dict(zip(sys.argv[2::2], sys.argv[3::2]))
def crear(ruta, texto="x"):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    open(ruta, "w").write(texto)
if orden == "motor_actor.py":
    shutil.copy(a["--fuente"], a["--salida"])
elif orden == "preparar.py":
    assert os.listdir(a["--origen"]) and a["--idioma"] == "spanish"
    crear(a["--carpeta"] + "/referencia.wav"); crear(a["--carpeta"] + "/referencia.txt", "hola")
elif orden == "ajustar.py":
    if a["--nombre"] == "falla":
        sys.exit("se acabó la memoria")
    crear(a["--salida"] + "/checkpoint-epoch-" + str(int(a["--vueltas"]) - 1) + "/config.json", "{{}}")
elif orden == "probar.py":
    crear(a["--salida"] + "/entrenada.wav")
    if os.path.exists(a["--entrenado"] + "/referencia.wav"):
        crear(a["--salida"] + "/clonada.wav")
"""
for nombre_entorno in ("actor", "entrenar"):
    ruta = talleres.python_de(nombre_entorno)
    os.makedirs(os.path.dirname(ruta))
    open(ruta, "w").write(falso)
    os.chmod(ruta, 0o755)
    open(os.path.join(entornos, f"env_{nombre_entorno}", ".listo"), "w").close()

muestra_voz = os.path.join(carpeta, "actuacion.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=2", muestra_voz], check=True)
app.voces.guardar("Para actor", muestra_voz, "hola")
wav, descargas_actor = app.actor(muestra_voz, "Para actor", True, progress=lambda *a, **k: None)
assert os.path.getsize(wav) > 1000 and descargas_actor[0].endswith(".mp3") and os.listdir(os.path.join(app.BASE, "audios_actor"))
for datos, esperado in (((muestra_voz, "Para actor", False), "permiso"), ((None, "Para actor", True), "actuación"),
                        ((muestra_voz, None, True), "Elige una voz")):
    try:
        app.actor(*datos, progress=lambda *a, **k: None)
        raise AssertionError("debió fallar")
    except AssertionError:
        raise
    except Exception as e:
        assert esperado in str(e), e
print("modo actor en la web: OK")


def esperar():
    app.entreno.hilo.join(30)


for datos, esperado in (([None, "Yo", "Español", 3, True, False], "permiso"),
                        ([None, "Yo", "Español", 3, True, True], "Sube tus grabaciones")):
    try:
        app.entrenar(*datos)
        raise AssertionError("debió fallar")
    except AssertionError:
        raise
    except Exception as e:
        assert esperado in str(e), e
app.entrenar([muestra_voz], "Mi Voz", "Español", 3, True, True)
esperar()
assert app.entreno.listo and "Terminado" in app.entreno.estado(), app.entreno.estado()
assert os.path.isfile(os.path.join(carpeta, "entrenadas", "mi_voz", "referencia.wav"))
assert list(app.entreno.entrenadas()) == ["mi_voz"]
entrenada, clonada = app.probar_entrenada("mi_voz", "Hola", "Español", progress=lambda *a, **k: None)
assert os.path.exists(entrenada) and clonada
app.entrenar([muestra_voz], "falla", "Español", 3, False, True)
esperar()
assert "No se pudo" in app.entreno.estado() and "memoria" in app.entreno.estado()
assert not app.uso["ocupado"]
# mientras entrena no se genera ni se convierte
with mock.patch.object(app.entreno, "activo", lambda: True):
    for llamada in (lambda: app.libre(), lambda: app.actor(muestra_voz, "Para actor", True),
                    lambda: app.probar_entrenada("mi_voz", "Hola", "Español")):
        try:
            llamada()
            raise AssertionError("debió esperar")
        except AssertionError:
            raise
        except Exception as e:
            assert "entrenando" in str(e), e
shutil.rmtree(entornos)
print("entrenar en la web: OK")
