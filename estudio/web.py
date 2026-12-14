"""Panel web del estudio de series."""
import html
import os
import queue
import secrets
import shutil
import subprocess
import threading
import time
import traceback

import gradio as gr
import psutil

from avance import avance, reloj
from iconos import CSS_ICONOS
from modelos import GUIONISTAS, TIEMPOS, bajar_todos
from motor import Motor
from serie import (FORMATOS, VOCES, Serie, crear_desde_idea, crear_cuadros, escribir_episodio, guion_editable, leer_json,
                   producir_episodio, producir_temporada, slug, unir_temporada)

RAIZ = os.environ.get("CARPETA_SERIES", "/content/series")
os.makedirs(RAIZ, exist_ok=True)

EN_DRIVE = os.environ.get("EN_DRIVE") == "1"
MARCA_APAGAR = "/content/apagar"
apagar = threading.Event()
al_terminar = {"apagar": False}
cola = queue.Queue()
estado = {"serie": None, "resultado": None, "fase": "Listo", "pct": 0, "detalle": "", "version": 0, "guion": 0, "registro": [],
          "inicio": None, "escena": None, "modelos": "", "informes": []}


def avisar(fase, pct=0, detalle=""):
    estado.update(fase=fase, pct=max(0, min(100, int(pct))), detalle=detalle)


motor = Motor(avisar)


avance.recordar_en(os.path.join(RAIZ, "tiempos_aprendidos.json"))
_equipo = []


def equipo():
    """La GPU y la RAM de este entorno, para el informe."""
    if not _equipo:
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        except Exception:
            gpu = "GPU desconocida"
        _equipo.append(f"{gpu}, {psutil.virtual_memory().total / 1e9:.0f} GB de RAM")
    return _equipo[0]


def escena_lista(clip):
    estado["escena"] = clip


def precargar():
    """Baja los modelos mientras la web ya está abierta, para no esperar antes de ver el enlace."""
    def van(listos, total):
        estado["modelos"] = "Modelos listos en el disco" if listos == total else f"Bajando modelos: {listos} de {total}"

    errores = bajar_todos(van)
    if errores:
        estado["modelos"] = "No se pudo bajar " + "; ".join(errores)[:200]


def trabajador():
    while True:
        nombre, funcion, plan = cola.get()
        motor.cancelar = False
        estado.update(inicio=time.time(), escena=None)
        avance.empezar(nombre, plan() if plan else None)
        try:
            avisar(nombre, 0)
            funcion()
            if motor.cancelar:
                avisar("Detenido", 0, nombre)
                resultado = "detenido"
            else:
                avisar("Listo", 100, nombre)
                resultado = "terminado"
        except Exception as e:
            traceback.print_exc()
            rastro = traceback.format_exc().strip().splitlines()[-8:]
            if type(e).__name__ == "OutOfMemoryError":
                motor.liberar()
                e = "La GPU se quedó sin memoria. Usa un formato rápido o escenas más cortas."
            avisar("Error", 0, str(e)[:300])
            resultado = "error: " + str(e)[:400] + "\n" + "\n".join(rastro)
        cerrar_trabajo(nombre, resultado)
        if al_terminar["apagar"] and cola.empty():
            apagar.set()


def cerrar_trabajo(nombre, resultado):
    """Guarda el informe de tiempos y deja la web al día."""
    duro = reloj(avance.llevo())
    informe = avance.terminar(resultado, equipo(), TIEMPOS)
    estado["informes"].insert(0, informe)
    estado["registro"].insert(0, {"terminado": f"Listo: {nombre} en {duro}", "detenido": f"Detenido: {nombre}"}.get(
        resultado, f"Error en {nombre}: {resultado[7:200].splitlines()[0]}"))
    estado.update(inicio=None, escena=None)  # ya está el video completo
    estado["version"] += 1
    print("\n" + informe + "\n", flush=True)  # también queda en la celda de Colab
    try:
        os.makedirs(os.path.join(RAIZ, "informes"), exist_ok=True)
        with open(os.path.join(RAIZ, "informes", time.strftime("%Y%m%d_%H%M%S") + ".txt"), "w", encoding="utf-8") as f:
            f.write(informe + "\n")
    except OSError:
        traceback.print_exc()


def encolar(nombre, funcion, plan=None):
    cola.put((nombre, funcion, plan))
    gr.Info(f"En cola: {nombre}")


def plan_de(capitulos, escenas, nuevos=True):
    """Cuántas veces se espera cada paso; se corrige solo cuando ya hay guion."""
    total = capitulos * escenas
    plan = {"guion": capitulos, "textos": capitulos, "cuadro": total, "animar": total, "voz": total, "unir": capitulos}
    if nuevos:
        plan.update(proyecto=1, personaje=2)
    if estado["modelos"] != "Modelos listos en el disco":
        plan["descarga"] = 1
    for clave in ("guion", "imagen", "video"):
        if clave not in getattr(motor, "cargados", {}):
            plan[f"carga_{clave}"] = 1
    return plan


series = {}


def cargar(nombre):
    """Una sola copia en memoria de cada serie, para que un trabajo no pise lo que editas mientras."""
    clave = slug(nombre)
    if clave not in series:
        series[clave] = Serie(RAIZ, nombre)
    return series[clave]


def abrir(nombre):
    if not nombre:
        raise gr.Error("Primero crea o elige una serie.")
    return cargar(nombre)


def seguro(funcion):
    """Convierte los errores de datos en avisos de la web."""
    try:
        return funcion()
    except (ValueError, KeyError) as e:
        raise gr.Error(str(e))


# ---------------------------------------------------------------- acciones

LARGOS = {"Prueba (1 escena)": 1, "Corto (~15 s)": 3, "Medio (~30 s)": 6, "Largo (~60 s)": 12}
FORMAS = ["Vertical (TikTok)", "Horizontal (YouTube)"]


def nombre_formato(forma, rapido):
    base = "Vertical" if forma.startswith("Vertical") else "Horizontal"
    return f"{base} rápido" if rapido else f"{base} 720p"


def serie_en_cache(raiz, nombre):
    return cargar(nombre)


def hacer_capitulos(s, cuantos, idea, escenas):
    """Dibuja lo que falte, escribe, anima y deja el resultado listo para verse."""
    completo = producir_temporada(s, motor, cuantos, idea, escenas, avisar, lambda: motor.cancelar, escena_lista)
    estado["guion"] += 1
    if motor.cancelar:
        return
    estado["resultado"] = completo if cuantos > 1 else s.datos["episodios"][-1].get("video")


def generar(idea, forma, rapido, largo, cuantos, guionista):
    idea = (idea or "").strip()
    if not idea:
        raise gr.Error("Escribe qué video quieres.")

    def hacer():
        estado["resultado"] = None
        motor.guionista(guionista)
        avisar("Inventando la historia y los personajes", 2)
        s = crear_desde_idea(RAIZ, motor, idea, nombre_formato(forma, rapido), abrir=serie_en_cache)
        estado["serie"] = s.datos["nombre"]
        hacer_capitulos(s, int(cuantos), idea, LARGOS[largo])

    pedido = (f"Tu {'serie' if int(cuantos) > 1 else 'video'} ({int(cuantos)} capítulo(s) de {largo}, "
              f"{nombre_formato(forma, rapido)}, guionista {guionista})")
    encolar(pedido, hacer, lambda: plan_de(int(cuantos), LARGOS[largo]))


def generar_video(idea, forma, rapido, largo, guionista):
    generar(idea, forma, rapido, largo, 1, guionista)


def continuar(serie_nombre, idea, largo, guionista):
    seguro(lambda: abrir(serie_nombre))

    def hacer():
        estado["resultado"] = None
        estado["serie"] = serie_nombre
        motor.guionista(guionista)
        hacer_capitulos(abrir(serie_nombre), 1, (idea or "").strip(), LARGOS[largo])

    encolar(f"Siguiente capítulo ({largo})", hacer, lambda: plan_de(1, LARGOS[largo], nuevos=False))


def marcar_apagado(activo):
    if activo and not EN_DRIVE:
        gr.Warning("Activa GUARDAR_EN_DRIVE antes: si se apaga sin Drive se pierde todo.")
        activo = False
    al_terminar["apagar"] = activo
    return activo


def pedir_temporada(serie_nombre, cuantos, idea, cuantas):
    seguro(lambda: abrir(serie_nombre))

    def hacer():
        estado["serie"] = serie_nombre
        producir_temporada(abrir(serie_nombre), motor, int(cuantos), idea or "", int(cuantas),
                           avisar, lambda: motor.cancelar, escena_lista)
        estado["guion"] += 1

    encolar(f"Temporada de {int(cuantos)} episodios", hacer,
            lambda: plan_de(int(cuantos), int(cuantas), nuevos=False))


def pedir_union(serie_nombre):
    seguro(lambda: abrir(serie_nombre))
    encolar("Unir temporada", lambda: unir_temporada(abrir(serie_nombre)))


def ver_temporada(serie_nombre):
    if not serie_nombre:
        return None
    ruta = os.path.join(cargar(serie_nombre).carpeta, "temporada.mp4")
    return ruta if os.path.exists(ruta) else None


def guardar_serie(nombre, premisa, estilo, formato, subtitulos):
    s = seguro(lambda: cargar(nombre))
    s.datos.update(premisa=premisa.strip(), estilo=estilo.strip(), formato=formato, subtitulos=bool(subtitulos))
    s.guardar()
    gr.Info("Serie guardada")
    return gr.update(choices=Serie.lista(RAIZ), value=s.datos["nombre"])


def fotos_personajes(s):
    return [(p["imagen"], p["nombre"]) for p in s.datos["personajes"] if p.get("imagen")]


def elegir_serie(nombre):
    if not nombre:
        return "", "", "", "Horizontal 720p", True, [], 1, "", None, []
    s = cargar(nombre)
    episodios = s.datos["episodios"]
    numero = episodios[-1]["numero"] if episodios else 1
    return (s.datos["nombre"], s.datos["premisa"], s.datos["estilo"], s.datos["formato"], s.datos.get("subtitulos", False),
            fotos_personajes(s),
            numero, *ver_episodio(nombre, numero))


def ver_episodio(serie_nombre, numero):
    if not serie_nombre:
        return "", None, []
    ep = cargar(serie_nombre).episodio(numero or 1)
    if not ep:
        return "", None, []
    cuadros = []
    for i, e in enumerate(ep["escenas"], 1):
        imagen = e.get("cuadro") or e.get("ultimo")
        if imagen and os.path.exists(imagen):
            cuadros.append((imagen, f"Escena {i}"))
    video = ep.get("video")
    return guion_editable(ep), (video if video and os.path.exists(video) else None), cuadros


def probar_voz(voz):
    destino = os.path.join(RAIZ, f"prueba_de_voz_{list(VOCES).index(voz)}.wav")  # un archivo por voz
    motor.voz("Hola, así voy a sonar en tu serie. ¿Qué te parece?", voz, destino)
    return destino


def guardar_voz(serie_nombre, nombre, voz):
    seguro(lambda: abrir(serie_nombre).poner_voz(nombre, voz))
    gr.Info(f"{nombre} ahora usa la voz «{voz}». Vuelve a producir para escucharla.")


def lista_voces(serie_nombre):
    if not serie_nombre:
        return ""
    s = cargar(serie_nombre)
    return "\n".join(f"- **{p['nombre']}**: {s.voz_de(p['nombre'])}" for p in s.datos["personajes"])


def ver_sonido(serie_nombre):
    d = cargar(serie_nombre).datos if serie_nombre else {}
    musica = d.get("musica")
    return (d.get("voces", True), d.get("vol_ambiente", 0.2), d.get("vol_musica", 0.15),
            musica if musica and os.path.exists(musica) else None)


def guardar_sonido(serie_nombre, voces, vol_ambiente, vol_musica):
    s = seguro(lambda: abrir(serie_nombre))
    s.datos.update(voces=bool(voces), vol_ambiente=float(vol_ambiente), vol_musica=float(vol_musica))
    s.guardar()
    gr.Info("Sonido guardado")


def poner_musica(serie_nombre, archivo):
    s = seguro(lambda: abrir(serie_nombre))
    if not archivo:
        raise gr.Error("Sube primero un archivo de música.")
    destino = s.ruta("musica" + os.path.splitext(archivo)[1].lower())
    shutil.copy(archivo, destino)
    s.datos["musica"] = destino
    s.guardar()
    gr.Info("Música puesta. Se oirá en los episodios que produzcas.")
    return destino


def quitar_musica(serie_nombre):
    s = seguro(lambda: abrir(serie_nombre))
    s.datos.pop("musica", None)
    s.guardar()
    return None


def componer_musica(serie_nombre, descripcion, segundos):
    s = seguro(lambda: abrir(serie_nombre))
    if not (descripcion or "").strip():
        raise gr.Error("Describe la música que quieres.")

    def hacer():
        destino = s.ruta("musica.wav")
        motor.musica(descripcion, segundos, destino)
        s.datos["musica"] = destino
        s.guardar()

    encolar("Música de la serie", hacer)


def crear_personaje(serie_nombre, nombre, descripcion, foto, voz):
    s = seguro(lambda: abrir(serie_nombre))
    if not nombre.strip() or not descripcion.strip():
        raise gr.Error("El personaje necesita nombre y descripción.")

    def hacer():
        destino = s.ruta("personajes", f"{secrets.token_hex(4)}.png")
        if foto is not None:
            foto.convert("RGB").save(destino)
        else:
            prompt = (f"{s.datos['estilo']}. Character reference of {nombre}: {descripcion}. "
                      "Full body, front view, neutral pose, plain light background.")
            motor.imagen(prompt, [], (1024, 1024), secrets.randbelow(2**31), destino)
        s.poner_personaje(nombre, descripcion, destino, voz)

    encolar(f"Personaje {nombre}", hacer)


def pedir_guion(serie_nombre, numero, idea, cuantas):
    seguro(lambda: abrir(serie_nombre))

    def hacer():
        escribir_episodio(abrir(serie_nombre), motor, int(numero), idea or "", int(cuantas))
        estado["guion"] += 1

    encolar(f"Guion del episodio {int(numero)}", hacer)


def guardar_guion(serie_nombre, numero, texto):
    if not (texto or "").strip():
        raise gr.Error("Todavía no hay guion. Pulsa «Escribir guion» o usa la pestaña «Crear».")
    seguro(lambda: abrir(serie_nombre).poner_guion(int(numero), leer_json(texto or "")))
    gr.Info("Guion guardado")


def pedir_cuadros(serie_nombre, numero, texto):
    guardar_guion(serie_nombre, numero, texto)
    encolar(f"Cuadros del episodio {int(numero)}",
            lambda: crear_cuadros(abrir(serie_nombre), motor, int(numero), avisar))


def pedir_episodio(serie_nombre, numero, texto, idea="", cuantas=6):
    seguro(lambda: abrir(serie_nombre))
    if (texto or "").strip():
        guardar_guion(serie_nombre, numero, texto)

    def hacer():
        estado["serie"] = serie_nombre
        s = abrir(serie_nombre)
        if not s.episodio(numero):
            escribir_episodio(s, motor, int(numero), idea or "", int(cuantas))
            estado["guion"] += 1
        producir_episodio(s, motor, int(numero), avisar, lambda: motor.cancelar, escena_lista)

    encolar(f"Episodio {int(numero)} completo", hacer)


def rehacer(serie_nombre, numero, escena):
    seguro(lambda: abrir(serie_nombre).rehacer_escena(int(numero), int(escena)))
    gr.Info("Escena borrada. Pulsa «Producir episodio» para rehacer solo lo que falta.")


def nuevo_episodio(serie_nombre):
    s = seguro(lambda: abrir(serie_nombre))
    return s.siguiente_numero(), "", None, []


def detener():
    motor.cancelar = True
    while not cola.empty():
        cola.get_nowait()
    gr.Info("Cola vaciada; se detiene tras el paso actual")


# ---------------------------------------------------------------- panel

def barra(nombre, pct, texto):
    return (f"<div class='med'><div class='fila'><b>{nombre}</b><span>{html.escape(texto)}</span></div>"
            f"<div class='riel'><div style='width:{max(0, min(100, pct)):.0f}%'></div></div></div>")


def panel():
    try:
        salida = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.splitlines()[0]
        uso, usado, total = [float(x) for x in salida.split(",")]
    except Exception:
        uso, usado, total = 0, 0, 1
    ram, disco = psutil.virtual_memory(), shutil.disk_usage("/")
    return (
        barra("GPU", uso, f"{uso:.0f}%")
        + barra("Memoria GPU", 100 * usado / total, f"{usado / 1024:.1f} / {total / 1024:.0f} GB")
        + barra("RAM", ram.percent, f"{ram.percent:.0f}% de {ram.total / 1e9:.0f} GB")
        + barra("Disco", 100 * disco.used / disco.total, f"{disco.used / 1e9:.0f} / {disco.total / 1e9:.0f} GB")
    )


def barra_abajo():
    """Lo que se ve siempre abajo: porcentaje de todo el trabajo, paso actual y tiempo."""
    pct = avance.porcentaje()
    partes = [html.escape(estado["detalle"])] if estado["detalle"] else []
    if estado["inicio"]:
        partes.append(f"lleva {reloj(avance.llevo())}")
        faltan = avance.faltan()
        if faltan is not None:
            partes.append(f"faltan aprox. {reloj(faltan)}")
    if cola.qsize():
        partes.append(f"{cola.qsize()} en cola")
    if estado["modelos"]:
        partes.append(html.escape(estado["modelos"]))
    return (f"<div id='barra'><div class='fila'><b>{html.escape(estado['fase'])}</b><span class='num'>{pct} %</span></div>"
            f"<div class='riel'><div style='width:{pct}%'></div></div><small>{' · '.join(partes)}</small></div>")


def lista_capitulos(nombre):
    if not nombre:
        return []
    return [(f"Episodio {e['numero']}" + ("" if e.get("video") else " (en proceso)"), e["numero"])
            for e in cargar(nombre).datos["episodios"]]


def ver_capitulo(nombre, numero):
    """El video del episodio y sus escenas: las que ya están y las que faltan."""
    ep = cargar(nombre).episodio(numero) if nombre and numero else None
    if not ep:
        return None, []
    partes = []
    for i, e in enumerate(ep["escenas"], 1):
        imagen = e.get("cuadro") or e.get("ultimo")
        if imagen and os.path.exists(imagen):
            partes.append((imagen, f"Escena {i}: " + ("animada" if e.get("clip") else "dibujada")))
    video = ep.get("video")
    return (video if video and os.path.exists(video) else None), partes


def firma(nombre):
    """Cambia cada vez que aparece algo nuevo que mostrar."""
    if not nombre:
        return ()
    return (nombre,) + tuple(
        (e["numero"], os.path.getmtime(e["video"]) if e.get("video") and os.path.exists(e["video"]) else 0,
         sum(1 for x in e["escenas"] if x.get("cuadro")), sum(1 for x in e["escenas"] if x.get("clip")))
        for e in cargar(nombre).datos["episodios"])


def refrescar_vista(abierta, elegido, vista):
    nombre = estado["serie"] if estado["inicio"] and estado["serie"] else abierta
    actual = firma(nombre)
    if actual == vista:
        return gr.skip(), gr.skip(), gr.skip(), vista
    capitulos = lista_capitulos(nombre)
    antes = {x[0]: x for x in (vista or ())[1:]} if vista and vista[0] == nombre else {}
    cambiados = [x[0] for x in actual[1:] if antes.get(x[0]) != x]
    numeros = [n for _, n in capitulos]
    numero = cambiados[-1] if cambiados and antes else elegido if elegido in numeros else (numeros or [None])[-1]
    video, partes = ver_capitulo(nombre, numero)
    return gr.update(choices=capitulos, value=numero), video, partes, actual


def informes():
    return "\n\n".join(estado["informes"][:5])


def refrescar(serie_nombre, numero, visto, visto_guion, visto_serie, vista_escena):
    registro = "\n".join(estado["registro"][:15])
    guion, video, cuadros, fotos = gr.skip(), gr.skip(), gr.skip(), gr.skip()
    nuevo_visto = visto_guion
    temporada, musica = gr.skip(), gr.skip()
    lista, nueva = gr.skip(), visto_serie
    if visto != estado["version"]:
        if estado["serie"] and estado["serie"] != visto_serie:
            nueva = estado["serie"]
            lista = gr.update(choices=Serie.lista(RAIZ), value=nueva)
    if visto != estado["version"] and serie_nombre:
        texto, video, cuadros = ver_episodio(serie_nombre, numero)
        fotos = fotos_personajes(cargar(serie_nombre))
        temporada = ver_temporada(serie_nombre)
        musica = ver_sonido(serie_nombre)[3]
        # el guion solo se reemplaza cuando hay uno nuevo, para no pisar lo que se está editando
        if visto_guion != estado["guion"]:
            guion = texto
            nuevo_visto = estado["guion"]
    escena = (gr.update(value=estado["escena"], visible=bool(estado["escena"]))
              if estado["escena"] != vista_escena else gr.skip())
    return (registro, guion, video, cuadros, fotos, estado["version"], nuevo_visto, temporada, musica, lista, nueva, escena, estado["escena"], informes() if visto != estado["version"] else gr.skip(),
            panel(), estado["informes"][0] if visto != estado["version"] and estado["informes"] else gr.skip())


CSS = """
.gradio-container { width: 100% !important; max-width: 820px !important; margin: 0 auto !important; min-width: 0; }
#portada { display: flex; align-items: center; gap: 12px; padding: 8px 2px 14px;
           border-bottom: 1px solid var(--border-color-primary); }
#portada .logo { font-weight: 700; font-size: .95rem; width: 38px; height: 38px; border-radius: 10px; flex: none;
                 display: grid; place-items: center; border: 1px solid var(--body-text-color); }
#portada h1 { margin: 0; font-size: 1.25rem; font-weight: 600; letter-spacing: -.01em; }
#portada p { margin: 0; font-size: .85rem; color: var(--body-text-color-subdued); }
.gradio-container { padding-bottom: 120px !important; }
#barra { position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000; padding: 10px 18px 8px;
         background: var(--body-background-fill); border-top: 1px solid var(--border-color-primary); }
#barra .num { font-size: 1.3rem; font-weight: 700; }
#barra .fila { align-items: baseline; margin-bottom: 4px; }
#barra .riel { height: 9px; }
#barra small { display: block; margin-top: 4px; color: var(--body-text-color-subdued); }
.med { border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 10px 14px; }
.med { margin-bottom: 8px; }
.fila { display: flex; justify-content: space-between; gap: 10px; font-size: .9rem; margin-bottom: 6px; }
.riel { height: 6px; border-radius: 6px; background: var(--border-color-primary); overflow: hidden; }
.riel div { height: 100%; background: var(--color-accent); transition: width .6s; }
button[role="tab"] { font-weight: 500 !important; }
footer { display: none !important; }
""" + CSS_ICONOS
PORTADA = ("<div id='portada'><div class='logo'>AP</div><div><h1>AP Estudio</h1>"
           "<p>De una idea a un video con personajes fijos y episodios que continúan.</p></div></div>")
TEMA = gr.themes.Base(primary_hue="indigo", neutral_hue="zinc", radius_size="md")
APARIENCIA = {"theme": TEMA, "css": CSS}


def icono(nombre):
    return ["ic", f"ic-{nombre}"]


with gr.Blocks(title="AP Estudio") as web:
    gr.HTML(PORTADA)
    visto, visto_guion, visto_serie = gr.State(-1), gr.State(0), gr.State(None)
    vista_escena = gr.State(None)
    with gr.Row(equal_height=True):
        serie_actual = gr.Dropdown(Serie.lista(RAIZ), value=None, label="Serie abierta", scale=4)
        b_detener = gr.Button("Detener", scale=1, elem_classes=icono("detener"))

    with gr.Tabs():
        with gr.Tab("Crear", elem_id="t-crear"):
            prompt = gr.Textbox(
                label="¿Qué video quieres?", lines=4,
                placeholder="Una serie de Juan, un joven pobre que encuentra una lámpara mágica en el mercado. "
                            "Estilo anime, divertido y emotivo.",
            )
            with gr.Row():
                forma = gr.Radio(FORMAS, value=FORMAS[0], label="Forma")
                largo = gr.Radio(list(LARGOS), value="Prueba (1 escena)", label="Largo de cada capítulo")
            with gr.Row():
                guionista = gr.Radio(list(GUIONISTAS), value=next(iter(GUIONISTAS)), label="Guionista")
                rapido = gr.Checkbox(value=True, label="Rápido (menos calidad, gasta menos)")
            b_video = gr.Button("Generar video", variant="primary", elem_classes=icono("video"))
            with gr.Accordion("Hacer una serie de varios capítulos", open=False):
                caps = gr.Slider(2, 10, value=3, step=1, label="Capítulos")
                b_hacer_serie = gr.Button("Generar serie", elem_classes=icono("episodios"))
            escena_viva = gr.Video(label="Última escena lista (mientras se hace el resto)", autoplay=True, height=420,
                                   visible=False)
            capitulo = gr.Radio([], label="Episodios")
            final = gr.Video(label="Tu video", autoplay=True, height=480)
            partes = gr.Gallery(label="Escenas del episodio", columns=4, height=240)
            informe = gr.Textbox(label="Informe de tiempos (cópialo y pégamelo)", lines=8, max_lines=30,
                                 interactive=False, buttons=["copy"])
            b_continuar = gr.Button("Continuar la historia (escribe arriba qué pasa, o déjalo vacío)",
                                    elem_classes=icono("repetir"))
        with gr.Tab("Serie", elem_id="t-serie"):
            nombre = gr.Textbox(label="Nombre de la serie")
            premisa = gr.Textbox(label="Premisa (de qué trata, dónde pasa)", lines=3)
            estilo = gr.Textbox(label="Estilo visual (en inglés)", lines=2,
                                placeholder="2D anime style, clean line art, soft cel shading, vivid colors")
            formato = gr.Radio(list(FORMATOS), value="Horizontal 720p", label="Formato")
            subtitulos = gr.Checkbox(value=True, label="Poner subtítulos en el video")
            b_serie = gr.Button("Crear o guardar serie", variant="primary", elem_classes=icono("guardar"))
        with gr.Tab("Personajes", elem_id="t-personajes"):
            reparto = gr.Gallery(label="Reparto", columns=3)
            voces_reparto = gr.Markdown()
            p_nombre = gr.Textbox(label="Nombre")
            p_desc = gr.Textbox(label="Descripción física y ropa (en inglés)", lines=3,
                                placeholder="a 10 year old girl, short black hair, round glasses, yellow raincoat")
            p_foto = gr.Image(type="pil", label="Tu propio dibujo (opcional)")
            p_voz = gr.Dropdown(list(VOCES), value=next(iter(VOCES)), label="Voz del personaje")
            with gr.Row():
                b_probar = gr.Button("Probar voz", elem_classes=icono("sonido"))
                b_voz = gr.Button("Solo cambiar la voz", elem_classes=icono("guardar"))
            muestra = gr.Audio(label="Muestra", autoplay=True)
            b_personaje = gr.Button("Crear personaje", variant="primary", elem_classes=icono("personajes"))
        with gr.Tab("Episodios", elem_id="t-episodios"):
            with gr.Row(equal_height=True):
                numero = gr.Number(value=1, precision=0, label="Episodio")
                b_nuevo = gr.Button("Siguiente episodio", elem_classes=icono("crear"))
            idea = gr.Textbox(label="Idea para este episodio (opcional)", lines=2)
            cuantas = gr.Slider(1, 20, value=6, step=1, label="Número de escenas")
            b_guion = gr.Button("Escribir guion", variant="primary", elem_classes=icono("texto"))
            guion = gr.Code(label="Guion (puedes editarlo)", language="json", interactive=True, lines=14)
            with gr.Row():
                b_guardar = gr.Button("Guardar guion", elem_classes=icono("guardar"))
                b_cuadros = gr.Button("Ver cuadros primero", elem_classes=icono("serie"))
                b_producir = gr.Button("Producir episodio", variant="primary", elem_classes=icono("video"))
            cuadros = gr.Gallery(label="Cuadros de las escenas", columns=4)
            video = gr.Video(label="Episodio terminado", height=480)
            with gr.Row(equal_height=True):
                n_escena = gr.Number(value=1, precision=0, label="Escena que no te gustó")
                b_rehacer = gr.Button("Rehacer esa escena", elem_classes=icono("repetir"))
            with gr.Accordion("Varios episodios seguidos, solo", open=False):
                t_cuantos = gr.Slider(1, 10, value=3, step=1, label="Episodios")
                t_escenas = gr.Slider(2, 20, value=6, step=1, label="Escenas por episodio")
                t_idea = gr.Textbox(label="Hacia dónde va la historia (opcional)", lines=2)
                t_apagar = gr.Checkbox(value=False, label="Apagar Colab al terminar (requiere Drive)")
                with gr.Row():
                    b_temporada = gr.Button("Hacer la temporada", variant="primary", elem_classes=icono("episodios"))
                    b_unir = gr.Button("Unir los episodios hechos", elem_classes=icono("serie"))
                temporada = gr.Video(label="Temporada completa", height=480)
        with gr.Tab("Sonido", elem_id="t-sonido"):
            voces = gr.Checkbox(value=True, label="Voces fijas por personaje (si lo quitas, habla el modelo de video)")
            vol_ambiente = gr.Slider(0, 1, value=0.2, step=0.05, label="Volumen del sonido ambiente")
            vol_musica = gr.Slider(0, 1, value=0.15, step=0.05, label="Volumen de la música")
            b_sonido = gr.Button("Guardar sonido", variant="primary", elem_classes=icono("guardar"))
            musica = gr.Audio(type="filepath", label="Música de fondo (sube la tuya o compón una)")
            with gr.Row():
                b_usar = gr.Button("Usar el archivo subido", elem_classes=icono("guardar"))
                b_quitar = gr.Button("Quitar música", elem_classes=icono("borrar"))
            m_desc = gr.Textbox(label="Describe la música (en inglés)",
                                placeholder="playful adventure orchestral theme, light percussion, instrumental")
            m_seg = gr.Slider(10, 120, value=30, step=5, label="Duración (segundos, se repite sola)")
            b_componer = gr.Button("Componer música", elem_classes=icono("sonido"))
        with gr.Tab("Actividad", elem_id="t-actividad"):
            registro = gr.Textbox(label="Lo que se ha hecho", lines=6, interactive=False)
            cuanto = gr.Textbox(label="Informes anteriores de esta sesión", lines=10, max_lines=30,
                                interactive=False, buttons=["copy"])
            medidores = gr.HTML()

    datos_serie = [nombre, premisa, estilo, formato, subtitulos, reparto, numero, guion, video, cuadros]
    b_serie.click(guardar_serie, [nombre, premisa, estilo, formato, subtitulos], serie_actual)
    serie_actual.change(ver_temporada, serie_actual, temporada)
    t_apagar.change(marcar_apagado, t_apagar, t_apagar)
    b_temporada.click(pedir_temporada, [serie_actual, t_cuantos, t_idea, t_escenas], None)
    b_unir.click(pedir_union, serie_actual, None)
    serie_actual.change(elegir_serie, serie_actual, datos_serie)
    b_personaje.click(crear_personaje, [serie_actual, p_nombre, p_desc, p_foto, p_voz], None)
    b_probar.click(probar_voz, p_voz, muestra)
    b_voz.click(guardar_voz, [serie_actual, p_nombre, p_voz], None).then(lista_voces, serie_actual, voces_reparto)
    serie_actual.change(lista_voces, serie_actual, voces_reparto)
    reparto.change(lista_voces, serie_actual, voces_reparto)
    serie_actual.change(ver_sonido, serie_actual, [voces, vol_ambiente, vol_musica, musica])
    b_sonido.click(guardar_sonido, [serie_actual, voces, vol_ambiente, vol_musica], None)
    b_usar.click(poner_musica, [serie_actual, musica], musica)
    b_quitar.click(quitar_musica, serie_actual, musica)
    b_componer.click(componer_musica, [serie_actual, m_desc, m_seg], None)
    numero.submit(ver_episodio, [serie_actual, numero], [guion, video, cuadros])
    b_nuevo.click(nuevo_episodio, serie_actual, [numero, guion, video, cuadros])
    b_guion.click(pedir_guion, [serie_actual, numero, idea, cuantas], None)
    b_guardar.click(guardar_guion, [serie_actual, numero, guion], None)
    b_cuadros.click(pedir_cuadros, [serie_actual, numero, guion], None)
    b_producir.click(pedir_episodio, [serie_actual, numero, guion, idea, cuantas], None)
    b_rehacer.click(rehacer, [serie_actual, numero, n_escena], None)
    b_detener.click(detener, None, None)

    b_video.click(generar_video, [prompt, forma, rapido, largo, guionista], None)
    b_hacer_serie.click(generar, [prompt, forma, rapido, largo, caps, guionista], None)
    b_continuar.click(continuar, [serie_actual, prompt, largo, guionista], None)

    entradas = [serie_actual, numero, visto, visto_guion, visto_serie, vista_escena]
    salidas = [registro, guion, video, cuadros, reparto, visto, visto_guion, temporada, musica,
               serie_actual, visto_serie, escena_viva, vista_escena, cuanto, medidores, informe]
    web.load(lambda: gr.update(choices=Serie.lista(RAIZ)), None, serie_actual)
    gr.Timer(2).tick(refrescar, entradas, salidas, show_progress="hidden")

    barra_html = gr.HTML(barra_abajo)
    vista = gr.State(())
    capitulo.input(ver_capitulo, [serie_actual, capitulo], [final, partes])
    segundo = gr.Timer(1)
    segundo.tick(barra_abajo, None, barra_html, show_progress="hidden")
    segundo.tick(refrescar_vista, [serie_actual, capitulo, vista], [capitulo, final, partes, vista],
                 show_progress="hidden")


if __name__ == "__main__":
    threading.Thread(target=trabajador, daemon=True).start()
    threading.Thread(target=precargar, daemon=True).start()
    acceso = None
    if os.environ.get("USAR_PASSWORD", "1") == "1":
        acceso = ("admin", secrets.token_urlsafe(6))
        print("\n" + "=" * 50)
        print(f"  Usuario: {acceso[0]}")
        print(f"  Contraseña: {acceso[1]}")
        print("=" * 50 + "\n", flush=True)
    web.queue().launch(**APARIENCIA, share=True, auth=acceso, allowed_paths=[RAIZ], show_error=True,
                       prevent_thread_lock=True)
    if web.share_url:
        print(f"\nABRE ESTE ENLACE: {web.share_url}", flush=True)
        if acceso:
            print(f"Usuario: {acceso[0]}   Contraseña: {acceso[1]}\n", flush=True)
    apagar.wait()  # solo ocurre si se marcó "Apagar Colab al terminar"
    open(MARCA_APAGAR, "w").close()
    web.close()
