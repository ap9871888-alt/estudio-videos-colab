"""Panel web del estudio de series."""
import html
import os
import queue
import secrets
import shutil
import subprocess
import threading
import traceback

import gradio as gr
import psutil

from motor import Motor
from serie import (FORMATOS, VOCES, Serie, crear_desde_idea, dibujar_personajes, crear_cuadros, escribir_episodio, guion_editable, leer_json,
                   producir_episodio, producir_temporada, slug, unir_temporada)

RAIZ = os.environ.get("CARPETA_SERIES", "/content/series")
os.makedirs(RAIZ, exist_ok=True)

EN_DRIVE = os.environ.get("EN_DRIVE") == "1"
MARCA_APAGAR = "/content/apagar"
apagar = threading.Event()
al_terminar = {"apagar": False}
cola = queue.Queue()
estado = {"serie": None, "resultado": None, "fase": "Listo", "pct": 0, "detalle": "", "version": 0, "guion": 0, "registro": []}


def avisar(fase, pct=0, detalle=""):
    estado.update(fase=fase, pct=max(0, min(100, int(pct))), detalle=detalle)


motor = Motor(avisar)


def trabajador():
    while True:
        nombre, funcion = cola.get()
        motor.cancelar = False
        try:
            avisar(nombre, 0)
            funcion()
            if motor.cancelar:
                avisar("Detenido", 0, nombre)
                estado["registro"].insert(0, f"⏹ {nombre}")
            else:
                avisar("Listo", 100, nombre)
                estado["registro"].insert(0, f"✅ {nombre}")
        except Exception as e:
            traceback.print_exc()
            if type(e).__name__ == "OutOfMemoryError":
                motor.liberar()
                e = "La GPU se quedó sin memoria. Usa un formato rápido o escenas más cortas."
            avisar("Error", 0, str(e)[:300])
            estado["registro"].insert(0, f"❌ {nombre}: {str(e)[:200]}")
        estado["version"] += 1
        with open(os.path.join(RAIZ, "registro.txt"), "a", encoding="utf-8") as f:
            f.write(estado["registro"][0] + "\n")
        if al_terminar["apagar"] and cola.empty():
            apagar.set()


def encolar(nombre, funcion):
    cola.put((nombre, funcion))
    gr.Info(f"En cola: {nombre}")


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

LARGOS = {"Corto (~15 s)": 3, "Medio (~30 s)": 6, "Largo (~60 s)": 12}
FORMAS = ["Vertical (TikTok)", "Horizontal (YouTube)"]


def nombre_formato(forma, rapido):
    base = "Vertical" if forma.startswith("Vertical") else "Horizontal"
    return f"{base} rápido" if rapido else f"{base} 720p"


def serie_en_cache(raiz, nombre):
    return cargar(nombre)


def hacer_capitulos(s, cuantos, idea, escenas):
    """Dibuja lo que falte, escribe, anima y deja el resultado listo para verse."""
    dibujar_personajes(s, motor, avisar, lambda: motor.cancelar)
    completo = producir_temporada(s, motor, cuantos, idea, escenas, avisar, lambda: motor.cancelar)
    estado["guion"] += 1
    if motor.cancelar:
        return
    estado["resultado"] = completo if cuantos > 1 else s.datos["episodios"][-1].get("video")


def generar(idea, forma, rapido, largo, cuantos):
    idea = (idea or "").strip()
    if not idea:
        raise gr.Error("Escribe qué video quieres.")

    def hacer():
        estado["resultado"] = None
        avisar("Inventando la historia y los personajes", 2)
        s = crear_desde_idea(RAIZ, motor, idea, nombre_formato(forma, rapido), abrir=serie_en_cache)
        estado["serie"] = s.datos["nombre"]
        hacer_capitulos(s, int(cuantos), idea, LARGOS[largo])

    encolar("Tu serie" if int(cuantos) > 1 else "Tu video", hacer)


def generar_video(idea, forma, rapido, largo):
    generar(idea, forma, rapido, largo, 1)


def continuar(serie_nombre, idea, largo):
    seguro(lambda: abrir(serie_nombre))

    def hacer():
        estado["resultado"] = None
        hacer_capitulos(abrir(serie_nombre), 1, (idea or "").strip(), LARGOS[largo])

    encolar("Siguiente capítulo", hacer)


def marcar_apagado(activo):
    if activo and not EN_DRIVE:
        gr.Warning("Activa GUARDAR_EN_DRIVE antes: si se apaga sin Drive se pierde todo.")
        activo = False
    al_terminar["apagar"] = activo
    return activo


def pedir_temporada(serie_nombre, cuantos, idea, cuantas):
    seguro(lambda: abrir(serie_nombre))

    def hacer():
        producir_temporada(abrir(serie_nombre), motor, int(cuantos), idea or "", int(cuantas),
                           avisar, lambda: motor.cancelar)
        estado["guion"] += 1

    encolar(f"Temporada de {int(cuantos)} episodios", hacer)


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
        s = abrir(serie_nombre)
        if not s.episodio(numero):
            escribir_episodio(s, motor, int(numero), idea or "", int(cuantas))
            estado["guion"] += 1
        producir_episodio(s, motor, int(numero), avisar, lambda: motor.cancelar)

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
    medidores = (
        barra("GPU", uso, f"{uso:.0f}%")
        + barra("Memoria GPU", 100 * usado / total, f"{usado / 1024:.1f} / {total / 1024:.0f} GB")
        + barra("RAM", ram.percent, f"{ram.percent:.0f}% de {ram.total / 1e9:.0f} GB")
        + barra("Disco", 100 * disco.used / disco.total, f"{disco.used / 1e9:.0f} / {disco.total / 1e9:.0f} GB")
    )
    return (
        f"<div class='medidores'>{medidores}</div><div class='progreso'><div class='pct'>{estado['pct']}%</div>"
        f"<div class='info'><b>{html.escape(estado['fase'])}</b><br>{html.escape(estado['detalle'])}<br>"
        f"<small>{cola.qsize()} en cola</small></div>"
        f"<div class='riel grande'><div style='width:{estado['pct']}%'></div></div></div>"
    )


def refrescar(serie_nombre, numero, visto, visto_guion, visto_serie):
    registro = "\n".join(estado["registro"][:15])
    guion, video, cuadros, fotos = gr.skip(), gr.skip(), gr.skip(), gr.skip()
    nuevo_visto = visto_guion
    temporada, musica = gr.skip(), gr.skip()
    resultado, lista, nueva = gr.skip(), gr.skip(), visto_serie
    if visto != estado["version"]:
        resultado = estado["resultado"]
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
    return panel(), registro, guion, video, cuadros, fotos, estado["version"], nuevo_visto, temporada, musica, resultado, lista, nueva


CSS = """<style>
.cabecera{padding:18px 22px;border-radius:16px;background:linear-gradient(110deg,#0f766e,#4f46e5,#db2777);color:#fff}
.cabecera h1{color:#fff;margin:0;font-size:26px}
.medidores{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin-bottom:10px}
.med,.progreso{border:1px solid rgba(128,128,128,.3);border-radius:12px;padding:10px 14px}
.fila{display:flex;justify-content:space-between;font-size:13px;margin-bottom:6px}
.riel{height:8px;border-radius:8px;background:rgba(128,128,128,.25);overflow:hidden}
.riel div{height:100%;background:linear-gradient(90deg,#0f766e,#db2777);transition:width .6s}
.progreso{display:flex;flex-wrap:wrap;align-items:center;gap:16px}
.pct{font-size:40px;font-weight:800;min-width:105px}.info{flex:1}
.riel.grande{height:14px;flex-basis:100%}
</style>"""

with gr.Blocks(title="Estudio de series") as web:
    gr.HTML(CSS + "<div class='cabecera'><h1>🎞️ Estudio de series animadas</h1>"
            "Personajes fijos · episodios que continúan la historia · voz y sonido</div>")
    panel_html = gr.HTML()
    visto, visto_guion, visto_serie = gr.State(-1), gr.State(0), gr.State(None)
    with gr.Row():
        serie_actual = gr.Dropdown(Serie.lista(RAIZ), value=None, label="Serie abierta", scale=3)
        b_detener = gr.Button("⏹ Detener todo", scale=1)

    with gr.Tabs():
        with gr.Tab("✨ Crear"):
            prompt = gr.Textbox(
                label="¿Qué video quieres?", lines=4,
                placeholder="Una serie de Juan, un joven pobre que encuentra una lámpara mágica en el mercado. "
                            "Estilo anime, divertido y emotivo.",
            )
            with gr.Row():
                forma = gr.Radio(FORMAS, value=FORMAS[0], label="Forma")
                largo = gr.Radio(list(LARGOS), value="Corto (~15 s)", label="Largo de cada capítulo")
            with gr.Row():
                rapido = gr.Checkbox(value=True, label="Rápido (menos calidad, gasta menos)")
                caps = gr.Slider(2, 10, value=3, step=1, label="Capítulos (solo para serie)")
            with gr.Row():
                b_video = gr.Button("🎬 Generar video", variant="primary")
                b_hacer_serie = gr.Button("📺 Generar serie", variant="primary")
            final = gr.Video(label="Tu video", autoplay=True)
            b_continuar = gr.Button("▶ Continuar la historia (escribe arriba qué quieres que pase, o déjalo vacío)")
        with gr.Tab("1. Serie"):
            nombre = gr.Textbox(label="Nombre de la serie")
            premisa = gr.Textbox(label="Premisa (de qué trata, dónde pasa)", lines=3)
            estilo = gr.Textbox(label="Estilo visual (en inglés)", lines=2,
                                placeholder="2D anime style, clean line art, soft cel shading, vivid colors")
            formato = gr.Radio(list(FORMATOS), value="Horizontal 720p", label="Formato")
            subtitulos = gr.Checkbox(value=True, label="Poner subtítulos en el video")
            b_serie = gr.Button("💾 Crear o guardar serie", variant="primary")
        with gr.Tab("2. Personajes"):
            with gr.Row():
                with gr.Column():
                    p_nombre = gr.Textbox(label="Nombre")
                    p_desc = gr.Textbox(label="Descripción física y ropa (en inglés)", lines=4,
                                        placeholder="a 10 year old girl, short black hair, round glasses, yellow raincoat")
                    p_foto = gr.Image(type="pil", label="Tu propio dibujo (opcional)")
                    p_voz = gr.Dropdown(list(VOCES), value=next(iter(VOCES)), label="Voz del personaje")
                    with gr.Row():
                        b_probar = gr.Button("🔊 Probar voz")
                        b_voz = gr.Button("💾 Solo cambiar la voz")
                    muestra = gr.Audio(label="Muestra", autoplay=True)
                    b_personaje = gr.Button("🎨 Crear personaje", variant="primary")
                with gr.Column():
                    reparto = gr.Gallery(label="Reparto", columns=3)
                    voces_reparto = gr.Markdown()
        with gr.Tab("3. Episodios"):
            with gr.Row():
                numero = gr.Number(value=1, precision=0, label="Episodio")
                b_nuevo = gr.Button("➕ Continuar la historia (siguiente episodio)")
            idea = gr.Textbox(label="Idea para este episodio (opcional)", lines=2)
            cuantas = gr.Slider(2, 20, value=6, step=1, label="Número de escenas")
            b_guion = gr.Button("✍️ Escribir guion", variant="primary")
            guion = gr.Code(label="Guion (puedes editarlo)", language="json", interactive=True, lines=18)
            with gr.Row():
                b_guardar = gr.Button("💾 Guardar guion")
                b_cuadros = gr.Button("🖼 Ver cuadros primero")
                b_producir = gr.Button("🎬 Producir episodio", variant="primary")
            cuadros = gr.Gallery(label="Cuadros de las escenas", columns=4)
            video = gr.Video(label="Episodio terminado")
            with gr.Row():
                n_escena = gr.Number(value=1, precision=0, label="Escena que no te gustó")
                b_rehacer = gr.Button("🔁 Rehacer esa escena")
        with gr.Tab("4. Temporada automática"):
            gr.Markdown("Escribe y produce varios episodios seguidos, sin que tengas que hacer nada.")
            t_cuantos = gr.Slider(1, 10, value=3, step=1, label="Episodios")
            t_escenas = gr.Slider(2, 20, value=6, step=1, label="Escenas por episodio")
            t_idea = gr.Textbox(label="Hacia dónde va la historia (opcional)", lines=3)
            t_apagar = gr.Checkbox(value=False, label="Apagar Colab al terminar la cola (ahorra unidades; requiere Drive)")
            with gr.Row():
                b_temporada = gr.Button("🚀 Hacer la temporada", variant="primary")
                b_unir = gr.Button("🧩 Unir los episodios ya hechos")
            temporada = gr.Video(label="Temporada completa")
        with gr.Tab("5. Sonido"):
            voces = gr.Checkbox(value=True, label="Voces fijas por personaje (si lo quitas, habla el modelo de video)")
            vol_ambiente = gr.Slider(0, 1, value=0.2, step=0.05, label="Volumen del sonido ambiente")
            vol_musica = gr.Slider(0, 1, value=0.15, step=0.05, label="Volumen de la música")
            b_sonido = gr.Button("💾 Guardar sonido", variant="primary")
            musica = gr.Audio(type="filepath", label="Música de fondo (sube la tuya o compón una)")
            with gr.Row():
                b_usar = gr.Button("📁 Usar el archivo subido")
                b_quitar = gr.Button("✖ Quitar música")
            m_desc = gr.Textbox(label="Describe la música (en inglés)",
                                placeholder="playful adventure orchestral theme, light percussion, instrumental")
            m_seg = gr.Slider(10, 120, value=30, step=5, label="Duración (segundos, se repite sola)")
            b_componer = gr.Button("🎵 Componer música")
        with gr.Tab("Registro"):
            registro = gr.Textbox(label="Actividad", lines=12, interactive=False)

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

    b_video.click(generar_video, [prompt, forma, rapido, largo], None)
    b_hacer_serie.click(generar, [prompt, forma, rapido, largo, caps], None)
    b_continuar.click(continuar, [serie_actual, prompt, largo], None)

    entradas = [serie_actual, numero, visto, visto_guion, visto_serie]
    salidas = [panel_html, registro, guion, video, cuadros, reparto, visto, visto_guion, temporada, musica, final, serie_actual, visto_serie]
    web.load(lambda: gr.update(choices=Serie.lista(RAIZ)), None, serie_actual)
    gr.Timer(2).tick(refrescar, entradas, salidas, show_progress="hidden")


if __name__ == "__main__":
    threading.Thread(target=trabajador, daemon=True).start()
    acceso = None
    if os.environ.get("USAR_PASSWORD", "1") == "1":
        acceso = ("admin", secrets.token_urlsafe(6))
        print("\n" + "=" * 50)
        print(f"  Usuario: {acceso[0]}")
        print(f"  Contraseña: {acceso[1]}")
        print("=" * 50 + "\n", flush=True)
    web.queue().launch(share=True, auth=acceso, allowed_paths=[RAIZ], show_error=True, prevent_thread_lock=True)
    apagar.wait()  # solo ocurre si se marcó "Apagar Colab al terminar"
    open(MARCA_APAGAR, "w").close()
    web.close()
