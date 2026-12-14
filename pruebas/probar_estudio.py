"""Prueba la lógica de series con un motor simulado. Requiere ffmpeg."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "estudio"))
import serie as s


class MotorFalso:
    def __init__(self):
        self.imagenes, self.videos, self.mensajes = [], [], []
        self.respuestas = []
        self.voces = []

    def voz(self, texto, voz, destino):
        self.voces.append((texto, voz))
        with wave.open(destino, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(22050)
            w.writeframes(bytes(2 * 22050 * 5))  # 5 segundos

    def escribir(self, mensajes):
        self.mensajes = mensajes
        return self.respuestas.pop(0)

    def imagen(self, prompt, refs, tamano, semilla, destino):
        self.imagenes.append((prompt, refs, semilla))
        open(destino, "w").write("png")

    def animar(self, prompt, inicio, tamano, segundos, semilla, clip, ultimo, progreso):
        assert os.path.exists(inicio)
        assert (segundos * 24) % 8 == 0
        self.videos.append((prompt, inicio, semilla))
        progreso(0.5)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=64x64:d=1:r=24",
                        "-f", "lavfi", "-i", "anullsrc=d=1", "-shortest", "-pix_fmt", "yuv420p", clip], check=True)
        open(ultimo, "w").write("fin")
        return True


def guion(*continuar):
    return {"titulo": "Piloto", "resumen": "Luna encuentra un mapa.", "escenas": [
        {"accion": f"scene {i}", "personajes": ["luna"], "hablante": "Luna", "dialogo": "¡Mira!",
         "continuar": c, "segundos": 4} for i, c in enumerate(continuar)]}


raiz = tempfile.mkdtemp()
try:
    assert shutil.which("ffmpeg"), "falta ffmpeg"
    serie = s.Serie(raiz, "Las Aventuras de Lúna")
    serie.datos.update(premisa="Una niña exploradora", estilo="2D anime", voces=False)
    serie.poner_personaje("Luna", "girl, yellow raincoat", "/ref/luna.png")
    assert s.Serie.lista(raiz) == ["Las Aventuras de Lúna"]

    motor = MotorFalso()
    motor.respuestas = ["esto no es json", "<think>x</think>\n```json\n" + json.dumps(guion(False, True, False)) + "\n```"]
    s.escribir_episodio(serie, motor, 1, "un mapa", 3)
    video = s.producir_episodio(serie, motor, 1, lambda *a: None)
    assert os.path.getsize(video) > 0
    assert len(motor.imagenes) == 2 and len(motor.videos) == 3
    assert motor.imagenes[0][1] == ["/ref/luna.png"] and "reference image 1" in motor.imagenes[0][0]
    assert motor.videos[1][1].endswith("escena01_fin.png")  # la escena 2 continúa la 1
    assert 'says in Spanish, "¡Mira!"' in motor.videos[0][0]
    print("episodio 1: OK")

    # episodio 2: recuerda el anterior y puede continuar su último cuadro
    motor.respuestas = [json.dumps(guion(True, False))]
    serie = s.Serie(raiz, "Las Aventuras de Lúna")
    s.escribir_episodio(serie, motor, serie.siguiente_numero(), "", 2)
    assert "Luna encuentra un mapa." in motor.mensajes[1]["content"]
    motor.videos.clear()
    s.producir_episodio(serie, motor, 2, lambda *a: None)
    assert motor.videos[0][1].endswith(os.path.join("ep01", "escena03_fin.png"))
    print("episodio 2 con memoria: OK")

    # rehacer la escena 1 también rehace la que la continúa, pero no la 3
    semilla_antes = motor.videos[0][2]
    serie.rehacer_escena(1, 1)
    motor.videos.clear()
    s.producir_episodio(serie, motor, 1, lambda *a: None)
    assert len(motor.videos) == 2
    print("rehacer escena: OK")

    # guardar sin cambios no repite trabajo; cambiar la escena 1 invalida también la 2
    ep = serie.episodio(1)
    serie.poner_guion(1, json.loads(s.guion_editable(ep)))
    motor.videos.clear()
    s.producir_episodio(serie, motor, 1, lambda *a: None)
    assert motor.videos == []
    serie.poner_guion(1, json.loads(s.guion_editable(serie.episodio(1))))
    assert serie.episodio(1).get("video"), "guardar sin cambios no debe perder el video"
    editado = json.loads(s.guion_editable(serie.episodio(1)))
    editado["escenas"][0]["accion"] = "new action"
    serie.poner_guion(1, editado)
    s.producir_episodio(serie, motor, 1, lambda *a: None)
    assert len(motor.videos) == 2, len(motor.videos)
    print("editar guion: OK")

    # detener
    serie.rehacer_escena(1, 3)
    assert s.producir_episodio(serie, motor, 1, lambda *a: None, lambda: True) is None
    for malo in ({}, {"escenas": []}, {"escenas": [{}]}):
        try:
            s.validar_guion(malo)
            raise AssertionError("debió fallar")
        except ValueError:
            pass
    print("detener y validar: OK")

    # temporada automática: termina el pendiente, escribe los demás y los une
    serie.datos["subtitulos"] = True
    motor.respuestas = [json.dumps(guion(False)), json.dumps(guion(False))]
    antes = len(serie.datos["episodios"])
    for e in serie.datos["episodios"]:
        if not e.get("video"):
            s.producir_episodio(serie, motor, e["numero"], lambda *a: None)
    final = s.producir_temporada(serie, motor, 2, "", 1, lambda *a: None)
    assert len(serie.datos["episodios"]) == antes + 2 and os.path.getsize(final) > 0
    srt = open(serie.ruta("ep03", "episodio.srt"), encoding="utf-8").read()
    assert "00:00:00,200 --> " in srt and "¡Mira!" in srt
    print("temporada y subtítulos: OK")

    # voces fijas: se generan antes de animar, alargan la escena y se mezclan con música
    musica = serie.ruta("musica.wav")
    motor.voz("x", "Niña", musica)
    motor.voces.clear()
    serie.datos.update(voces=True, musica=musica, subtitulos=False)
    serie.poner_voz("Luna", "Niña")
    motor.respuestas = [json.dumps(guion(False, True))]
    s.escribir_episodio(serie, motor, 10, "", 2)
    motor.videos.clear()
    video = s.producir_episodio(serie, motor, 10, lambda *a: None)
    ep = serie.episodio(10)
    assert motor.voces == [("¡Mira!", "Niña")] * 2, motor.voces
    assert [e["segundos_reales"] for e in ep["escenas"]] == [6, 6]  # 5 s de voz + margen
    assert "says in Spanish" not in motor.videos[0][0] and "is talking" in motor.videos[0][0]
    assert os.path.exists(serie.ruta("ep10", "escena01_voz.mp4")) and os.path.getsize(video) > 0
    # cambiar la voz no vuelve a animar, solo rehace el audio
    serie.poner_voz("Luna", "Monstruo")
    motor.videos.clear()
    motor.voces.clear()
    s.producir_episodio(serie, motor, 10, lambda *a: None)
    assert motor.videos == [] and motor.voces[0][1] == "Monstruo"
    print("voces y música: OK")

    # de una sola frase a video terminado
    proyecto = {"nombre": "Juan el Pobre", "premisa": "Juan busca fortuna", "estilo": "2D anime", "personajes": [
        {"nombre": "Luna", "descripcion": "a boy, red shirt", "voz": "Niño"}]}
    motor.respuestas = ["nada", json.dumps(proyecto), json.dumps(proyecto)]
    nueva = s.crear_desde_idea(raiz, motor, "Juan el pobre", "Vertical rápido")
    s.dibujar_personajes(nueva, motor, lambda *a: None)
    assert nueva.personaje("Luna")["imagen"] and nueva.voz_de("Luna") == "Niño"
    motor.respuestas = [json.dumps(proyecto), json.dumps(guion(False, False))]
    assert s.crear_desde_idea(raiz, motor, "otra", "Vertical rápido").datos["nombre"] == "Juan el Pobre 2"
    motor.respuestas = [json.dumps(guion(False, False))]
    s.producir_temporada(nueva, motor, 1, "Juan el pobre", 2, lambda *a: None)
    assert os.path.getsize(nueva.episodio(1)["video"]) > 0
    print("de una frase a video: OK")

    # por etapas: primero todos los guiones, luego todos los dibujos, al final todos los videos
    pasos = []
    for nombre in ("escribir", "imagen", "animar"):
        def anotar(*a, _f=getattr(motor, nombre), _n=nombre):
            pasos.append(_n)
            return _f(*a)
        setattr(motor, nombre, anotar)
    motor.respuestas = [json.dumps(proyecto)]
    otra = s.crear_desde_idea(raiz, motor, "etapas", "Vertical rápido")
    pasos.clear()
    motor.respuestas = [json.dumps(guion(False, False)) for _ in range(3)]
    s.producir_temporada(otra, motor, 3, "etapas", 2, lambda *a: None)
    cambios = [p for i, p in enumerate(pasos) if i == 0 or p != pasos[i - 1]]
    assert cambios == ["escribir", "imagen", "animar"], cambios
    assert all(e["video"] for e in otra.datos["episodios"]) and len(otra.datos["episodios"]) == 3
    print("producción por etapas: OK")

    # porcentaje: solo avanza, no cuenta dos veces lo anidado, aprende los tiempos y escribe el informe
    import time
    from avance import Avance
    a = Avance()
    a.recordar_en(os.path.join(raiz, "tiempos.json"))
    a.empezar("prueba", {"animar": 2, "unir": 1})
    vistos = [a.porcentaje()]
    assert a.faltan() is None  # la primera vez no hay nada medido
    with a.paso("animar"):
        with a.paso("carga_video"):  # no estaba en el plan
            time.sleep(0.2)
        vistos.append(a.porcentaje())
        a.parte(0.5)
        vistos.append(a.porcentaje())
        a.detalle("guardar el mp4", 1)
    a.planear("animar", 4)  # el guion trajo más escenas: el porcentaje no baja
    vistos.append(a.porcentaje())
    with a.paso("unir"):
        pass
    vistos.append(a.porcentaje())
    assert vistos == sorted(vistos) and 0 < vistos[-1] < 100, vistos
    assert a.hechos["animar"][1] < 0.1 <= a.hechos["carga_video"][1]
    informe = a.terminar("terminado", "L4", [("descarga", 3)])
    assert a.porcentaje() == 100 and "Lo más lento: cargar el animador" in informe and "guardar el mp4" in informe
    b = Avance()
    b.recordar_en(os.path.join(raiz, "tiempos.json"))
    b.empezar("otra", {"animar": 1})
    assert b.faltan() is not None
    with b.paso("animar"):
        pass
    assert "error: algo" in b.terminar("error: algo")
    print("porcentaje e informe: OK")

    # memoria: solo se suelta lo necesario y el animador es lo último
    from modelos import que_soltar
    pesos = {"guion": 4, "imagen": 16, "video": 31}
    assert que_soltar(["guion", "imagen"], pesos, 29, 37) == ["imagen"]
    assert que_soltar(["video", "guion"], pesos, 14, 10) == []
    assert que_soltar(["video", "imagen", "guion"], pesos, 2, 22) == ["imagen", "guion"]
    assert que_soltar(["video"], pesos, 2, 22) == ["video"]
    print("memoria: OK")

    # las descripciones de las escenas se preparan una sola vez, antes de animar la primera
    from serie import Serie, producir_episodio
    pedidos = []

    class ConTextos(MotorFalso):
        def preparar_textos(self, prompts):
            pedidos.append(list(prompts))

        def animar(self, prompt, *resto):
            assert pedidos and prompt in pedidos[-1]
            return super().animar(prompt, *resto)

    s = Serie(raiz, "textos")
    s.poner_guion(1, {"titulo": "t", "escenas": [
        {"accion": "corre", "camara": "plano", "personajes": [], "dialogo": "", "hablante": "", "segundos": 2,
         "continuar": False} for _ in range(2)]})
    producir_episodio(s, ConTextos(), 1, lambda *a: None)
    assert len(pedidos) == 1 and len(pedidos[0]) == 2
    producir_episodio(s, ConTextos(), 1, lambda *a: None)  # ya está animado: no pide nada
    assert len(pedidos) == 1
    print("textos por adelantado: OK")

    # "continuar" solo vale en el mismo lugar y con los mismos personajes
    from serie import validar_guion

    def toma(lugar, personajes):
        return {"lugar": lugar, "accion": "a", "personajes": personajes, "continuar": True}

    escenas = validar_guion({"escenas": [
        toma("bedroom", ["Leo"]), toma("Bedroom", ["Leo"]), toma("forest", ["Leo"]),
        toma("forest", ["Leo", "Ana"]), toma("forest", ["Ana"])]})["escenas"]
    assert [e["continuar"] for e in escenas] == [True, True, False, False, True]
    print("continuidad: OK")
finally:
    shutil.rmtree(raiz)
