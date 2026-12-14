"""Series, episodios y producción. No depende de la GPU: el motor se recibe como parámetro."""
import hashlib
import json
import math
import os
import re
import subprocess
import time
import unicodedata
import wave

from avance import avance
from modelos import anotar

FPS = 24
FORMATOS = {
    "Horizontal 720p": (1280, 704),
    "Vertical 720p": (704, 1280),
    "Horizontal rápido": (960, 544),
    "Vertical rápido": (544, 960),
}

# Voces fijas: (modelo de Piper, hablante, tono). El tono convierte una voz en otra distinta.
_MX_A = "es/es_MX/claude/high/es_MX-claude-high"
_MX_B = "es/es_MX/ald/medium/es_MX-ald-medium"
_ES_A = "es/es_ES/sharvard/medium/es_ES-sharvard-medium"
_ES_B = "es/es_ES/davefx/medium/es_ES-davefx-medium"
VOCES = {
    "Mujer (México)": (_MX_A, None, 1.0),
    "Hombre (México)": (_MX_B, None, 1.0),
    "Niña": (_MX_A, None, 1.22),
    "Niño": (_MX_B, None, 1.3),
    "Mujer (España)": (_ES_A, 1, 1.0),
    "Hombre (España)": (_ES_B, None, 1.0),
    "Anciana": (_ES_A, 1, 0.9),
    "Anciano": (_ES_A, 0, 0.88),
    "Villano grave": (_ES_B, None, 0.8),
    "Monstruo": (_MX_B, None, 0.68),
    "Criatura pequeña": (_MX_A, None, 1.45),
}
PRODUCIDO = ("cuadro", "clip", "ultimo", "intento", "segundos_reales")


def slug(texto):
    plano = unicodedata.normalize("NFKD", texto or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plano.lower()).strip("-")[:50]


class Serie:
    def __init__(self, raiz, nombre):
        if not slug(nombre):
            raise ValueError("Ponle nombre a la serie.")
        self.carpeta = os.path.join(raiz, slug(nombre))
        self.archivo = os.path.join(self.carpeta, "serie.json")
        if os.path.exists(self.archivo):
            with open(self.archivo, encoding="utf-8") as f:
                self.datos = json.load(f)
        else:
            self.datos = {
                "nombre": nombre.strip(), "premisa": "", "estilo": "", "formato": "Horizontal 720p",
                "semilla": int(time.time()) % 1_000_000, "personajes": [], "episodios": [],
            }

    @staticmethod
    def lista(raiz):
        if not os.path.isdir(raiz):
            return []
        nombres = []
        for d in sorted(os.listdir(raiz)):
            archivo = os.path.join(raiz, d, "serie.json")
            if os.path.exists(archivo):
                with open(archivo, encoding="utf-8") as f:
                    nombres.append(json.load(f)["nombre"])
        return nombres

    def guardar(self):
        os.makedirs(self.carpeta, exist_ok=True)
        temporal = self.archivo + ".tmp"
        with open(temporal, "w", encoding="utf-8") as f:
            json.dump(self.datos, f, ensure_ascii=False, indent=2)
        os.replace(temporal, self.archivo)

    def ruta(self, *partes):
        destino = os.path.join(self.carpeta, *partes)
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        return destino

    @property
    def tamano(self):
        return FORMATOS[self.datos["formato"]]

    # ---------------- personajes

    def personaje(self, nombre):
        for p in self.datos["personajes"]:
            if slug(p["nombre"]) == slug(nombre):
                return p
        return None

    def voz_de(self, nombre):
        """La voz elegida del personaje; si no tiene, una según su lugar en el reparto."""
        p = self.personaje(nombre)
        if p and p.get("voz") in VOCES:
            return p["voz"]
        posicion = self.datos["personajes"].index(p) if p else 0
        return list(VOCES)[posicion % len(VOCES)]

    def poner_voz(self, nombre, voz):
        p = self.personaje(nombre)
        if not p or voz not in VOCES:
            raise ValueError("Elige un personaje que exista y una voz de la lista.")
        p["voz"] = voz
        self.guardar()

    def poner_personaje(self, nombre, descripcion, imagen, voz=None):
        if not slug(nombre) or not (descripcion or "").strip():
            raise ValueError("El personaje necesita nombre y descripción.")
        p = self.personaje(nombre)
        if not p:
            p = {}
            self.datos["personajes"].append(p)
        p.update(nombre=nombre.strip(), descripcion=descripcion.strip(), imagen=imagen)
        if voz in VOCES:
            p["voz"] = voz
        self.guardar()

    # ---------------- episodios

    def episodio(self, numero):
        for e in self.datos["episodios"]:
            if e["numero"] == int(numero):
                return e
        return None

    def siguiente_numero(self):
        return max((e["numero"] for e in self.datos["episodios"]), default=0) + 1

    def poner_guion(self, numero, guion):
        """Guarda un guion nuevo o editado. Conserva lo ya producido en escenas sin cambios."""
        guion = validar_guion(guion)
        viejo = self.episodio(numero)
        anteriores = viejo["escenas"] if viejo else []
        igual_hasta_aqui = True
        for i, escena in enumerate(guion["escenas"]):
            antes = anteriores[i] if i < len(anteriores) else None
            igual = bool(antes) and all(antes.get(k) == v for k, v in escena.items())
            # una escena que continúa otra depende de que la anterior no haya cambiado
            if igual and (not escena["continuar"] or igual_hasta_aqui):
                escena.update({k: antes[k] for k in PRODUCIDO if k in antes})
                igual_hasta_aqui = True
            else:
                igual_hasta_aqui = False
        guion["numero"] = int(numero)
        sin_cambios = len(anteriores) == len(guion["escenas"]) and all("clip" in e for e in guion["escenas"])
        if sin_cambios and viejo.get("video"):
            guion["video"] = viejo["video"]
        if viejo:
            self.datos["episodios"].remove(viejo)
        self.datos["episodios"].append(guion)
        self.datos["episodios"].sort(key=lambda e: e["numero"])
        self.guardar()
        return guion

    def rehacer_escena(self, numero, indice):
        ep = self.episodio(numero)
        if not ep or not 1 <= indice <= len(ep["escenas"]):
            raise ValueError("Esa escena no existe.")
        for i in range(indice - 1, len(ep["escenas"])):
            escena = ep["escenas"][i]
            if i > indice - 1 and not escena["continuar"]:
                break
            for clave in ("cuadro", "clip", "ultimo", "segundos_reales"):
                escena.pop(clave, None)
        escena = ep["escenas"][indice - 1]
        escena["intento"] = escena.get("intento", 0) + 1  # cambia la semilla
        ep.pop("video", None)
        self.guardar()

    def cuadro_previo(self, numero, indice):
        """Último cuadro de la escena anterior, aunque sea del episodio pasado."""
        ep = self.episodio(numero)
        if indice > 0:
            return ep["escenas"][indice - 1].get("ultimo")
        antes = [e for e in self.datos["episodios"] if e["numero"] < int(numero)]
        return antes[-1]["escenas"][-1].get("ultimo") if antes else None


# -------------------------------------------------------------------- guion

def es_la_misma_toma(antes, ahora):
    """Solo se puede seguir sin corte en el mismo lugar y sin personajes que aparezcan de la nada."""
    mismo_lugar = antes.get("lugar", "").lower() == ahora.get("lugar", "").lower()
    return mismo_lugar and set(ahora["personajes"]) <= set(antes["personajes"])


def validar_guion(guion):
    if not isinstance(guion, dict) or not isinstance(guion.get("escenas"), list) or not guion["escenas"]:
        raise ValueError("El guion necesita una lista 'escenas' con al menos una escena.")
    escenas = []
    for n, e in enumerate(guion["escenas"], 1):
        if not isinstance(e, dict) or not str(e.get("accion", "")).strip():
            raise ValueError(f"La escena {n} no tiene 'accion'.")
        personajes = e.get("personajes") or []
        limpia = {
            "accion": str(e["accion"]).strip(),
            "camara": str(e.get("camara") or "medium shot").strip(),
            "personajes": [str(p) for p in personajes] if isinstance(personajes, list) else [str(personajes)],
            "hablante": str(e.get("hablante") or "").strip(),
            "dialogo": str(e.get("dialogo") or "").strip().strip('"'),
            "segundos": max(2, min(8, int(e.get("segundos") or 5))),
            "continuar": e.get("continuar") is True,
        }
        lugar = str(e.get("lugar") or "").strip()
        if lugar:
            limpia["lugar"] = lugar
        if "intento" in e:
            limpia["intento"] = int(e["intento"])
        if limpia["continuar"] and escenas and not es_la_misma_toma(escenas[-1], limpia):
            limpia["continuar"] = False  # si no, el animador deforma una escena hasta convertirla en la otra
        escenas.append(limpia)
    return {
        "titulo": str(guion.get("titulo") or "Sin título"),
        "resumen": str(guion.get("resumen") or ""),
        "escenas": escenas,
    }


def guion_editable(episodio):
    ocultas = PRODUCIDO
    limpio = {
        "titulo": episodio["titulo"], "resumen": episodio["resumen"],
        "escenas": [{k: v for k, v in e.items() if k not in ocultas} for e in episodio["escenas"]],
    }
    return json.dumps(limpio, ensure_ascii=False, indent=2)


def mensajes_guion(serie, numero, idea, cuantas):
    d = serie.datos
    reparto = "\n".join(f"- {p['nombre']}: {p['descripcion']}" for p in d["personajes"]) or "(sin personajes)"
    previos = [e for e in d["episodios"] if e["numero"] < numero]
    historia = "\n".join(f"Episodio {e['numero']} «{e['titulo']}»: {e['resumen']}" for e in previos[-12:])
    final = ""
    if previos:
        u = previos[-1]["escenas"][-1]
        final = f"El episodio anterior terminó así: {u['accion']} Diálogo: {u['dialogo']}"
    sistema = (
        "Eres guionista de una serie animada. Respondes SOLO con un objeto JSON válido, sin texto extra.\n"
        'Formato: {"titulo": str, "resumen": str, "escenas": [{"lugar": str, "accion": str, "camara": str, '
        '"personajes": [str], "hablante": str, "dialogo": str, "segundos": int, "continuar": bool}]}\n'
        "Reglas: 'lugar', 'accion' y 'camara' en INGLÉS, concretas y visuales, con luz. "
        "'lugar' es el escenario; repite el MISMO texto en las escenas que ocurren en el mismo sitio. "
        "En 'accion' no describas la ropa ni el aspecto de los personajes. "
        "'titulo', 'resumen' y 'dialogo' en español. Habla un solo personaje por escena y como máximo 12 palabras. "
        "'personajes' usa exactamente los nombres del reparto. 'segundos' entre 3 y 8. "
        "'continuar' es true solo si la toma sigue sin corte desde la anterior, en el mismo 'lugar' y sin "
        "personajes nuevos; nunca más de 2 seguidas. "
        "El resumen cuenta lo que pasó para poder continuar la historia."
    )
    usuario = (
        f"Serie: {d['nombre']}\nPremisa: {d['premisa']}\nEstilo visual: {d['estilo']}\n\nReparto:\n{reparto}\n\n"
        f"Lo que ha pasado:\n{historia or '(es el primer episodio)'}\n{final}\n\n"
        f"Escribe el episodio {numero} con {cuantas} escenas. "
        f"Idea para este episodio: {idea.strip() or 'continúa la historia de forma natural'}"
    )
    return [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}]


def leer_json(texto):
    texto = texto.split("</think>")[-1]
    inicio, fin = texto.find("{"), texto.rfind("}")
    if inicio < 0 or fin < inicio:
        raise ValueError("La respuesta no trae JSON.")
    return json.loads(texto[inicio:fin + 1])


def escribir_episodio(serie, motor, numero, idea, cuantas):
    mensajes = mensajes_guion(serie, numero, idea, cuantas)
    error = None
    for _ in range(3):
        try:
            with avance.paso("guion"):
                return serie.poner_guion(numero, leer_json(motor.escribir(mensajes)))
        except (ValueError, TypeError, KeyError) as e:
            error = e
    raise ValueError(f"No salió un guion válido: {error}")


# -------------------------------------------------------------------- todo desde una idea

def mensajes_proyecto(idea):
    sistema = (
        "Eres creador de series animadas. A partir de la idea del usuario diseñas el proyecto. "
        "Respondes SOLO con un objeto JSON válido, sin texto extra.\n"
        'Formato: {"nombre": str, "premisa": str, "estilo": str, '
        '"personajes": [{"nombre": str, "descripcion": str, "voz": str}]}\n'
        "Reglas: 'nombre' y 'premisa' en español. 'estilo' en INGLÉS y detallado (usa el que pida el usuario; "
        "si no pide ninguno, elige uno atractivo). De 1 a 3 personajes. 'descripcion' en INGLÉS, solo aspecto "
        "físico y ropa, muy concreta (edad, pelo, cara, colores). "
        f"'voz' es exactamente una de estas: {', '.join(VOCES)}."
    )
    return [{"role": "system", "content": sistema}, {"role": "user", "content": idea}]


def inventar_proyecto(motor, idea):
    error = None
    for _ in range(3):
        try:
            with avance.paso("proyecto"):
                p = leer_json(motor.escribir(mensajes_proyecto(idea)))
            personajes = [
                x for x in p["personajes"]
                if slug(str(x.get("nombre", ""))) and str(x.get("descripcion", "")).strip()
            ][:3]
            if slug(str(p["nombre"])) and personajes:
                return {**p, "personajes": personajes}
            error = "faltan el nombre o los personajes"
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            error = e
    raise ValueError(f"No pude diseñar la serie: {error}. Prueba a describir la idea con más detalle.")


def crear_desde_idea(raiz, motor, idea, formato, abrir=Serie):
    """Inventa la serie completa (nombre, estilo y personajes) a partir de una frase."""
    proyecto = inventar_proyecto(motor, idea)
    nombre, n = str(proyecto["nombre"]).strip()[:60], 1
    while os.path.exists(os.path.join(raiz, slug(nombre), "serie.json")):
        n += 1
        nombre = f"{str(proyecto['nombre']).strip()[:50]} {n}"
    serie = abrir(raiz, nombre)
    serie.datos.update(
        premisa=str(proyecto.get("premisa") or idea), estilo=str(proyecto.get("estilo") or "2D anime style"),
        formato=formato, subtitulos=True, voces=True,
    )
    for p in proyecto["personajes"]:
        serie.datos["personajes"].append({
            "nombre": str(p["nombre"]).strip(), "descripcion": str(p["descripcion"]).strip(), "imagen": None,
            **({"voz": p["voz"]} if p.get("voz") in VOCES else {}),
        })
    serie.guardar()
    return serie


def dibujar_personajes(serie, motor, avisar, cancelado=lambda: False):
    """Dibuja los personajes que todavía no tienen imagen."""
    for i, p in enumerate(serie.datos["personajes"]):
        if cancelado() or (p.get("imagen") and os.path.exists(p["imagen"])):
            continue
        avisar(f"Dibujando a {p['nombre']}", 100 * i / len(serie.datos["personajes"]))
        destino = serie.ruta("personajes", f"{slug(p['nombre'])}.png")
        prompt = (f"{serie.datos['estilo']}. Character reference of {p['nombre']}: {p['descripcion']}. "
                  "Full body, front view, neutral pose, plain light background.")
        with avance.paso("personaje"):
            motor.imagen(prompt, [], (1024, 1024), serie.datos["semilla"] + i, destino)
        p["imagen"] = destino
        serie.guardar()


# -------------------------------------------------------------------- prompts

def reparto_de(serie, escena):
    return [p for p in (serie.personaje(n) for n in escena["personajes"]) if p]


def prompt_cuadro(serie, escena):
    partes = [serie.datos["estilo"], escena.get("lugar", ""), escena["accion"], escena["camara"]]
    con_foto = 0
    for p in reparto_de(serie, escena):
        if p.get("imagen"):
            con_foto += 1
            partes.append(f"{p['nombre']} is the character in reference image {con_foto}: {p['descripcion']}")
        else:
            partes.append(f"{p['nombre']}: {p['descripcion']}")
    if con_foto:
        partes.append("Keep each character's face, hair, clothes and colors exactly as in the reference images")
        partes.append("Use the same art style, linework and shading as the reference images: " + serie.datos["estilo"])
    return ". ".join(x.strip().rstrip(".") for x in partes if x.strip()) + "."


def prompt_video(serie, escena):
    partes = [serie.datos["estilo"], escena["accion"], escena["camara"]]
    partes += [f"{p['nombre']}: {p['descripcion']}" for p in reparto_de(serie, escena)]
    texto = ". ".join(x.strip().rstrip(".") for x in partes if x.strip()) + "."
    if escena["dialogo"] and serie.datos.get("voces", True):
        # la voz se pone después; el modelo solo mueve la boca y hace el sonido ambiente
        texto += f' {escena["hablante"] or "The character"} is talking, mouth moving naturally. Only soft ambient sound.'
    elif escena["dialogo"]:
        texto += f' {escena["hablante"] or "The character"} says in Spanish, "{escena["dialogo"]}"'
    else:
        texto += " No one speaks, only ambient sound."
    return texto


# -------------------------------------------------------------------- producción

def crear_cuadros(serie, motor, numero, avisar):
    """Crea la imagen inicial de cada toma nueva. Las que continúan usan el último cuadro anterior."""
    ep = serie.episodio(numero)
    total = len(ep["escenas"])
    for i, escena in enumerate(ep["escenas"]):
        if escena.get("cuadro") and os.path.exists(escena["cuadro"]):
            continue
        if escena["continuar"] and (i > 0 or serie.cuadro_previo(numero, i)):
            continue
        avisar(f"Cuadro {i + 1} de {total}", 100 * i / total)
        refs = [p["imagen"] for p in reparto_de(serie, escena) if p.get("imagen")]
        destino = serie.ruta(f"ep{int(numero):02d}", f"escena{i + 1:02d}.png")
        semilla = serie.datos["semilla"] + int(numero) * 100 + i + 1000 * escena.get("intento", 0)
        with avance.paso("cuadro"):
            motor.imagen(prompt_cuadro(serie, escena), refs, serie.tamano, semilla, destino)
        escena["cuadro"] = destino
        serie.guardar()


def producir_episodio(serie, motor, numero, avisar, cancelado=lambda: False, listo=lambda clip: None):
    crear_cuadros(serie, motor, numero, avisar)
    ep = serie.episodio(numero)
    total = len(ep["escenas"])
    pendientes = [prompt_video(serie, e) for e in ep["escenas"]
                  if not (e.get("clip") and os.path.exists(e["clip"]))]
    preparar = getattr(motor, "preparar_textos", None)
    if pendientes and preparar and not cancelado():
        with avance.paso("textos"):
            preparar(pendientes)
    for i, escena in enumerate(ep["escenas"]):
        if cancelado():
            return None
        if escena.get("clip") and os.path.exists(escena["clip"]):
            continue
        dura = escena["segundos"]
        voz = voz_de_escena(serie, motor, numero, i)
        if voz:
            dura = max(dura, min(8, math.ceil(duracion_wav(voz) + 0.6)))
        inicio = escena.get("cuadro") or serie.cuadro_previo(numero, i)
        if not inicio or not os.path.exists(inicio):
            raise ValueError(f"La escena {i + 1} no tiene imagen inicial. Quita 'continuar' o produce la anterior.")
        avisar(f"Animando escena {i + 1} de {total}", 100 * i / total)
        clip = serie.ruta(f"ep{int(numero):02d}", f"escena{i + 1:02d}.mp4")
        ultimo = serie.ruta(f"ep{int(numero):02d}", f"escena{i + 1:02d}_fin.png")
        semilla = serie.datos["semilla"] + int(numero) * 100 + i + 1000 * escena.get("intento", 0)
        with avance.paso("animar"):
            terminado = motor.animar(
                prompt_video(serie, escena), inicio, serie.tamano, dura, semilla, clip, ultimo,
                lambda parte, i=i: (avance.parte(parte),
                                    avisar(f"Animando escena {i + 1} de {total}", 100 * (i + parte) / total)),
            )
        if not terminado:
            return None
        escena.update(clip=clip, ultimo=ultimo, segundos_reales=dura)
        serie.guardar()
        listo(clip_con_voz(serie, motor, numero, i))  # para verla sin esperar al final
    avisar("Uniendo las escenas", 99)
    srt = serie.ruta(f"ep{int(numero):02d}", "episodio.srt")
    hay_texto = escribir_subtitulos(ep, srt)
    clips = [clip_con_voz(serie, motor, numero, i) for i in range(total)]
    musica = serie.datos.get("musica")
    with avance.paso("unir"):
        ep["video"] = unir(
            clips, serie.ruta(f"ep{int(numero):02d}", "episodio.mp4"), serie.tamano,
            srt if hay_texto and serie.datos.get("subtitulos") else None,
            musica if musica and os.path.exists(musica) else None, serie.datos.get("vol_musica", 0.15),
        )
    serie.guardar()
    return ep["video"]


# -------------------------------------------------------------------- sonido

def clip_con_voz(serie, motor, numero, indice):
    """El video de la escena con su diálogo encima, si lo tiene."""
    escena = serie.episodio(numero)["escenas"][indice]
    voz = voz_de_escena(serie, motor, numero, indice)
    if not voz:
        return escena["clip"]
    mezclado = serie.ruta(f"ep{int(numero):02d}", f"escena{indice + 1:02d}_voz.mp4")
    mezclar_voz(escena["clip"], voz, serie.datos.get("vol_ambiente", 0.2), mezclado)
    return mezclado

def voz_de_escena(serie, motor, numero, indice):
    """Genera (o reutiliza) el diálogo hablado de una escena. None si no hace falta."""
    escena = serie.episodio(numero)["escenas"][indice]
    if not serie.datos.get("voces", True) or not escena["dialogo"]:
        return None
    voz = serie.voz_de(escena["hablante"])
    huella = hashlib.sha1(f"{voz}|{escena['dialogo']}".encode()).hexdigest()[:10]
    destino = serie.ruta(f"ep{int(numero):02d}", f"voz{indice + 1:02d}_{huella}.wav")
    if not os.path.exists(destino):
        with avance.paso("voz"):
            motor.voz(escena["dialogo"], voz, destino)
    return destino


def duracion_wav(ruta):
    with wave.open(ruta) as w:
        return w.getnframes() / w.getframerate()


def duracion_video(ruta):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", ruta],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def _ffmpeg(argumentos):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *argumentos], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg falló: {r.stderr[-300:]}")


def mezclar_voz(clip, voz, vol_ambiente, destino):
    """Pone la voz encima del sonido ambiente. Si no cabe en la escena, la acelera un poco."""
    sitio = max(0.5, duracion_video(clip) - 0.35)
    rapidez = min(1.4, max(1.0, duracion_wav(voz) / sitio))
    mezcla = (
        f"[0:a]volume={float(vol_ambiente):.2f},aresample=48000,aformat=channel_layouts=stereo[fondo];"
        f"[1:a]atempo={rapidez:.3f},aresample=48000,aformat=channel_layouts=stereo,adelay=250|250[habla];"
        "[fondo][habla]amix=inputs=2:duration=first:normalize=0[a]"
    )
    _ffmpeg(["-i", clip, "-i", voz, "-filter_complex", mezcla, "-map", "0:v", "-map", "[a]",
             "-c:v", "copy", "-c:a", "aac", destino])


def _marca(segundos):
    ms = int(round(segundos * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def escribir_subtitulos(episodio, destino):
    """Crea el .srt con los diálogos. Devuelve False si nadie habla."""
    bloques, t = [], 0.0
    for e in episodio["escenas"]:
        dura = (e.get("segundos_reales", e["segundos"]) * FPS + 1) / FPS
        if e["dialogo"]:
            bloques.append(f"{len(bloques) + 1}\n{_marca(t + 0.2)} --> {_marca(t + dura - 0.1)}\n{e['dialogo']}\n")
        t += dura
    with open(destino, "w", encoding="utf-8") as f:
        f.write("\n".join(bloques))
    return bool(bloques)


def unir(clips, destino, tamano, subtitulos=None, musica=None, vol_musica=0.15):
    lista = destino + ".txt"
    with open(lista, "w", encoding="utf-8") as f:
        for c in clips:
            ruta = os.path.abspath(c).replace("'", "'\\''")
            f.write(f"file '{ruta}'\n")
    ancho, alto = tamano
    ajuste = (f"scale={ancho}:{alto}:force_original_aspect_ratio=decrease,"
              f"pad={ancho}:{alto}:(ow-iw)/2:(oh-ih)/2,setsar=1")

    fondo, mapas = [], []
    if musica:
        fondo = ["-stream_loop", "-1", "-i", os.path.abspath(musica)]
        mezcla = (f"[1:a]volume={float(vol_musica):.2f},aresample=48000,aformat=channel_layouts=stereo[m];"
                  "[0:a]aresample=48000,aformat=channel_layouts=stereo[v];"
                  "[v][m]amix=inputs=2:duration=first:normalize=0[a]")
        mapas = ["-filter_complex", mezcla, "-map", "0:v", "-map", "[a]"]

    def correr(filtro):
        # se ejecuta dentro de la carpeta para no tener que escapar rutas en el filtro
        return subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", os.path.abspath(lista),
             *fondo, *mapas, "-vf", filtro, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac",
             os.path.abspath(destino)],
            capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(destino)),
        )

    # en vertical la letra de serie tapaba un tercio de la imagen
    letra = ":force_style='FontSize=11,MarginV=30'" if alto > ancho else ""
    r = correr(f"{ajuste},subtitles={os.path.basename(subtitulos)}{letra}" if subtitulos else ajuste)
    if r.returncode and subtitulos:
        print("No se pudieron incrustar los subtítulos:", r.stderr[-200:])
        r = correr(ajuste)  # el .srt queda junto al video
    os.remove(lista)
    if r.returncode:
        raise RuntimeError(f"ffmpeg falló: {r.stderr[-300:]}")
    return destino


def unir_temporada(serie):
    videos = [e["video"] for e in serie.datos["episodios"] if e.get("video") and os.path.exists(e["video"])]
    if not videos:
        raise ValueError("Todavía no hay episodios terminados.")
    return unir(videos, serie.ruta("temporada.mp4"), serie.tamano)


def producir_temporada(serie, motor, cuantos, idea, escenas, avisar, cancelado=lambda: False,
                       listo=lambda clip: None):
    """Produce varios episodios por etapas: todos los guiones, todos los dibujos y al final todo el video.

    Así cada modelo se carga una sola vez, en lugar de turnarse en cada episodio.
    Primero termina el episodio que haya quedado a medias.
    """
    reloj = [time.time()]

    def etapa_lista(nombre):
        anotar(f"etapa {nombre}", time.time() - reloj[0])
        reloj[0] = time.time()

    def contexto(prefijo):
        return lambda fase, pct=0, detalle="": avisar(f"{prefijo}: {fase}", pct, detalle)

    episodios = serie.datos["episodios"]
    numeros = [episodios[-1]["numero"]] if episodios and not episodios[-1].get("video") else []
    while len(numeros) < cuantos and not cancelado():
        numero = serie.siguiente_numero()
        avisar(f"Etapa 1 de 3, guiones: episodio {numero}", 100 * len(numeros) / cuantos)
        escribir_episodio(serie, motor, numero, idea, escenas)
        numeros.append(numero)
    etapa_lista("guiones")
    # ya se sabe cuántas escenas hay: el porcentaje se calcula con el número real
    por_hacer = [e for n in numeros for e in serie.episodio(n)["escenas"]]
    avance.planear("guion", len(numeros))
    avance.planear("animar", sum(1 for e in por_hacer if not e.get("clip")))
    avance.planear("cuadro", sum(1 for e in por_hacer if not e.get("cuadro") and not e["continuar"]))
    avance.planear("unir", len(numeros))
    avance.planear("personaje", sum(1 for p in serie.datos["personajes"] if not p.get("imagen")))

    dibujar_personajes(serie, motor, contexto("Etapa 2 de 3, dibujos"), cancelado)
    for numero in numeros:
        if cancelado():
            break
        crear_cuadros(serie, motor, numero, contexto(f"Etapa 2 de 3, dibujos del episodio {numero}"))
    etapa_lista("dibujos")

    for k, numero in enumerate(numeros):
        if cancelado():
            break
        prefijo = f"Etapa 3 de 3, video {k + 1} de {len(numeros)}"
        if not producir_episodio(serie, motor, numero, contexto(prefijo), cancelado, listo):
            break
        etapa_lista(f"video {numero}")
    return unir_temporada(serie) if any(e.get("video") for e in serie.datos["episodios"]) else None
