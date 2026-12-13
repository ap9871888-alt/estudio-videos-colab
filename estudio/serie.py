"""Series, episodios y producción. No depende de la GPU: el motor se recibe como parámetro."""
import json
import os
import re
import subprocess
import time
import unicodedata

FPS = 24
FORMATOS = {
    "Horizontal 720p": (1280, 704),
    "Vertical 720p": (704, 1280),
    "Horizontal rápido": (960, 544),
    "Vertical rápido": (544, 960),
}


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

    def poner_personaje(self, nombre, descripcion, imagen):
        if not slug(nombre) or not (descripcion or "").strip():
            raise ValueError("El personaje necesita nombre y descripción.")
        p = self.personaje(nombre)
        if not p:
            p = {}
            self.datos["personajes"].append(p)
        p.update(nombre=nombre.strip(), descripcion=descripcion.strip(), imagen=imagen)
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
                escena.update({k: antes[k] for k in ("cuadro", "clip", "ultimo", "intento") if k in antes})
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
            for clave in ("cuadro", "clip", "ultimo"):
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
        if "intento" in e:
            limpia["intento"] = int(e["intento"])
        escenas.append(limpia)
    return {
        "titulo": str(guion.get("titulo") or "Sin título"),
        "resumen": str(guion.get("resumen") or ""),
        "escenas": escenas,
    }


def guion_editable(episodio):
    ocultas = ("cuadro", "clip", "ultimo", "intento")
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
        'Formato: {"titulo": str, "resumen": str, "escenas": [{"accion": str, "camara": str, '
        '"personajes": [str], "hablante": str, "dialogo": str, "segundos": int, "continuar": bool}]}\n'
        "Reglas: 'accion' y 'camara' en INGLÉS, concretas y visuales, con lugar y luz. "
        "'titulo', 'resumen' y 'dialogo' en español. Habla un solo personaje por escena y como máximo 12 palabras. "
        "'personajes' usa exactamente los nombres del reparto. 'segundos' entre 3 y 8. "
        "'continuar' es true solo si la toma sigue sin corte desde la anterior; nunca más de 2 seguidas. "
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
            return serie.poner_guion(numero, leer_json(motor.escribir(mensajes)))
        except (ValueError, TypeError, KeyError) as e:
            error = e
    raise ValueError(f"No salió un guion válido: {error}")


# -------------------------------------------------------------------- prompts

def reparto_de(serie, escena):
    return [p for p in (serie.personaje(n) for n in escena["personajes"]) if p]


def prompt_cuadro(serie, escena):
    partes = [serie.datos["estilo"], escena["accion"], escena["camara"]]
    con_foto = 0
    for p in reparto_de(serie, escena):
        if p.get("imagen"):
            con_foto += 1
            partes.append(f"{p['nombre']} is the character in reference image {con_foto}: {p['descripcion']}")
        else:
            partes.append(f"{p['nombre']}: {p['descripcion']}")
    if con_foto:
        partes.append("Keep each character's face, hair, clothes and colors exactly as in the reference images")
    return ". ".join(x.strip().rstrip(".") for x in partes if x.strip()) + "."


def prompt_video(serie, escena):
    partes = [serie.datos["estilo"], escena["accion"], escena["camara"]]
    partes += [f"{p['nombre']}: {p['descripcion']}" for p in reparto_de(serie, escena)]
    texto = ". ".join(x.strip().rstrip(".") for x in partes if x.strip()) + "."
    if escena["dialogo"]:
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
        motor.imagen(prompt_cuadro(serie, escena), refs, serie.tamano, semilla, destino)
        escena["cuadro"] = destino
        serie.guardar()


def producir_episodio(serie, motor, numero, avisar, cancelado=lambda: False):
    crear_cuadros(serie, motor, numero, avisar)
    ep = serie.episodio(numero)
    total = len(ep["escenas"])
    for i, escena in enumerate(ep["escenas"]):
        if cancelado():
            return None
        if escena.get("clip") and os.path.exists(escena["clip"]):
            continue
        inicio = escena.get("cuadro") or serie.cuadro_previo(numero, i)
        if not inicio or not os.path.exists(inicio):
            raise ValueError(f"La escena {i + 1} no tiene imagen inicial. Quita 'continuar' o produce la anterior.")
        avisar(f"Animando escena {i + 1} de {total}", 100 * i / total)
        clip = serie.ruta(f"ep{int(numero):02d}", f"escena{i + 1:02d}.mp4")
        ultimo = serie.ruta(f"ep{int(numero):02d}", f"escena{i + 1:02d}_fin.png")
        semilla = serie.datos["semilla"] + int(numero) * 100 + i + 1000 * escena.get("intento", 0)
        terminado = motor.animar(
            prompt_video(serie, escena), inicio, serie.tamano, escena["segundos"], semilla, clip, ultimo,
            lambda parte, i=i: avisar(f"Animando escena {i + 1} de {total}", 100 * (i + parte) / total),
        )
        if not terminado:
            return None
        escena.update(clip=clip, ultimo=ultimo)
        serie.guardar()
    avisar("Uniendo las escenas", 99)
    ep["video"] = unir([e["clip"] for e in ep["escenas"]], serie.ruta(f"ep{int(numero):02d}", "episodio.mp4"))
    serie.guardar()
    return ep["video"]


def unir(clips, destino):
    lista = destino + ".txt"
    with open(lista, "w", encoding="utf-8") as f:
        for c in clips:
            ruta = os.path.abspath(c).replace("'", "'\\''")
            f.write(f"file '{ruta}'\n")
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lista,
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac", destino],
        capture_output=True, text=True,
    )
    os.remove(lista)
    if r.returncode:
        raise RuntimeError(f"ffmpeg falló: {r.stderr[-300:]}")
    return destino
