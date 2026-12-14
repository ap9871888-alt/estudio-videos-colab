"""Modo actor y entrenamiento. Cada uno necesita otras versiones de las librerías, así que corre en su
propio entorno, que se instala la primera vez que se usa."""
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import wave

from logica import _ffmpeg, nombre_archivo

AQUI = os.path.dirname(os.path.abspath(__file__))
ENTORNOS = os.environ.get("CARPETA_ENTORNOS") or "/content"
PAQUETES = {"actor": ["chatterbox-tts==0.1.7", "setuptools<81"],
            "entrenar": ["qwen-tts==0.1.1", "torch==2.8.0", "torchaudio==2.8.0"]}
IDIOMAS_ENTRENO = {"Español": "spanish", "Inglés": "english", "Portugués": "portuguese", "Francés": "french",
                   "Italiano": "italian", "Alemán": "german"}


def correr(orden, registro):
    """Ejecuta un paso y anota todo lo que diga; si falla, el error trae las últimas líneas."""
    with open(registro, "a", encoding="utf-8") as f:
        entorno = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
        codigo = subprocess.run(orden, stdout=f, stderr=subprocess.STDOUT, cwd=AQUI, env=entorno).returncode
    if codigo:
        raise RuntimeError(f"Falló un paso:\n{final(registro, 8)}")


def final(registro, lineas=15):
    try:
        with open(registro, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-lineas:]).strip()
    except OSError:
        return ""


def python_de(nombre):
    return os.path.join(ENTORNOS, f"env_{nombre}", "bin", "python")


def instalar(nombre, registro):
    carpeta = os.path.join(ENTORNOS, f"env_{nombre}")
    marca = os.path.join(carpeta, ".listo")
    if not os.path.exists(marca):
        if not shutil.which("uv"):
            correr([sys.executable, "-m", "pip", "install", "-q", "uv"], registro)
        correr(["uv", "venv", "-q", "--allow-existing", "--python", "3.12", carpeta], registro)
        correr(["uv", "pip", "install", "-q", "--python", python_de(nombre), *PAQUETES[nombre]], registro)
        open(marca, "w").close()
    return python_de(nombre)


def actuar(grabacion, destino, avisar=lambda texto: None):
    """Tu grabación, dicha con la voz de «destino». Devuelve la ruta del WAV."""
    carpeta = tempfile.mkdtemp(prefix="actor_")
    fuente, salida = os.path.join(carpeta, "fuente.wav"), os.path.join(carpeta, "actor.wav")
    registro = os.path.join(carpeta, "registro.txt")
    _ffmpeg(["-i", grabacion, "-vn", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", fuente])
    with wave.open(fuente, "rb") as w:
        if w.getnframes() < w.getframerate() * 0.5:
            raise ValueError("La grabación es demasiado corta.")
    avisar("Preparando el modo actor (la primera vez tarda de 3 a 6 minutos)")
    python = instalar("actor", registro)
    avisar("Convirtiendo a la voz elegida")
    correr([python, "motor_actor.py", "--fuente", fuente, "--destino", destino, "--salida", salida], registro)
    return salida


class Entrenamiento:
    """Entrena en segundo plano: sigue aunque se cierre la pestaña del navegador."""

    def __init__(self, raiz):
        self.raiz = raiz
        self.hilo = None
        self.paso, self.error = "", ""
        self.nombre = self.listo = None
        self.registro = os.path.join(tempfile.gettempdir(), "entrenamiento.txt")

    def activo(self):
        return self.hilo is not None and self.hilo.is_alive()

    def grabaciones(self, nombre):
        return os.path.join(self.raiz, "entrenar", nombre)

    def entrenadas(self):
        """Las voces guardadas en Drive y la de esta sesión: {nombre: carpeta}."""
        base = os.path.join(self.raiz, "entrenadas")
        todas = {n: os.path.join(base, n) for n in sorted(os.listdir(base))
                 if os.path.isfile(os.path.join(base, n, "config.json"))} if os.path.isdir(base) else {}
        if self.listo:
            todas.setdefault(self.nombre, self.listo)
        return todas

    def empezar(self, archivos, nombre, idioma, vueltas, guardar_en_drive, al_terminar=lambda: None):
        if self.activo():
            raise ValueError("Ya hay un entrenamiento en marcha.")
        nombre = nombre_archivo((nombre or "").lower()).replace(" ", "_") or "mi_voz"
        origen = self.grabaciones(nombre)
        os.makedirs(origen, exist_ok=True)
        for archivo in archivos or []:
            shutil.copy(archivo, os.path.join(origen, os.path.basename(archivo)))
        if not os.listdir(origen):
            raise ValueError("Sube tus grabaciones (de 10 a 30 minutos en total).")
        self.nombre, self.listo, self.error = nombre, None, ""
        open(self.registro, "w").close()
        self.hilo = threading.Thread(target=self._trabajar, daemon=True,
                                     args=(origen, idioma, int(vueltas), guardar_en_drive, al_terminar))
        self.hilo.start()
        return nombre

    def _trabajar(self, origen, idioma, vueltas, guardar_en_drive, al_terminar):
        datos = os.path.join(ENTORNOS, f"datos_{self.nombre}")
        salida = os.path.join(ENTORNOS, f"voz_{self.nombre}")
        inicio = time.time()
        try:
            self.paso = "1 de 3 · Instalando (3 a 6 minutos la primera vez)"
            python = instalar("entrenar", self.registro)
            self.paso = "2 de 3 · Cortando y transcribiendo tus grabaciones"
            shutil.rmtree(datos, ignore_errors=True)
            correr([python, "preparar.py", "--origen", origen, "--carpeta", datos,
                    "--idioma", IDIOMAS_ENTRENO.get(idioma, "spanish")], self.registro)
            self.paso = "3 de 3 · Entrenando (lo más largo)"
            correr([python, "ajustar.py", "--datos", datos, "--salida", salida, "--nombre", self.nombre,
                    "--vueltas", str(vueltas)], self.registro)
            listo = os.path.join(salida, f"checkpoint-epoch-{vueltas - 1}")
            for archivo in ("referencia.wav", "referencia.txt"):
                shutil.copy(os.path.join(datos, archivo), listo)
            self.listo = listo
            if guardar_en_drive:
                self.paso = "Guardando en tu Drive"
                shutil.copytree(listo, os.path.join(self.raiz, "entrenadas", self.nombre), dirs_exist_ok=True)
            self.paso = f"Terminado en {(time.time() - inicio) / 60:.0f} minutos. Pruébala abajo."
        except Exception as error:
            traceback.print_exc()
            self.error = str(error)
            self.paso = "No se pudo terminar"
        finally:
            al_terminar()

    def estado(self):
        if not self.paso:
            return "Todavía no has entrenado en esta sesión."
        texto = f"**{self.paso}**"
        detalle = self.error if self.error else final(self.registro, 4)
        return f"{texto}\n\n```\n{detalle}\n```" if detalle else texto

    def probar(self, nombre, texto, idioma):
        """Devuelve (entrenada.wav, clonada.wav o None)."""
        carpeta = self.entrenadas().get(nombre)
        if not carpeta:
            raise ValueError("Elige una voz entrenada.")
        salida = os.path.join(tempfile.gettempdir(), "clonador", f"prueba_{secrets.token_hex(3)}")
        registro = os.path.join(tempfile.gettempdir(), "probar.txt")
        open(registro, "w").close()
        python = instalar("entrenar", registro)
        correr([python, "probar.py", "--entrenado", carpeta, "--nombre", nombre, "--texto", texto,
                "--idioma", IDIOMAS_ENTRENO.get(idioma, "spanish").capitalize(), "--salida", salida], registro)
        clonada = os.path.join(salida, "clonada.wav")
        return os.path.join(salida, "entrenada.wav"), clonada if os.path.exists(clonada) else None
