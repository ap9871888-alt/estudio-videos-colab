"""Porcentaje de todo el trabajo y el informe de tiempos. No depende de la GPU."""
import json
import os
import threading
import time
from contextlib import contextmanager

NOMBRES = {
    "descarga": "esperar la descarga de modelos", "carga_guion": "cargar el guionista",
    "carga_imagen": "cargar el dibujante", "carga_video": "cargar el animador", "carga_musica": "cargar el músico",
    "proyecto": "inventar la serie", "guion": "escribir el guion", "personaje": "dibujar personajes",
    "cuadro": "dibujar las escenas", "voz": "hacer las voces", "textos": "preparar los textos de las escenas", "animar": "animar las escenas",
    "unir": "unir el video", "musica": "componer música",
}
# segundos supuestos para la primera vez; luego se usan los que se midan en tu equipo
SUPUESTOS = {"descarga": 200, "carga_guion": 40, "carga_imagen": 60, "carga_video": 120, "carga_musica": 60,
             "proyecto": 20, "guion": 30, "personaje": 15, "cuadro": 12, "voz": 3, "textos": 20, "animar": 90, "unir": 8,
             "musica": 60}


def reloj(segundos):
    minutos, segundos = divmod(int(round(segundos)), 60)
    return f"{minutos} min {segundos:02d} s" if minutos else f"{segundos} s"


class Avance:
    def __init__(self):
        self.archivo = None
        self.medidos = {}  # clave: segundos por vez, de trabajos anteriores
        self.candado = threading.RLock()
        self.informe = ""
        self._limpiar()

    def _limpiar(self):
        self.pedido, self.inicio = "", None
        self.plan = {}       # clave: cuántas veces se espera
        self.hechos = {}     # clave: [veces, segundos]
        self.detalles = {}   # medidas finas dentro de un paso
        self.pila = []       # pasos abiertos: [clave, inicio, segundos de sus hijos, fracción real]
        self.memoria = 0.0
        self.ultimo = 0

    def recordar_en(self, archivo):
        self.archivo = archivo
        try:
            with open(archivo, encoding="utf-8") as f:
                self.medidos = json.load(f)
        except (OSError, ValueError):
            pass

    def empezar(self, pedido, plan=None):
        with self.candado:
            self._limpiar()
            self.pedido, self.inicio, self.plan = pedido, time.time(), dict(plan or {})

    def planear(self, clave, veces):
        with self.candado:
            self.plan[clave] = veces

    @contextmanager
    def paso(self, clave):
        """Mide un paso. Si dentro hay otro (cargar un modelo), su tiempo no se cuenta dos veces."""
        marco = [clave, time.time(), 0.0, 0.0]
        with self.candado:
            self.pila.append(marco)
        try:
            yield
        finally:
            with self.candado:
                if marco in self.pila:
                    self.pila.remove(marco)
                    total = time.time() - marco[1]
                    hecho = self.hechos.setdefault(clave, [0, 0.0])
                    hecho[0] += 1
                    hecho[1] += max(0.0, total - marco[2])
                    if self.pila:
                        self.pila[-1][2] += total

    def parte(self, fraccion):
        """Cuánto va del paso actual, cuando se sabe de verdad (pasos del animador, bytes bajados)."""
        with self.candado:
            if self.pila:
                self.pila[-1][3] = max(0.0, min(1.0, fraccion))

    def detalle(self, nombre, segundos):
        with self.candado:
            d = self.detalles.setdefault(nombre, [0, 0.0])
            d[0] += 1
            d[1] += segundos

    def usar_memoria(self, gigas):
        self.memoria = max(self.memoria, gigas)

    def estimado(self, clave):
        return float(self.medidos.get(clave) or SUPUESTOS.get(clave, 20))

    def _cuentas(self):
        """(segundos hechos, segundos totales) según el plan y lo que ya pasó."""
        ahora, hecho, total = time.time(), 0.0, 0.0
        abiertos = {}
        for i, (clave, inicio, hijos, real) in enumerate(self.pila):
            dentro = ahora - self.pila[i + 1][1] if i + 1 < len(self.pila) else 0.0
            propio = max(0.0, ahora - inicio - hijos - dentro)
            fraccion = max(real * 0.9, min(0.95, propio / self.estimado(clave)))
            abiertos.setdefault(clave, []).append(fraccion)
        for clave in set(self.plan) | set(self.hechos) | set(abiertos):
            veces = self.hechos.get(clave, [0])[0]
            en_curso = abiertos.get(clave, [])
            unidad = self.estimado(clave)
            hecho += unidad * (veces + sum(en_curso))
            total += unidad * max(self.plan.get(clave, 0), veces + len(en_curso))
        return hecho, total

    def porcentaje(self):
        with self.candado:
            if self.inicio is None:
                return self.ultimo
            hecho, total = self._cuentas()
            if total:
                self.ultimo = max(self.ultimo, min(99, int(100 * hecho / total)))  # nunca retrocede
            return self.ultimo

    def faltan(self):
        """Segundos que quedan; None la primera vez, porque todavía no hay nada medido."""
        with self.candado:
            if self.inicio is None or not self.medidos:
                return None
            hecho, total = self._cuentas()
            return max(0.0, total - hecho)

    def llevo(self):
        return time.time() - self.inicio if self.inicio else 0.0

    def terminar(self, resultado, equipo="", descargas=()):
        """Cierra el trabajo, aprende los tiempos y devuelve el informe."""
        with self.candado:
            total = self.llevo()
            for clave, (veces, segundos) in self.hechos.items():
                if veces and resultado == "terminado":
                    nuevo = segundos / veces
                    viejo = self.medidos.get(clave)
                    self.medidos[clave] = round(nuevo if viejo is None else (viejo + nuevo) / 2, 1)
            if self.archivo and resultado == "terminado":
                try:
                    with open(self.archivo, "w", encoding="utf-8") as f:
                        json.dump(self.medidos, f)
                except OSError:
                    pass
            self.informe = self._escribir(total, resultado, equipo, descargas)
            self.ultimo = 100 if resultado == "terminado" else self.ultimo
            self.inicio, self.pila = None, []
            return self.informe

    def _escribir(self, total, resultado, equipo, descargas):
        lineas = ["=== INFORME DE AP ESTUDIO (copia todo) ===", f"Equipo: {equipo or 'desconocido'}",
                  f"Pedido: {self.pedido}", f"Resultado: {resultado}", f"Tiempo total: {reloj(total)}"]
        orden = sorted(self.hechos.items(), key=lambda x: -x[1][1])
        if orden:
            lineas.append("En qué se fue el tiempo (de más a menos):")
            for clave, (veces, segundos) in orden:
                cada = f", {reloj(segundos / veces)} cada vez" if veces > 1 else ""
                lineas.append(f"  {100 * segundos / max(total, 1e-9):3.0f} %  {reloj(segundos)}  "
                              f"{NOMBRES.get(clave, clave)} ({veces} {'vez' if veces == 1 else 'veces'}{cada})")
            lineas.append(f"Lo más lento: {NOMBRES.get(orden[0][0], orden[0][0])}")
        if self.detalles:
            lineas.append("Dentro de la animación (promedio por escena):")
            lineas += [f"  {nombre}: {reloj(s / n)}" for nombre, (n, s) in self.detalles.items()]
        if self.memoria:
            lineas.append(f"Memoria de GPU máxima: {self.memoria:.1f} GB")
        if descargas:
            lineas.append("Descargas (van a la vez, mientras la web ya está abierta):")
            lineas += [f"  {nombre}: {reloj(s)}" for nombre, s in descargas]
        lineas.append("=== FIN DEL INFORME ===")
        return "\n".join(lineas)


avance = Avance()
