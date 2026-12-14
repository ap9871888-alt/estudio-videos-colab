"""Arma notebooks/clonar_voz.ipynb a partir del código de clonador/ (autocontenido)."""
import ast
import json
import os

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

INTRO = """# 🎙️ AP Voces

1. **Entorno de ejecución → Cambiar tipo** → **GPU T4** basta (L4 o A100 van más rápido).
2. **Entorno de ejecución → Ejecutar todas** y acepta el permiso de Google Drive.
3. Abre el enlace `gradio.live` con el usuario y contraseña que salen abajo.

**Más velocidad:** con **L4** el audio sale bastante antes que con T4.

**En la app** (secciones Crear, Biblioteca, Voces, Herramientas y Ayuda): sube o graba 7 a 15 segundos de voz, elige **Voz nueva** (graba y guárdala), **Mis voces** o **Varias voces**, pega el texto y pulsa **Generar audio**. El estilo, el idioma, la limpieza y el orden del texto son automáticos.

Usa solo tu voz o la de alguien que te haya dado permiso. No la uses para hacerte pasar por otra persona.

Los audios se guardan en la carpeta de tu Drive que escribas en la web (por defecto `clonador_voz/audios`).

Si ya habías usado este entorno con otra versión, primero **Desconectar y borrar el entorno**."""

INSTALAR = """#@title 1. Instalar (2-4 minutos)
import torch
assert torch.cuda.is_available(), "No hay GPU. Ve a Entorno de ejecución → Cambiar tipo y elige T4, L4 o A100."
!apt-get -qq install -y sox > /dev/null
%pip install -q -U "faster-qwen3-tts==0.5.4" "transformers==5.15.1" "gradio>=6,<7" "num2words>=0.5.14" "qrcode[pil]"
!mkdir -p /content/clonador"""

OPCIONES = """#@title 2. Opciones
GUARDAR_EN_DRIVE = True  #@param {type:"boolean"}
USAR_PASSWORD = True  #@param {type:"boolean"}
APAGAR_SI_NO_LO_USO_MINUTOS = 30  #@param {type:"integer"}
import os
os.environ["USAR_PASSWORD"] = "1" if USAR_PASSWORD else "0"
os.environ["APAGAR_SIN_USO_MIN"] = str(APAGAR_SI_NO_LO_USO_MINUTOS)
os.environ["CARPETA_DRIVE"] = ""
os.environ["CARPETA_VOCES"] = "/content/voces"
if GUARDAR_EN_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["CARPETA_VOCES"] = "/content/drive/MyDrive/clonador_voz"
    os.environ["CARPETA_DRIVE"] = "/content/drive/MyDrive\""""

DESCARGAR = """#@title 4. Bajar los modelos al disco (unos 13 GB, una vez por entorno)
!cd /content/clonador && python logica.py"""

LANZAR = """#@title 5. Abrir el clonador (deja esta celda corriendo)
!rm -f /content/apagar
!cd /content/clonador && python -u app.py
import os
if os.path.exists("/content/apagar"):
    from google.colab import drive, runtime
    if os.environ.get("CARPETA_DRIVE"):
        drive.flush_and_unmount()
    runtime.unassign()"""


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}


def code(t, form=True):
    return {"cell_type": "code", "metadata": {"cellView": "form"} if form else {},
            "execution_count": None, "outputs": [], "source": t.splitlines(True)}


celdas = [md(INTRO), code(INSTALAR), code(OPCIONES), md("**3. Código** (no hace falta tocarlo)")]
for nombre in ("logica.py", "extras.py", "app.py"):
    with open(os.path.join(RAIZ, "clonador", nombre), encoding="utf-8") as f:
        fuente = f.read()
    ast.parse(fuente)
    celdas.append(code(f"%%writefile /content/clonador/{nombre}\n{fuente}", form=False))
celdas.append(code(DESCARGAR))
celdas.append(code(LANZAR))

for c in celdas:
    if c["cell_type"] == "code":
        ast.parse("\n".join(x for x in "".join(c["source"]).splitlines() if not x.startswith(("%", "!"))))

nb = {"nbformat": 4, "nbformat_minor": 0, "cells": celdas,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
with open(os.path.join(RAIZ, "notebooks", "clonar_voz.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("notebook OK:", len(celdas), "celdas")
