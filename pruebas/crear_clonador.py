"""Arma notebooks/clonar_voz.ipynb a partir del código de clonador/ (autocontenido)."""
import ast
import json
import os

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

INTRO = """# 🎙️ Clonador de voz

1. **Entorno de ejecución → Cambiar tipo** → **GPU T4** basta (L4 o A100 van más rápido).
2. **Entorno de ejecución → Ejecutar todas** y acepta el permiso de Google Drive.
3. Abre el enlace `gradio.live` con el usuario y contraseña que salen abajo.

**En la web:** sube o graba 10 a 20 segundos de voz, revisa la transcripción, escribe el texto y pulsa **Generar audio**.

Usa solo tu voz o la de alguien que te haya dado permiso. No la uses para hacerte pasar por otra persona.

Las voces y los audios quedan en `Drive/clonador_voz`."""

INSTALAR = """#@title 1. Instalar (2-4 minutos)
import torch
assert torch.cuda.is_available(), "No hay GPU. Ve a Entorno de ejecución → Cambiar tipo y elige T4, L4 o A100."
!apt-get -qq install -y sox > /dev/null
%pip install -q -U "qwen-tts==0.1.1" "gradio>=5.11"
!mkdir -p /content/clonador"""

OPCIONES = """#@title 2. Opciones
GUARDAR_EN_DRIVE = True  #@param {type:"boolean"}
USAR_PASSWORD = True  #@param {type:"boolean"}
import os
os.environ["USAR_PASSWORD"] = "1" if USAR_PASSWORD else "0"
os.environ["CARPETA_VOCES"] = "/content/voces"
if GUARDAR_EN_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["CARPETA_VOCES"] = "/content/drive/MyDrive/clonador_voz\""""

LANZAR = """#@title 4. Abrir el clonador (deja esta celda corriendo)
!cd /content/clonador && python -u app.py"""


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}


def code(t, form=True):
    return {"cell_type": "code", "metadata": {"cellView": "form"} if form else {},
            "execution_count": None, "outputs": [], "source": t.splitlines(True)}


celdas = [md(INTRO), code(INSTALAR), code(OPCIONES), md("**3. Código** (no hace falta tocarlo)")]
for nombre in ("logica.py", "app.py"):
    with open(os.path.join(RAIZ, "clonador", nombre), encoding="utf-8") as f:
        fuente = f.read()
    ast.parse(fuente)
    celdas.append(code(f"%%writefile /content/clonador/{nombre}\n{fuente}", form=False))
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
