"""Arma notebooks/estudio_series.ipynb a partir del código de estudio/ (autocontenido)."""
import ast
import json
import os

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

INTRO = """# 🎞️ Estudio de series animadas

1. **Entorno de ejecución → Cambiar tipo** → **GPU A100** (o L4) y **RAM alta**.
2. **Entorno de ejecución → Ejecutar todas** y acepta el permiso de Google Drive.
3. Abre el enlace `gradio.live` con el usuario y contraseña que salen abajo.

**En la web:** en la pestaña *Crear* escribe tu idea y pulsa **Generar video** o **Generar serie**. Hace todo solo.
Para seguir la historia pulsa *Continuar la historia*. Las demás pestañas son para ajustar detalles.

Todo se guarda en `Drive/estudio_series`. Cada vez que abres un entorno nuevo se descargan unos 55 GB de modelos al disco de Colab (no a tu Drive)."""

GPU = """#@title 1. Comprobar el equipo
import shutil
import psutil
import torch
assert torch.cuda.is_available(), "No hay GPU. Ve a Entorno de ejecución → Cambiar tipo y elige A100 o L4."
p = torch.cuda.get_device_properties(0)
vram, ram, disco = p.total_memory / 1e9, psutil.virtual_memory().total / 1e9, shutil.disk_usage("/").free / 1e9
print(f"{p.name}: {vram:.0f} GB de GPU, {ram:.0f} GB de RAM, {disco:.0f} GB de disco libre")
assert vram > 20, "Esta GPU es muy pequeña (¿T4?). Elige A100 o L4 en Cambiar tipo de entorno."
assert ram > 40, "Falta RAM. Activa 'RAM alta' en Entorno de ejecución → Cambiar tipo."
assert disco > 70, "Poco disco. Usa Desconectar y borrar el entorno, y empieza de nuevo." """

INSTALAR = """#@title 2. Instalar (2-3 minutos)
%pip install -q -U "diffusers==0.43.0" "transformers>=5.5,<6" accelerate "bitsandbytes>=0.46" "gradio>=5.11" "piper-tts>=1.9" av ftfy sentencepiece
!mkdir -p /content/estudio"""

OPCIONES = """#@title 3. Opciones
GUARDAR_EN_DRIVE = True  #@param {type:"boolean"}
USAR_PASSWORD = True  #@param {type:"boolean"}
PERMITIR_COMPLETA = False  #@param {type:"boolean"}
import os
os.environ["PERMITIR_COMPLETA"] = "1" if PERMITIR_COMPLETA else "0"
os.environ["USAR_PASSWORD"] = "1" if USAR_PASSWORD else "0"
os.environ["CARPETA_SERIES"] = "/content/series"
os.environ["EN_DRIVE"] = "1" if GUARDAR_EN_DRIVE else "0"
if GUARDAR_EN_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["CARPETA_SERIES"] = "/content/drive/MyDrive/estudio_series\""""

DESCARGAR = """#@title 5. Bajar los modelos al disco (una vez por entorno)
!cd /content/estudio && python modelos.py"""

LANZAR = """#@title 6. Abrir el estudio (deja esta celda corriendo)
!rm -f /content/apagar
!cd /content/estudio && python -u web.py
import os
if os.path.exists("/content/apagar"):
    from google.colab import drive, runtime
    drive.flush_and_unmount()
    runtime.unassign()"""


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}


def code(t, form=True):
    return {"cell_type": "code", "metadata": {"cellView": "form"} if form else {},
            "execution_count": None, "outputs": [], "source": t.splitlines(True)}


celdas = [md(INTRO), code(GPU), code(INSTALAR), code(OPCIONES), md("**4. Código del estudio** (no hace falta tocarlo)")]
for nombre in ("modelos.py", "serie.py", "voz.py", "motor.py", "web.py"):
    with open(os.path.join(RAIZ, "estudio", nombre), encoding="utf-8") as f:
        fuente = f.read()
    ast.parse(fuente)
    celdas.append(code(f"%%writefile /content/estudio/{nombre}\n{fuente}", form=False))
celdas.append(code(DESCARGAR))
celdas.append(code(LANZAR))

for c in celdas:
    if c["cell_type"] == "code":
        ast.parse("\n".join(x for x in "".join(c["source"]).splitlines() if not x.startswith(("%", "!"))))

nb = {"nbformat": 4, "nbformat_minor": 0, "cells": celdas,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
with open(os.path.join(RAIZ, "notebooks", "estudio_series.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("notebook OK:", len(celdas), "celdas")
