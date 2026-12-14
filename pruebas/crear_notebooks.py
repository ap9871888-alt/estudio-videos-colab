"""Arma notebooks/estudio_series.ipynb: una sola celda que baja el código de este repositorio y abre la web."""
import ast
import json
import os

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REPO = "https://github.com/ap9871888-alt/estudio-videos-colab.git"

INTRO = """# AP Estudio · videos y series animadas

1. **Entorno de ejecución → Cambiar tipo** → **GPU L4** o **A100**, con **RAM alta**.
2. Pulsa el botón de reproducir de la celda de abajo y acepta el permiso de Google Drive.
3. Espera el enlace `gradio.live` y ábrelo con el usuario y contraseña que salen junto a él.

Los modelos (unos 55 GB) se bajan al disco de Colab mientras la web ya está abierta.
Todo lo que creas se guarda en `Drive/estudio_series`."""

CELDA = f"""#@title Abrir el estudio (una sola celda: deja que corra) {{ display-mode: "form" }}
GUARDAR_EN_DRIVE = True  #@param {{type:"boolean"}}
USAR_PASSWORD = True  #@param {{type:"boolean"}}
PERMITIR_COMPLETA = False  #@param {{type:"boolean"}}
import os, shutil, subprocess, sys
import psutil, torch

assert torch.cuda.is_available(), "No hay GPU. Ve a Entorno de ejecución → Cambiar tipo y elige L4 o A100."
p = torch.cuda.get_device_properties(0)
vram, ram, disco = p.total_memory / 1e9, psutil.virtual_memory().total / 1e9, shutil.disk_usage("/").free / 1e9
print(f"{{p.name}}: {{vram:.0f}} GB de GPU, {{ram:.0f}} GB de RAM, {{disco:.0f}} GB de disco libre")
assert vram > 20, "Esta GPU es muy pequeña (¿T4?). Elige L4 o A100."
assert ram > 40, "Falta RAM. Activa 'RAM alta' en Entorno de ejecución → Cambiar tipo."
assert disco > 70, "Poco disco. Usa Desconectar y borrar el entorno, y empieza de nuevo."

os.environ.update(PERMITIR_COMPLETA="1" if PERMITIR_COMPLETA else "0", USAR_PASSWORD="1" if USAR_PASSWORD else "0",
                  EN_DRIVE="1" if GUARDAR_EN_DRIVE else "0", CARPETA_SERIES="/content/series",
                  HF_XET_HIGH_PERFORMANCE="1")
if GUARDAR_EN_DRIVE:  # primero, para que el permiso se pida enseguida
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["CARPETA_SERIES"] = "/content/drive/MyDrive/estudio_series"


def correr(*orden):
    r = subprocess.run(orden, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:])
        raise RuntimeError("Falló la instalación; copia lo de arriba.")


print("Bajando el código...", flush=True)
shutil.rmtree("/content/codigo", ignore_errors=True)
correr("git", "clone", "-q", "--depth", "1", "{REPO}", "/content/codigo")
print("Instalando (2-3 minutos)...", flush=True)
correr(sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers==0.43.0", "transformers>=5.5,<6", "accelerate",
       "bitsandbytes>=0.46", "gradio>=6,<7", "piper-tts>=1.9", "av", "ftfy", "sentencepiece")
print("Abriendo el estudio...", flush=True)
!rm -f /content/apagar
!cd /content/codigo/estudio && python -u web.py
if os.path.exists("/content/apagar"):
    from google.colab import drive, runtime
    if GUARDAR_EN_DRIVE:
        drive.flush_and_unmount()
    runtime.unassign()"""


def celda(tipo, texto, **mas):
    return dict(cell_type=tipo, source=texto.splitlines(True), **mas)


celdas = [celda("markdown", INTRO, metadata={}),
          celda("code", CELDA, metadata={"cellView": "form"}, execution_count=None, outputs=[])]
ast.parse("\n".join(x for x in CELDA.splitlines() if not x.startswith("!")))

nb = {"nbformat": 4, "nbformat_minor": 0, "cells": celdas,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4", "machine_shape": "hm"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
with open(os.path.join(RAIZ, "notebooks", "estudio_series.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("notebook OK:", len(celdas), "celdas")
