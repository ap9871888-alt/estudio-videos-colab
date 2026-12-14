"""Qué modelos usa el estudio. Ejecutado solo, los baja todos al disco antes de abrir la web."""
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# el ligero pesa menos de la mitad; el otro escribe mejores historias
GUIONISTAS = {"Ligero (rápido)": "Qwen/Qwen3-1.7B", "Mejor historia": "Qwen/Qwen3-4B"}
REPOS = {
    "guion": GUIONISTAS["Ligero (rápido)"],
    "imagen": "black-forest-labs/FLUX.2-klein-4B",
    # LTX ya comprimido a 4 bits (unos 31 GB en vez de 95). Se fija la versión exacta.
    "video": "OzzyGT/LTX-2.3-Distilled-bnb-nf4",
    "video_completo": "diffusers/LTX-2.3-Distilled-Diffusers",
    "musica": "ACE-Music/acestep-v15-xl-turbo-diffusers",
}
REVISIONES = {
    "video": "0b921790a5ad18a3c493e64b162dae5ce2834fa9",
    "musica": "200ba991ae448051e14b0183157e35c2d27c9fb0",
}
NOMBRES = {
    "guion": "Qwen3 (guionista)", "imagen": "FLUX.2 klein (dibujante)", "video": "LTX 2.3 (animador)",
    "video_completo": "LTX 2.3 completo", "musica": "ACE-Step 1.5 (músico)",
}
PATRONES = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"]
EXCLUIR = ["flux-2-klein-4b.safetensors"]  # copia en un solo archivo que no se usa
NECESARIOS = ["guion", "imagen", "video"]  # la música solo se baja si la pides


# si falta RAM se sueltan en este orden; el animador es el que más cuesta volver a cargar
ORDEN_SOLTAR = ["musica", "imagen", "guion", "video"]
MARGEN_RAM = 6e9


def que_soltar(cargados, pesos, disponible, necesario):
    """Los modelos mínimos que hay que quitar de la RAM para que quepa el siguiente."""
    soltar = []
    for clave in ORDEN_SOLTAR:
        if disponible >= necesario:
            break
        if clave in cargados:
            soltar.append(clave)
            disponible += pesos.get(clave, 0)
    return soltar


TIEMPOS = []  # [(qué, segundos)], para ver en la web cuánto tardó cada cosa


def anotar(nombre, segundos):
    TIEMPOS.append((nombre, segundos))
    print(f"[tiempo] {nombre}: {segundos:.0f} s", flush=True)


def bajar(clave):
    from huggingface_hub import snapshot_download

    snapshot_download(REPOS[clave], revision=REVISIONES.get(clave), allow_patterns=PATRONES, ignore_patterns=EXCLUIR)


def bajar_todos(avisar=lambda listos, total: None):
    """Baja a la vez los modelos necesarios. Devuelve los errores que hubo."""
    inicio, listos, errores = time.time(), [], []
    avisar(0, len(NECESARIOS))

    def uno(clave):
        antes = time.time()
        try:
            bajar(clave)
        except Exception as error:
            errores.append(f"{NOMBRES[clave]}: {error}")
            return
        anotar(f"descarga de {NOMBRES[clave]}", time.time() - antes)
        listos.append(clave)
        avisar(len(listos), len(NECESARIOS))

    print(f"Disco libre: {shutil.disk_usage('/').free / 1e9:.0f} GB", flush=True)
    with ThreadPoolExecutor(len(NECESARIOS)) as hilos:
        list(hilos.map(uno, NECESARIOS))
    anotar("descarga de todos los modelos", time.time() - inicio)
    return errores


if __name__ == "__main__":
    fallos = bajar_todos()
    if fallos:
        sys.exit("No se pudo bajar: " + "; ".join(fallos))
