"""Qué modelos usa el estudio. Ejecutado solo, los baja todos al disco antes de abrir la web."""
import shutil
import sys
import time

REPOS = {
    "guion": "Qwen/Qwen3-4B",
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


def bajar(clave):
    from huggingface_hub import snapshot_download

    snapshot_download(REPOS[clave], revision=REVISIONES.get(clave), allow_patterns=PATRONES, ignore_patterns=EXCLUIR)


if __name__ == "__main__":
    libre = shutil.disk_usage("/").free / 1e9
    print(f"Disco libre: {libre:.0f} GB", flush=True)
    inicio = time.time()
    for n, clave in enumerate(NECESARIOS, 1):
        antes = time.time()
        print(f"\n[{n}/{len(NECESARIOS)}] {NOMBRES[clave]}", flush=True)
        try:
            bajar(clave)
        except Exception as e:
            sys.exit(f"No se pudo bajar {NOMBRES[clave]}: {e}")
        print(f"    listo en {time.time() - antes:.0f} s", flush=True)
    print(f"\nModelos en el disco. Total: {(time.time() - inicio) / 60:.1f} minutos", flush=True)
