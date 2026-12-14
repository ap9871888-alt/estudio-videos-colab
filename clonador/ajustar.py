"""Adapta el script oficial de entrenamiento de Qwen3-TTS a Colab (sin flash-attn) y lo ejecuta."""
import argparse
import os
import shutil
import subprocess
import sys

REPO = "https://github.com/QwenLM/Qwen3-TTS.git"
COMMIT = "022e286b98fbec7e1e916cb940cdf532cd9f488e"
CAMBIOS = [
    # Colab no trae flash-attn
    ('attn_implementation="flash_attention_2",', 'attn_implementation="sdpa",'),
    # el registro en tensorboard exige una carpeta que el script no indica
    (', log_with="tensorboard")', ')'),
    # guardar solo la última vuelta: cada copia pesa varios GB
    ('if accelerator.is_main_process:', 'if accelerator.is_main_process and epoch == num_epochs - 1:'),
]


def adaptar(ruta):
    with open(ruta, encoding="utf-8") as f:
        codigo = f.read()
    for viejo, nuevo in CAMBIOS:
        if codigo.count(viejo) != 1:
            raise SystemExit(f"El script de Qwen cambió y no puedo adaptarlo ({viejo}).")
        codigo = codigo.replace(viejo, nuevo)
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(codigo)


def bajar_scripts(destino):
    if not os.path.isdir(destino):
        subprocess.run(["git", "clone", "-q", REPO, destino], check=True)
    subprocess.run(["git", "-C", destino, "checkout", "-q", "-f", COMMIT], check=True)
    carpeta = os.path.join(destino, "finetuning")
    adaptar(os.path.join(carpeta, "sft_12hz.py"))
    return carpeta


def entrenar(carpeta, datos, modelo, codec, salida, nombre, vueltas, lote=2, lr=2e-6, dispositivo="cuda:0"):
    codigos = os.path.join(datos, "train_with_codes.jsonl")
    subprocess.run([sys.executable, "prepare_data.py", "--device", dispositivo, "--tokenizer_model_path", codec,
                    "--input_jsonl", os.path.join(datos, "train_raw.jsonl"), "--output_jsonl", codigos],
                   cwd=carpeta, check=True)
    shutil.rmtree(salida, ignore_errors=True)
    subprocess.run([sys.executable, "sft_12hz.py", "--init_model_path", modelo, "--output_model_path", salida,
                    "--train_jsonl", codigos, "--batch_size", str(lote), "--lr", str(lr),
                    "--num_epochs", str(vueltas), "--speaker_name", nombre], cwd=carpeta, check=True)
    return os.path.join(salida, f"checkpoint-epoch-{vueltas - 1}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--datos", required=True)
    a.add_argument("--salida", required=True)
    a.add_argument("--nombre", required=True)
    a.add_argument("--vueltas", type=int, default=10)
    args = a.parse_args()

    import torch

    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise SystemExit("Para entrenar elige una GPU L4 o A100 (la T4 no sirve).")
    from huggingface_hub import snapshot_download

    from logica import MODELOS_VOZ

    repo, version = MODELOS_VOZ["Calidad (1.7B)"]
    modelo = snapshot_download(repo, revision=version)
    modelo = os.path.realpath(modelo)
    listo = entrenar(bajar_scripts("/content/Qwen3-TTS"), args.datos, modelo, "Qwen/Qwen3-TTS-Tokenizer-12Hz",
                     args.salida, args.nombre, args.vueltas)
    print("Voz entrenada en", listo)
