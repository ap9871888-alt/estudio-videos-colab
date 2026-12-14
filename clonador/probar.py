"""Dice un texto con la voz entrenada y, si hay muestra, también con la clonación de siempre."""
import argparse
import os

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from logica import MODELOS_VOZ

a = argparse.ArgumentParser()
a.add_argument("--entrenado", required=True)
a.add_argument("--nombre", required=True)
a.add_argument("--texto", required=True)
a.add_argument("--idioma", default="Spanish")
a.add_argument("--salida", required=True)
args = a.parse_args()
os.makedirs(args.salida, exist_ok=True)


def cargar(ruta, **mas):
    return Qwen3TTSModel.from_pretrained(ruta, device_map="cuda:0", dtype=torch.bfloat16,
                                         attn_implementation="sdpa", **mas)


modelo = cargar(args.entrenado)
audios, sr = modelo.generate_custom_voice(text=args.texto, speaker=args.nombre, language=args.idioma)
sf.write(os.path.join(args.salida, "entrenada.wav"), audios[0], sr)
del modelo
torch.cuda.empty_cache()

# la de siempre: clonación con una muestra, para saber si entrenar valió la pena
referencia = os.path.join(args.entrenado, "referencia.wav")
if os.path.exists(referencia):
    with open(os.path.join(args.entrenado, "referencia.txt"), encoding="utf-8") as f:
        texto_referencia = f.read().strip()
    repo, version = MODELOS_VOZ["Calidad (1.7B)"]
    modelo = cargar(repo, revision=version)
    audios, sr = modelo.generate_voice_clone(text=args.texto, language=args.idioma, ref_audio=referencia,
                                             ref_text=texto_referencia or None,
                                             x_vector_only_mode=not texto_referencia)
    sf.write(os.path.join(args.salida, "clonada.wav"), audios[0], sr)
