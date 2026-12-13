"""Voces en español con Piper. Corre en la CPU, no gasta memoria de la GPU."""
import subprocess
import wave

from huggingface_hub import hf_hub_download
from piper_tts import PiperVoice, SynthesisConfig

from serie import VOCES

REPO = "rhasspy/piper-voices"
REVISION = "787e2bde51f316fdd6727dbe37b765f37c766413"
_cargadas = {}


def _modelo(ruta):
    if ruta not in _cargadas:
        onnx = hf_hub_download(REPO, ruta + ".onnx", revision=REVISION)
        hf_hub_download(REPO, ruta + ".onnx.json", revision=REVISION)
        _cargadas[ruta] = PiperVoice.load(onnx)
    return _cargadas[ruta]


def hablar(texto, voz, destino):
    ruta, hablante, tono = VOCES[voz]
    modelo = _modelo(ruta)
    original = destino + ".original.wav"
    with wave.open(original, "wb") as salida:
        modelo.synthesize_wav(texto, salida, syn_config=SynthesisConfig(speaker_id=hablante))
    hz = modelo.config.sample_rate
    # cambia el tono sin cambiar la velocidad
    filtro = f"asetrate={int(hz * tono)},aresample={hz},atempo={1 / tono:.4f}"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", original, "-af", filtro, destino], check=True)
