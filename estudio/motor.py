"""Modelos en la GPU. Solo uno trabaja a la vez; los demás esperan en la RAM."""
import fnmatch
import gc
import os
import threading
import time
import wave

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import psutil
import torch
from diffusers import AceStepPipeline
from diffusers import BitsAndBytesConfig as DiffusersBnb
from diffusers import Flux2KleinPipeline, LTX2ImageToVideoPipeline, LTX2VideoTransformer3DModel
from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, DISTILLED_SIGMA_VALUES
from diffusers.utils import encode_video
from huggingface_hub import HfApi
from huggingface_hub.constants import HF_HUB_CACHE
from PIL import Image, ImageOps
from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration
from transformers import BitsAndBytesConfig as TransformersBnb

from modelos import EXCLUIR, NOMBRES, PATRONES, REPOS, REVISIONES, bajar
from serie import FPS
from voz import hablar

def _bytes_en_disco(carpeta):
    total = 0
    for raiz, _, archivos in os.walk(carpeta):
        for a in archivos:
            ruta = os.path.join(raiz, a)
            try:
                if not os.path.islink(ruta):
                    total += os.stat(ruta).st_blocks * 512
            except OSError:
                pass
    return total


class Motor:
    def __init__(self, avisar):
        self.avisar = avisar  # avisar(fase, porcentaje, detalle)
        self.cargados = {}
        self.cancelar = False

    def liberar(self):
        self.cargados.clear()
        gc.collect()
        torch.cuda.empty_cache()

    def _descargar(self, clave):
        repo = REPOS[clave]
        carpeta = os.path.join(HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
        total = 0
        try:
            info = HfApi().model_info(repo, revision=REVISIONES.get(clave), files_metadata=True)
            total = sum(
                f.size or 0 for f in info.siblings
                if f.rfilename not in EXCLUIR and any(fnmatch.fnmatch(f.rfilename, p) for p in PATRONES)
            )
        except Exception:
            pass
        fin = threading.Event()

        def vigilar():
            while not fin.wait(1):
                hecho = _bytes_en_disco(carpeta)
                pct = min(99, 100 * hecho / total) if total else 0
                self.avisar(f"Descargando {NOMBRES[clave]}", pct, f"{hecho / 1e9:.1f} de {total / 1e9:.0f} GB")

        hilo = threading.Thread(target=vigilar, daemon=True)
        hilo.start()
        try:
            bajar(clave)
        finally:
            fin.set()
            hilo.join()

    def _obtener(self, clave):
        if clave not in self.cargados:
            if self.cargados and psutil.virtual_memory().available < 35e9:
                self.liberar()
            inicio = time.time()
            self._descargar(clave)
            descargado = time.time()
            self.avisar(f"Cargando {NOMBRES[clave]}", 0, "Puede tardar unos minutos")
            self.cargados[clave] = getattr(self, "_cargar_" + clave)()
            print(f"[tiempo] {NOMBRES[clave]}: descarga {descargado - inicio:.0f} s, "
                  f"carga {time.time() - descargado:.0f} s", flush=True)
        return self.cargados[clave]

    def _cargar_guion(self):
        repo = REPOS["guion"]
        modelo = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16)
        return AutoTokenizer.from_pretrained(repo), modelo

    def _cargar_imagen(self):
        pipe = Flux2KleinPipeline.from_pretrained(REPOS["imagen"], torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        return pipe

    def _cargar_musica(self):
        pipe = AceStepPipeline.from_pretrained(
            REPOS["musica"], revision=REVISIONES["musica"], torch_dtype=torch.bfloat16
        )
        pipe.enable_model_cpu_offload()
        return pipe

    def _cargar_video(self):
        try:
            pipe = LTX2ImageToVideoPipeline.from_pretrained(
                REPOS["video"], revision=REVISIONES["video"], torch_dtype=torch.bfloat16
            )
        except Exception as error:
            # La completa pesa 95 GB: solo se baja si lo activas en las opciones del cuaderno.
            if os.environ.get("PERMITIR_COMPLETA") != "1":
                raise RuntimeError(f"No cargó la versión ligera de LTX: {error}") from error
            self.avisar("La versión ligera falló; bajando la completa", 0, "Son unos 95 GB")
            gc.collect()
            torch.cuda.empty_cache()
            pipe = self._comprimir_video()
        pipe.vae.enable_tiling()
        pipe.enable_model_cpu_offload()
        return pipe

    def _comprimir_video(self):
        self._descargar("video_completo")
        repo = REPOS["video_completo"]
        cuatro_bits = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        transformer = LTX2VideoTransformer3DModel.from_pretrained(
            repo, subfolder="transformer", torch_dtype=torch.bfloat16, quantization_config=DiffusersBnb(**cuatro_bits)
        )
        texto = Gemma3ForConditionalGeneration.from_pretrained(
            repo, subfolder="text_encoder", dtype=torch.bfloat16, quantization_config=TransformersBnb(**cuatro_bits)
        )
        return LTX2ImageToVideoPipeline.from_pretrained(
            repo, transformer=transformer, text_encoder=texto, torch_dtype=torch.bfloat16
        )

    # ------------------------------------------------------------ trabajo

    def voz(self, texto, voz, destino):
        hablar(texto, voz, destino)

    def musica(self, descripcion, segundos, destino):
        pipe = self._obtener("musica")
        self.avisar("Componiendo la música", 50, descripcion[:80])
        audio = pipe(
            prompt=descripcion, lyrics="[instrumental]", audio_duration=float(segundos),
            generator=torch.Generator("cpu").manual_seed(int.from_bytes(os.urandom(3), "big")),
        ).audios[0]
        muestras = (audio.T.float().cpu().clamp(-1, 1) * 32767).short().numpy()
        with wave.open(destino, "wb") as salida:
            salida.setnchannels(muestras.shape[1])
            salida.setsampwidth(2)
            salida.setframerate(pipe.sample_rate)
            salida.writeframes(muestras.tobytes())

    def escribir(self, mensajes):
        tokenizador, modelo = self._obtener("guion")
        self.avisar("Escribiendo el guion", 50, "Pensando la historia")
        modelo.to("cuda")
        try:
            entrada = tokenizador.apply_chat_template(
                mensajes, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True
            ).to("cuda")
            salida = modelo.generate(**entrada, max_new_tokens=6000, do_sample=True, temperature=0.8, top_p=0.9)
            return tokenizador.decode(salida[0][entrada["input_ids"].shape[1]:], skip_special_tokens=True)
        finally:
            modelo.to("cpu")
            torch.cuda.empty_cache()

    def imagen(self, prompt, referencias, tamano, semilla, destino):
        pipe = self._obtener("imagen")
        ancho, alto = tamano
        fotos = [Image.open(r).convert("RGB") for r in referencias]
        pipe(
            prompt=prompt,
            image=fotos or None,
            width=ancho,
            height=alto,
            num_inference_steps=4,
            guidance_scale=1.0,
            generator=torch.Generator("cpu").manual_seed(semilla),
        ).images[0].save(destino)

    def animar(self, prompt, inicio, tamano, segundos, semilla, clip, ultimo, progreso):
        pipe = self._obtener("video")
        ancho, alto = tamano
        pasos = len(DISTILLED_SIGMA_VALUES)

        def paso_hecho(p, paso, _t, datos):
            progreso((paso + 1) / (pasos + 1))
            if self.cancelar:
                p._interrupt = True
            return datos

        video, audio = pipe(
            image=ImageOps.fit(Image.open(inicio).convert("RGB"), (ancho, alto)),
            prompt=prompt,
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            width=ancho,
            height=alto,
            num_frames=segundos * FPS + 1,
            frame_rate=float(FPS),
            num_inference_steps=pasos,
            sigmas=DISTILLED_SIGMA_VALUES,
            guidance_scale=1.0,
            stg_scale=0.0,
            modality_scale=1.0,
            guidance_rescale=0.0,
            audio_guidance_scale=1.0,
            audio_stg_scale=0.0,
            audio_modality_scale=1.0,
            audio_guidance_rescale=0.0,
            generator=torch.Generator("cpu").manual_seed(semilla),
            output_type="np",
            return_dict=False,
            callback_on_step_end=paso_hecho,
        )
        if self.cancelar:
            return False
        encode_video(
            video[0], fps=FPS, output_path=clip, audio=audio[0].float().cpu(),
            audio_sample_rate=pipe.vocoder.config.output_sampling_rate,
        )
        Image.fromarray((video[0][-1] * 255).round().astype("uint8")).save(ultimo)
        return True
