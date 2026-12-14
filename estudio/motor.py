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
from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
from diffusers.utils import encode_video
from huggingface_hub import HfApi
from huggingface_hub.constants import HF_HUB_CACHE
from PIL import Image, ImageOps
from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration
from transformers import BitsAndBytesConfig as TransformersBnb

from avance import avance
from modelos import (EXCLUIR, GUIONISTAS, MARGEN_RAM, NOMBRES, PATRONES, REPOS, REVISIONES, anotar, bajar,
                     que_soltar)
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
        self.pesos = {}   # bytes que ocupa cada modelo cargado
        self.textos = {}  # descripciones de escena ya preparadas
        self.cancelar = False

    def liberar(self):
        self.cargados.clear()
        self.textos.clear()
        gc.collect()
        torch.cuda.empty_cache()

    def _carpeta(self, clave):
        return os.path.join(HF_HUB_CACHE, "models--" + REPOS[clave].replace("/", "--"))

    def _hacer_sitio(self, clave):
        """Deja en la RAM todo lo que quepa: volver a cargar un modelo cuesta minutos."""
        necesario = _bytes_en_disco(self._carpeta(clave)) + MARGEN_RAM
        fuera = que_soltar(self.cargados, self.pesos, psutil.virtual_memory().available, necesario)
        for otro in fuera:
            print(f"Sin RAM para todo: se suelta {NOMBRES[otro]}", flush=True)
            del self.cargados[otro]
        if "video" in fuera:
            self.textos.clear()
        if fuera:
            gc.collect()
            torch.cuda.empty_cache()

    def _descargar(self, clave):
        repo = REPOS[clave]
        carpeta = self._carpeta(clave)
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
                avance.parte(pct / 100)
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
            inicio = time.time()
            with avance.paso("descarga"):
                self._descargar(clave)
            descargado = time.time()
            self._hacer_sitio(clave)
            self.pesos[clave] = _bytes_en_disco(self._carpeta(clave))
            self.avisar(f"Cargando {NOMBRES[clave]}", 0, "Puede tardar unos minutos")
            with avance.paso("carga_" + clave):
                self.cargados[clave] = getattr(self, "_cargar_" + clave)()
            if descargado - inicio > 2:
                anotar(f"espera de la descarga de {NOMBRES[clave]}", descargado - inicio)
            anotar(f"carga de {NOMBRES[clave]}", time.time() - descargado)
        return self.cargados[clave]

    def guionista(self, cual):
        """Cambia de guionista; el anterior se suelta."""
        repo = GUIONISTAS.get(cual, REPOS["guion"])
        if repo != REPOS["guion"]:
            REPOS["guion"] = repo
            self.cargados.pop("guion", None)
            gc.collect()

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

    def preparar_textos(self, prompts):
        """Convierte de una vez las descripciones de todas las escenas.

        Así el lector de texto (8 GB) sube a la GPU una sola vez y no antes de cada escena.
        """
        pipe = self._obtener("video")
        self.textos = {p: v for p, v in self.textos.items() if p in prompts}
        faltan = [p for p in dict.fromkeys(prompts) if p not in self.textos]
        try:
            with torch.no_grad():
                for i, prompt in enumerate(faltan):
                    if self.cancelar:
                        break
                    self.avisar("Preparando los textos de las escenas", 100 * i / len(faltan))
                    emb, mascara, _, _ = pipe.encode_prompt(prompt, do_classifier_free_guidance=False)
                    self.textos[prompt] = (emb.cpu(), mascara.cpu())
                    avance.parte((i + 1) / len(faltan))
        except Exception as error:
            # solo es un atajo: sin él, cada escena lee su texto como siempre
            print(f"No se pudieron preparar los textos por adelantado: {error}", flush=True)
        finally:
            pipe.maybe_free_model_hooks()

    def animar(self, prompt, inicio, tamano, segundos, semilla, clip, ultimo, progreso):
        pipe = self._obtener("video")
        ancho, alto = tamano
        pasos = len(DISTILLED_SIGMA_VALUES)
        marcas = [time.time()]
        torch.cuda.reset_peak_memory_stats()

        def paso_hecho(p, paso, _t, datos):
            marcas.append(time.time())
            progreso((paso + 1) / (pasos + 1))
            if self.cancelar:
                p._interrupt = True
            return datos

        if prompt in self.textos:
            emb, mascara = self.textos[prompt]
            texto = dict(prompt_embeds=emb.to("cuda"), prompt_attention_mask=mascara.to("cuda"))
        else:
            texto = dict(prompt=prompt)
        video, audio = pipe(
            image=ImageOps.fit(Image.open(inicio).convert("RGB"), (ancho, alto)),
            **texto,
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
        generado = time.time()
        if len(marcas) > 1:
            avance.detalle("preparar el texto y la imagen, y primer paso", marcas[1] - marcas[0])
            avance.detalle("resto de pasos de difusión", marcas[-1] - marcas[1])
            avance.detalle("convertir a imágenes y sonido", generado - marcas[-1])
        avance.usar_memoria(torch.cuda.max_memory_allocated() / 1e9)
        encode_video(
            video[0], fps=FPS, output_path=clip, audio=audio[0].float().cpu(),
            audio_sample_rate=pipe.vocoder.config.output_sampling_rate,
        )
        Image.fromarray((video[0][-1] * 255).round().astype("uint8")).save(ultimo)
        avance.detalle("guardar el mp4", time.time() - generado)
        return True
