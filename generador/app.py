import fnmatch
import gc
import html
import os
import random
import secrets
import shutil
import subprocess
import threading
import time
import traceback

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gradio as gr
import psutil
import torch
from diffusers import (
    AutoencoderKLWan,
    LTX2ImageToVideoPipeline,
    LTX2Pipeline,
    LTX2VideoTransformer3DModel,
    WanImageToVideoPipeline,
    WanPipeline,
)
from diffusers import BitsAndBytesConfig as DiffusersBnb
from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, DISTILLED_SIGMA_VALUES
from diffusers.utils import encode_video
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE
from PIL import ImageOps
from transformers import BitsAndBytesConfig as TransformersBnb
from transformers import Gemma3ForConditionalGeneration

CARPETA = os.environ.get("CARPETA_VIDEOS", "/content/videos")
os.makedirs(CARPETA, exist_ok=True)

WAN = "Wan 2.2 (calidad, sin audio)"
LTX = "LTX 2.3 (rápido, con audio)"
REPOS = {WAN: "Wan-AI/Wan2.2-TI2V-5B-Diffusers", LTX: "OzzyGT/LTX-2.3-Distilled-bnb-nf4"}
LTX_COMPLETO = "diffusers/LTX-2.3-Distilled-Diffusers"
# LTX ya comprimido a 4 bits (unos 31 GB en vez de 95), con la versión exacta fijada
REVISIONES = {LTX: "0b921790a5ad18a3c493e64b162dae5ce2834fa9"}
PATRONES = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"]

FPS = 24
TAMANOS = {
    WAN: {
        "Horizontal 16:9 (720p)": (1280, 704),
        "Vertical 9:16 (720p)": (704, 1280),
        "Horizontal rápido (480p)": (832, 480),
        "Vertical rápido (480p)": (480, 832),
    },
    LTX: {
        "Horizontal 16:9 (720p)": (1280, 704),
        "Vertical 9:16 (720p)": (704, 1280),
        "Horizontal rápido (540p)": (960, 544),
        "Vertical rápido (540p)": (544, 960),
    },
}
WAN_NEGATIVO = (
    "blurry, low quality, worst quality, jpeg artifacts, static image, overexposed, "
    "subtitles, watermark, text, deformed, disfigured, bad anatomy, extra fingers, fused fingers"
)

VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0

# Estado compartido entre la web y el trabajador que genera
candado = threading.Lock()
hay_trabajo = threading.Event()
trabajos = []  # cada video pedido es un diccionario
cargados = {}  # modelo -> {"pipe", "imagen", "en_gpu"}
estado = {"fase": "Listo", "pct": 0, "detalle": "", "version": 0, "modulos": [], "cancelar": False}
config = {"ahorro": False}


def poner(fase, pct=0, detalle=""):
    estado.update(fase=fase, pct=max(0, min(100, int(pct))), detalle=detalle)


# ---------------------------------------------------------------- modelos

def bytes_en_disco(carpeta):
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


def descargar(modelo):
    repo = REPOS[modelo]
    carpeta = os.path.join(HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
    total = 0
    try:
        info = HfApi().model_info(repo, revision=REVISIONES.get(modelo), files_metadata=True)
        total = sum(f.size or 0 for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, p) for p in PATRONES))
    except Exception:
        pass  # sin el tamaño total solo se muestran los GB bajados

    fin = threading.Event()

    def vigilar():
        while not fin.wait(1):
            hecho = bytes_en_disco(carpeta)
            pct = min(99, 100 * hecho / total) if total else 0
            poner(f"Descargando {modelo}", pct, f"{hecho / 1e9:.1f} de {total / 1e9:.0f} GB")

    poner(f"Descargando {modelo}", 0, "Comprobando archivos")
    hilo = threading.Thread(target=vigilar, daemon=True)
    hilo.start()
    try:
        snapshot_download(repo, revision=REVISIONES.get(modelo), allow_patterns=PATRONES)
    finally:
        fin.set()
        hilo.join()


def cargar_wan():
    repo = REPOS[WAN]
    poner("Cargando Wan en memoria", 20, "Decodificador de video")
    vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32)
    poner("Cargando Wan en memoria", 40, "Transformer y codificador de texto")
    pipe = WanPipeline.from_pretrained(repo, vae=vae, torch_dtype=torch.bfloat16)
    # Con transformers 5 los pesos del codificador de texto pueden quedar sin enlazar
    pipe.text_encoder.encoder.embed_tokens.weight = pipe.text_encoder.shared.weight
    pipe.vae.enable_tiling()
    return pipe


def cargar_ltx():
    poner("Cargando LTX en memoria", 30, "Versión comprimida")
    try:
        pipe = LTX2Pipeline.from_pretrained(REPOS[LTX], revision=REVISIONES[LTX], torch_dtype=torch.bfloat16)
    except Exception:
        traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
        pipe = comprimir_ltx()
    pipe.vae.enable_tiling()
    return pipe


def comprimir_ltx():
    """Plan B: baja el modelo completo (95 GB) y lo comprime aquí."""
    repo = LTX_COMPLETO
    cuatro_bits = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    poner("Cargando LTX en memoria", 15, "Transformer (4 bits)")
    transformer = LTX2VideoTransformer3DModel.from_pretrained(
        repo, subfolder="transformer", torch_dtype=torch.bfloat16, quantization_config=DiffusersBnb(**cuatro_bits)
    )
    poner("Cargando LTX en memoria", 50, "Codificador de texto (4 bits)")
    text_encoder = Gemma3ForConditionalGeneration.from_pretrained(
        repo, subfolder="text_encoder", dtype=torch.bfloat16, quantization_config=TransformersBnb(**cuatro_bits)
    )
    poner("Cargando LTX en memoria", 80, "Video, audio y conectores")
    return LTX2Pipeline.from_pretrained(
        repo, transformer=transformer, text_encoder=text_encoder, torch_dtype=torch.bfloat16
    )


def liberar():
    cargados.clear()
    estado["modulos"] = []
    gc.collect()
    torch.cuda.empty_cache()


def sacar_de_gpu(excepto):
    for nombre, m in cargados.items():
        if nombre != excepto and m["en_gpu"]:
            m["pipe"].to("cpu")
            m["en_gpu"] = False
    gc.collect()
    torch.cuda.empty_cache()


def quiere_gpu_completa(modelo):
    # Wan entero cabe en una A100. LTX (4 bits) siempre reparte entre RAM y GPU.
    return modelo == WAN and not config["ahorro"] and VRAM_GB >= 35


def obtener_pipe(modelo, con_imagen):
    sacar_de_gpu(excepto=modelo)
    if modelo not in cargados:
        # Se conserva el otro modelo en la RAM solo si queda sitio
        if cargados and psutil.virtual_memory().available < 40e9:
            liberar()
        descargar(modelo)
        pipe = cargar_wan() if modelo == WAN else cargar_ltx()
        cargados[modelo] = {"pipe": pipe, "imagen": None, "en_gpu": False}

    m = cargados[modelo]
    pipe = m["pipe"]
    if con_imagen:
        if m["imagen"] is None:
            if modelo == WAN:
                m["imagen"] = WanImageToVideoPipeline(
                    tokenizer=pipe.tokenizer,
                    text_encoder=pipe.text_encoder,
                    vae=pipe.vae,
                    scheduler=pipe.scheduler,
                    transformer=pipe.transformer,
                    expand_timesteps=True,
                )
            else:
                m["imagen"] = LTX2ImageToVideoPipeline(**pipe.components)
        pipe = m["imagen"]

    if quiere_gpu_completa(modelo):
        if not m["en_gpu"]:
            pipe.remove_all_hooks()
            pipe.to("cuda")
            m["en_gpu"] = True
    else:
        pipe.enable_model_cpu_offload()
        m["en_gpu"] = False
    anotar_modulos(modelo, pipe)
    return pipe


def anotar_modulos(modelo, pipe):
    filas = []
    for nombre, comp in pipe.components.items():
        if isinstance(comp, torch.nn.Module):
            gb = sum(p.numel() * p.element_size() for p in comp.parameters()) / 1e9
            modo = "Fijo en GPU" if cargados[modelo]["en_gpu"] else "En RAM, pasa a GPU al usarse"
            filas.append([modelo.split(" (")[0], nombre, f"{gb:.1f} GB", modo])
    estado["modulos"] = filas


# ---------------------------------------------------------------- generación

def renderizar(t, numero, de):
    pipe = obtener_pipe(t["modelo"], t["imagen"] is not None)
    ancho, alto = TAMANOS[t["modelo"]][t["tamano"]]
    total = t["pasos"] if t["modelo"] == WAN else len(DISTILLED_SIGMA_VALUES)
    etiqueta = f"Video {numero} de {de}"
    inicio = time.time()
    poner(etiqueta, 2, "Leyendo la descripción")

    def avance(p, paso, _t, datos):
        hechos = paso + 1
        resto = (time.time() - inicio) / hechos * (total - hechos)
        detalle = f"Paso {hechos} de {total} · faltan ~{int(resto)} s"
        if hechos == total:
            detalle = "Decodificando los cuadros"
        poner(etiqueta, 5 + 85 * hechos / total, detalle)
        if estado["cancelar"]:
            p._interrupt = True
        return datos

    args = dict(
        prompt=t["texto"],
        width=ancho,
        height=alto,
        num_frames=t["segundos"] * FPS + 1,  # múltiplo de 8, más 1
        num_inference_steps=total,
        generator=torch.Generator("cpu").manual_seed(t["semilla"]),
        output_type="np",
        return_dict=False,
        callback_on_step_end=avance,
    )
    if t["imagen"] is not None:
        args["image"] = ImageOps.fit(t["imagen"].convert("RGB"), (ancho, alto))

    ruta = os.path.join(CARPETA, f"video_{time.strftime('%Y%m%d_%H%M%S')}_{t['id']}_{t['semilla']}.mp4")
    if t["modelo"] == WAN:
        video = pipe(**args, negative_prompt=WAN_NEGATIVO, guidance_scale=5.0)[0]
        audio = None
    else:
        video, audio = pipe(
            **args,
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            frame_rate=float(FPS),
            sigmas=DISTILLED_SIGMA_VALUES,
            # El modelo destilado va sin guías extra
            guidance_scale=1.0,
            stg_scale=0.0,
            modality_scale=1.0,
            guidance_rescale=0.0,
            audio_guidance_scale=1.0,
            audio_stg_scale=0.0,
            audio_modality_scale=1.0,
            audio_guidance_rescale=0.0,
        )
    if estado["cancelar"]:
        return None

    poner(etiqueta, 95, "Guardando el MP4")
    if audio is None:
        encode_video(video[0], fps=FPS, output_path=ruta)
    else:
        encode_video(
            video[0],
            fps=FPS,
            output_path=ruta,
            audio=audio[0].float().cpu(),
            audio_sample_rate=pipe.vocoder.config.output_sampling_rate,
        )
    return ruta


def siguiente():
    with candado:
        for t in trabajos:
            if t["estado"] == "En cola":
                t["estado"] = "Generando"
                return t
        hay_trabajo.clear()
    return None


def procesar(t):
    estado["cancelar"] = False
    with candado:
        pedidos = [x for x in trabajos if x["tipo"] == "video" and x["estado"] != "Cancelado"]
        de = len(pedidos)
        numero = sum(1 for x in pedidos if x["estado"] != "En cola")
    inicio = time.time()
    try:
        if t["tipo"] == "cargar":
            obtener_pipe(t["modelo"], False)
            t["estado"] = "Listo"
        else:
            ruta = renderizar(t, numero, de)
            t["ruta"] = ruta
            t["estado"] = "Listo" if ruta else "Cancelado"
        poner("Listo", 100, "Terminado")
    except torch.cuda.OutOfMemoryError:
        liberar()
        if not config["ahorro"]:
            config["ahorro"] = True
            t["estado"] = "En cola"  # se reintenta una vez gastando menos memoria
            poner("Reintentando en modo ahorro", 0, "Faltó memoria de GPU")
        else:
            t["estado"] = "Error"
            t["nota"] = "Sin memoria: usa menos segundos o un tamaño rápido"
            poner("Error", 0, t["nota"])
    except Exception as e:
        traceback.print_exc()
        liberar()
        t["estado"] = "Error"
        t["nota"] = f"{type(e).__name__}: {e}"[:200]
        poner("Error", 0, t["nota"])
    t["tiempo"] = f"{int(time.time() - inicio)} s"
    estado["version"] += 1
    torch.cuda.empty_cache()


def trabajador():
    while True:
        hay_trabajo.wait()
        t = siguiente()
        if t:
            procesar(t)


# ---------------------------------------------------------------- acciones de la web

def nuevo(tipo, modelo, **datos):
    t = dict(id=len(trabajos) + 1, tipo=tipo, modelo=modelo, estado="En cola", ruta=None, nota="", tiempo="")
    t.update(datos)
    trabajos.append(t)
    return t


def agregar(modelo, textos, imagen, tamano, segundos, pasos, semilla, copias):
    lineas = [x.strip() for x in (textos or "").splitlines() if x.strip()]
    if not lineas:
        raise gr.Error("Escribe al menos una descripción.")
    semilla = int(semilla) if semilla is not None else -1
    with candado:
        for texto in lineas:
            for i in range(int(copias)):
                s = semilla + i if semilla >= 0 else random.randint(0, 2**31 - 1)
                nuevo("video", modelo, texto=texto, imagen=imagen, tamano=tamano,
                      segundos=int(segundos), pasos=int(pasos), semilla=s)
        hay_trabajo.set()
    gr.Info(f"{len(lineas) * int(copias)} video(s) añadidos a la cola")


def precargar(modelo):
    with candado:
        nuevo("cargar", modelo, texto="(cargar modelo)")
        hay_trabajo.set()


def recargar(modelo):
    if any(t["estado"] == "Generando" for t in trabajos):
        raise gr.Error("Espera a que termine o detén la generación actual.")
    liberar()
    precargar(modelo)


def cancelar_pendientes():
    with candado:
        for t in trabajos:
            if t["estado"] == "En cola":
                t["estado"] = "Cancelado"
    estado["version"] += 1


def detener_actual():
    estado["cancelar"] = True
    gr.Info("Se detendrá al terminar el paso actual")


# ---------------------------------------------------------------- panel

def barra(nombre, pct, texto):
    pct = max(0, min(100, pct))
    return (
        f"<div class='med'><div class='fila'><b>{nombre}</b><span>{html.escape(texto)}</span></div>"
        f"<div class='riel'><div style='width:{pct:.0f}%'></div></div></div>"
    )


def monitor():
    try:
        salida = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
        ).stdout.splitlines()[0]
        uso, usado, total, temp = [float(x) for x in salida.split(",")]
    except Exception:
        uso, usado, total, temp = 0, 0, 1, 0
    ram = psutil.virtual_memory()
    disco = shutil.disk_usage("/")
    return (
        "<div class='medidores'>"
        + barra("GPU", uso, f"{uso:.0f}% · {temp:.0f} °C")
        + barra("Memoria GPU", 100 * usado / total, f"{usado / 1024:.1f} / {total / 1024:.0f} GB")
        + barra("RAM", ram.percent, f"{(ram.total - ram.available) / 1e9:.1f} / {ram.total / 1e9:.0f} GB")
        + barra("Disco", 100 * disco.used / disco.total, f"{disco.used / 1e9:.0f} / {disco.total / 1e9:.0f} GB")
        + "</div>"
    )


def progreso():
    pendientes = sum(1 for t in trabajos if t["estado"] == "En cola")
    return (
        f"<div class='progreso'><div class='pct'>{estado['pct']}%</div><div class='info'>"
        f"<b>{html.escape(estado['fase'])}</b><br>{html.escape(estado['detalle'])}<br>"
        f"<small>{pendientes} en cola</small></div>"
        f"<div class='riel grande'><div style='width:{estado['pct']}%'></div></div></div>"
    )


def tabla():
    return [
        [t["id"], t["estado"], t["modelo"].split(" (")[0], t["texto"][:70], t["tiempo"], t["nota"]]
        for t in reversed(trabajos)
    ] or [["", "", "", "", "", ""]]


def videos():
    return [(t["ruta"], f"#{t['id']} {t['texto'][:60]}") for t in reversed(trabajos) if t["ruta"]]


def refrescar(visto):
    modulos = estado["modulos"] or [["", "Ningún modelo cargado", "", ""]]
    if visto == estado["version"]:
        galeria, ultimo = gr.skip(), gr.skip()
    else:
        lista = videos()
        galeria, ultimo = lista, (lista[0][0] if lista else None)
    return monitor(), progreso(), tabla(), modulos, galeria, ultimo, estado["version"]


def al_cambiar_modelo(modelo):
    opciones = list(TAMANOS[modelo])
    return gr.update(choices=opciones, value=opciones[0]), gr.update(visible=modelo == WAN)


CSS = """<style>
.cabecera{padding:18px 22px;border-radius:16px;background:linear-gradient(110deg,#4f46e5,#db2777);color:#fff}
.cabecera h1{color:#fff;margin:0;font-size:26px}
.medidores{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px}
.med,.progreso{border:1px solid rgba(128,128,128,.3);border-radius:12px;padding:10px 14px}
.fila{display:flex;justify-content:space-between;font-size:13px;margin-bottom:6px}
.riel{height:8px;border-radius:8px;background:rgba(128,128,128,.25);overflow:hidden}
.riel div{height:100%;background:linear-gradient(90deg,#4f46e5,#db2777);transition:width .6s}
.progreso{display:flex;flex-wrap:wrap;align-items:center;gap:16px}
.pct{font-size:40px;font-weight:800;min-width:105px}
.info{flex:1}
.riel.grande{height:14px;flex-basis:100%}
</style>"""

with gr.Blocks(title="Estudio de videos") as web:
    gr.HTML(CSS + "<div class='cabecera'><h1>🎬 Estudio de videos</h1>Texto o foto a video en tu GPU de Colab</div>")
    medidores = gr.HTML()
    estado_html = gr.HTML()
    visto = gr.State(-1)

    with gr.Tabs():
        with gr.Tab("Crear"):
            with gr.Row():
                with gr.Column():
                    modelo = gr.Radio([WAN, LTX], value=WAN, label="Modelo")
                    textos = gr.Textbox(
                        label="Descripciones (una por línea = un video cada una)", lines=5,
                        placeholder="A golden retriever running on the beach at sunset, cinematic",
                    )
                    imagen = gr.Image(type="pil", label="Imagen inicial (opcional)")
                    tamano = gr.Dropdown(list(TAMANOS[WAN]), value=next(iter(TAMANOS[WAN])), label="Formato")
                    segundos = gr.Slider(2, 8, value=5, step=1, label="Duración (segundos)")
                    pasos = gr.Slider(20, 50, value=30, step=1, label="Pasos (más = mejor y más lento)")
                    copias = gr.Slider(1, 10, value=1, step=1, label="Variaciones de cada descripción")
                    semilla = gr.Number(value=-1, precision=0, label="Semilla (-1 = aleatoria)")
                    boton = gr.Button("➕ Generar (añadir a la cola)", variant="primary")
                with gr.Column():
                    ultimo = gr.Video(label="Último video terminado", autoplay=True)
                    with gr.Row():
                        b_detener = gr.Button("⏹ Detener actual")
                        b_cancelar = gr.Button("🗑 Vaciar cola")
        with gr.Tab("Cola"):
            cola = gr.Dataframe(headers=["#", "Estado", "Modelo", "Descripción", "Tiempo", "Nota"], interactive=False)
        with gr.Tab("Galería"):
            galeria = gr.Gallery(label="Videos de esta sesión", columns=3, height="auto")
        with gr.Tab("Modelos"):
            modulos = gr.Dataframe(headers=["Modelo", "Módulo", "Tamaño", "Dónde está"], interactive=False)
            elegido = gr.Radio([WAN, LTX], value=WAN, label="Modelo")
            with gr.Row():
                b_cargar = gr.Button("⬇ Precargar")
                b_recargar = gr.Button("🔄 Vaciar memoria y recargar")

    modelo.change(al_cambiar_modelo, modelo, [tamano, pasos])
    boton.click(agregar, [modelo, textos, imagen, tamano, segundos, pasos, semilla, copias], None)
    b_detener.click(detener_actual, None, None)
    b_cancelar.click(cancelar_pendientes, None, None)
    b_cargar.click(precargar, elegido, None)
    b_recargar.click(recargar, elegido, None)

    salidas = [medidores, estado_html, cola, modulos, galeria, ultimo, visto]
    web.load(refrescar, visto, salidas, show_progress="hidden")
    gr.Timer(2).tick(refrescar, visto, salidas, show_progress="hidden")


if __name__ == "__main__":
    threading.Thread(target=trabajador, daemon=True).start()
    inicial = os.environ.get("PRECARGAR", "Wan")
    if inicial in ("Wan", "LTX"):
        precargar(WAN if inicial == "Wan" else LTX)

    acceso = None
    if os.environ.get("USAR_PASSWORD", "1") == "1":
        acceso = ("admin", secrets.token_urlsafe(6))
        print("\n" + "=" * 50)
        print(f"  Usuario: {acceso[0]}")
        print(f"  Contraseña: {acceso[1]}")
        print("=" * 50 + "\n", flush=True)
    web.queue().launch(share=True, auth=acceso, allowed_paths=[CARPETA], show_error=True)
