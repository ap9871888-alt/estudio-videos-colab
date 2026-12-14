"""Iconos de línea (dibujados aquí) que se pintan con el color del texto."""
from urllib.parse import quote

_TRAZOS = {
    "crear": "<path d='M12 5v14M5 12h14'/>",
    "biblioteca": "<path d='M4 5v14M9 5v14M14 6l5 13'/>",
    "voces": "<rect x='9' y='3' width='6' height='11' rx='3'/><path d='M5 11a7 7 0 0 0 14 0M12 18v3'/>",
    "herramientas": "<path d='M4 7h10M18 7h2M4 17h2M10 17h10'/><circle cx='16' cy='7' r='2'/><circle cx='8' cy='17' r='2'/>",
    "ayuda": "<circle cx='12' cy='12' r='9'/><path d='M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.3-1 .8-1 1.7M12 17h.01'/>",
    "onda": "<path d='M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4'/>",
    "guardar": "<path d='M5 4h11l3 3v13H5zM8 4v5h7V4M8 20v-6h8v6'/>",
    "borrar": "<path d='M4 7h16M10 7V4h4v3M6 7l1 13h10l1-13M10 11v5M14 11v5'/>",
    "repetir": "<path d='M20 12a8 8 0 1 1-2.3-5.6M20 4v5h-5'/>",
    "deshacer": "<path d='M9 14 4 9l5-5M4 9h10a6 6 0 0 1 0 12h-3'/>",
    "estrella": "<path d='m12 3 2.8 5.7 6.2.9-4.5 4.4 1.1 6.2L12 17.3 6.4 20.2 7.5 14 3 9.6l6.2-.9z'/>",
    "texto": "<path d='M5 6h14M5 12h14M5 18h9'/>",
    "bajar": "<path d='M12 4v11M7 11l5 5 5-5M5 20h14'/>",
    "apagar": "<path d='M12 3v9M7 6a8 8 0 1 0 10 0'/>",
    "actor": "<circle cx='12' cy='8' r='4'/><path d='M4 21a8 8 0 0 1 16 0'/>",
    "entrenar": "<path d='M4 9v6M7 7v10M17 7v10M20 9v6M7 12h10'/>",
    "chispa": "<path d='M12 3l2 7 7 2-7 2-2 7-2-7-7-2 7-2z'/>",
}
# los botones de las pestañas llevan el id «t-nombre-button»
_PESTANAS = ("crear", "biblioteca", "voces", "actor", "entrenar", "herramientas", "ayuda")


def _svg(trazo):
    return ("url(\"data:image/svg+xml," + quote(
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' "
        f"stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>{trazo}</svg>") + "\")")


def _css():
    base = (".ic::before, button[role='tab'][id^='t-']::before { content: ''; display: inline-block; width: 1.05em; "
            "height: 1.05em; margin-right: .45em; vertical-align: -.17em; background: currentColor; flex: none; "
            "-webkit-mask: var(--icono) center / contain no-repeat; mask: var(--icono) center / contain no-repeat; }")
    reglas = [base]
    reglas += [f".ic-{nombre} {{ --icono: {_svg(trazo)}; }}" for nombre, trazo in _TRAZOS.items()]
    reglas += [f"#t-{nombre}-button {{ --icono: {_svg(_TRAZOS[nombre])}; }}" for nombre in _PESTANAS]
    return "\n" + "\n".join(reglas) + "\n"


CSS_ICONOS = _css()
