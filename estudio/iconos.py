"""Iconos de línea (dibujados aquí) que se pintan con el color del texto."""
from urllib.parse import quote

_TRAZOS = {
    "crear": "<path d='M12 5v14M5 12h14'/>",
    "serie": "<rect x='3' y='5' width='18' height='14' rx='2'/><path d='M3 9h18M8 5v4M16 5v4'/>",
    "personajes": "<circle cx='12' cy='8' r='4'/><path d='M4 21a8 8 0 0 1 16 0'/>",
    "episodios": "<rect x='3' y='4' width='18' height='16' rx='2'/><path d='m10 9 5 3-5 3z'/>",
    "sonido": "<path d='M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4'/>",
    "actividad": "<circle cx='12' cy='12' r='9'/><path d='M12 7v5l3 2'/>",
    "video": "<path d='m8 5 11 7-11 7z'/>",
    "guardar": "<path d='M5 4h11l3 3v13H5zM8 4v5h7V4M8 20v-6h8v6'/>",
    "borrar": "<path d='M4 7h16M10 7V4h4v3M6 7l1 13h10l1-13'/>",
    "repetir": "<path d='M20 12a8 8 0 1 1-2.3-5.6M20 4v5h-5'/>",
    "texto": "<path d='M5 6h14M5 12h14M5 18h9'/>",
    "detener": "<rect x='6' y='6' width='12' height='12' rx='2'/>",
}
# los botones de las pestañas llevan el id «t-nombre-button»
_PESTANAS = ("crear", "serie", "personajes", "episodios", "sonido", "actividad")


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
