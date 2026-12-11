import os
import sys
from pathlib import Path
from . import __version__

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
LOGO_ART_PATH = ASSETS_DIR / "wooper_terminal_art.txt"

FALLBACK_ASCII = r"""
    \  /          \  /
   =\/============\/=
  ==/   O      O   \==
    \     \__/     /
     '------------'
       /        \
"""


def get_logo_art(color: bool = True) -> str:
    if color and LOGO_ART_PATH.exists():
        return LOGO_ART_PATH.read_text(encoding="utf-8")
    return FALLBACK_ASCII


def render_banner(subtitle: str = "Universal AI Inference Engine", extra_lines=None) -> str:
    """Render the Wooper ANSI terminal logo alongside clean metadata text."""
    # Enable ANSI virtual terminal sequences on Windows
    if os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.GetStdHandle(-11)
            mode = ctypes.c_ulong()
            if k32.GetConsoleMode(h, ctypes.byref(mode)):
                k32.SetConsoleMode(h, mode.value | 0x0004)
        except Exception:
            pass

    use_color = sys.stdout.isatty() or os.environ.get("WOOPER_FORCE_COLOR", "1") == "1"
    logo_lines = get_logo_art(color=use_color).splitlines()
    info = [
        "",
        f"\x1b[1;38;2;255;138;128mWOOPER\x1b[0m \x1b[1;37mv{__version__}\x1b[0m",
        f"\x1b[38;2;148;163;184m{subtitle}\x1b[0m",
        "\x1b[38;2;56;189;248mFormat:\x1b[0m  .woop (Ortho-BitTensor OBT-4 / OBT-8)",
        "\x1b[38;2;56;189;248mEngine:\x1b[0m  Native CUDA Tensor Cores + Tiered VRAM/RAM",
    ]
    if extra_lines:
        info.append("")
        info.extend(extra_lines)

    out = []
    start_row = max(0, (len(logo_lines) - len(info)) // 2)
    for i, line in enumerate(logo_lines):
        idx = i - start_row
        right = f"   {info[idx]}" if 0 <= idx < len(info) else ""
        out.append(f"{line}{right}")
    return "\n".join(out)
