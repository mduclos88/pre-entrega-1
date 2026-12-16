"""Lee los prompts de la carpeta prompts/ (uno por archivo .txt)."""

from pathlib import Path

CARPETA = Path(__file__).resolve().parents[1] / "prompts"


def cargar_prompt(nombre: str) -> str:
    return (CARPETA / f"{nombre}.txt").read_text(encoding="utf-8").strip()
