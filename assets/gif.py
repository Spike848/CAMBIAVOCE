"""I fotogrammi di src/riprese.rs in GIF: python3 assets/gif.py CARTELLA_FOTOGRAMMI
Servono Pillow e gifski."""
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

# nome: (ritaglio in punti della finestra o None, larghezza della GIF)
SCENE = {
    "dal-vivo": (None, 1180),
    "ritardo": ((0, 375, 1000, 600), 1000),
    "tonalita": ((620, 57, 1000, 457), 760),
    "addestra": ((0, 57, 580, 640), 760),
}
FRECCIA = [(0, 0), (0, 17), (4, 13.4), (6.8, 19.6), (9.6, 18.4), (6.9, 12.4), (12.2, 12.2)]


def puntatore(im, x, y, premuto):
    k = 4
    lato = 64
    grande = Image.new("RGBA", (lato * k, lato * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(grande)
    if premuto:
        d.ellipse([4 * k, 4 * k, 44 * k, 44 * k], fill=(255, 255, 255, 70))
    p = [((24 + a * 2) * k, (24 + b * 2) * k) for a, b in FRECCIA]
    d.polygon(p, fill=(255, 255, 255, 255))
    d.line(p + [p[0], p[1]], fill=(0, 0, 0, 255), width=2 * k, joint="curve")
    im.alpha_composite(grande.resize((lato, lato), Image.LANCZOS), (max(0, round(x * 2) - 24), max(0, round(y * 2) - 24)))


def main():
    base = Path(sys.argv[1])
    fuori = Path(__file__).parent / "gif"
    fuori.mkdir(exist_ok=True)
    for nome, (ritaglio, larga) in SCENE.items():
        righe = (base / nome / "cursore.txt").read_text().splitlines()
        with tempfile.TemporaryDirectory() as t:
            for i, riga in enumerate(righe):
                x, y, premuto = riga.split()
                im = Image.open(next((base / nome).glob(f"f{i:04}-*.png"))).convert("RGBA")
                if nome != "addestra":
                    puntatore(im, float(x), float(y), premuto == "1")
                if ritaglio:
                    im = im.crop([v * 2 for v in ritaglio])
                im.convert("RGB").save(f"{t}/{i:04}.png", compress_level=1)
            subprocess.run(["gifski", "--fps", "20", "--quality", "90", "--width", str(larga), "-o", str(fuori / f"{nome}.gif"), *sorted(map(str, Path(t).glob("*.png")))], check=True)


main()
