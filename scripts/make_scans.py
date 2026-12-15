"""Turn the clean synthetic PDFs into realistic scans and photos, to test document reading.

  uv run python scripts/make_scans.py C20 out_folder     # writes files you can upload in the UI

The result has no text layer: grey, slightly rotated, blurred, noisy, JPEG-compressed.
Hospital bills become .jpg "photos"; everything else stays a (now image-only) PDF.
"""

from __future__ import annotations

import io
import sys
import zlib
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageEnhance, ImageFilter

CLAIMS = Path(__file__).resolve().parents[1] / "data" / "claims"


def degrade(page: Image.Image, seed: int) -> Image.Image:
    angle = 0.6 + (seed % 10) / 10  # 0.6 to 1.5 degrees, different per file but repeatable
    img = page.convert("L").rotate(angle if seed % 2 else -angle, expand=True, fillcolor=235)
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    img = ImageEnhance.Contrast(img).enhance(0.75)
    return Image.blend(img, Image.effect_noise(img.size, 40), 0.15)


def scan_file(path: Path) -> tuple[str, bytes]:
    """(filename, bytes). Names are neutral so classification can't rely on them."""
    seed = zlib.crc32(f"{path.parent}/{path.name}".replace("\\", "/").split("claims/")[-1].encode())
    doc = pdfium.PdfDocument(path)
    pages = [degrade(p.render(scale=130 / 72).to_pil(), seed) for p in doc]
    doc.close()
    out = io.BytesIO()
    if path.stem == "hospital_bill" and len(pages) == 1:
        pages[0].save(out, "JPEG", quality=55)
        return f"photo_{seed % 10000}.jpg", out.getvalue()
    pages[0].save(out, "PDF", save_all=True, append_images=pages[1:], resolution=130, quality=55)
    return f"scan_{seed % 10000}.pdf", out.getvalue()


if __name__ == "__main__":
    case, dest = sys.argv[1], Path(sys.argv[2])
    for f in sorted((CLAIMS / case).rglob("*.pdf")):
        folder = dest / f.parent.relative_to(CLAIMS / case)
        folder.mkdir(parents=True, exist_ok=True)
        name, data = scan_file(f)
        (folder / name).write_bytes(data)
        print(f"{f.name} -> {folder / name} ({len(data) // 1024} KB)")
