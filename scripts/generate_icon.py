from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
SOURCE = ASSETS / "SprocketFixer-Icon.jpg"
ICO = ASSETS / "SprocketFixer.ico"
ICNS = ASSETS / "SprocketFixer.icns"

if not SOURCE.exists():
    raise FileNotFoundError(f"App icon artwork not found: {SOURCE}")

with Image.open(SOURCE) as source:
    image = source.convert("RGBA")
    if image.width != image.height:
        side = min(image.size)
        left = (image.width - side) // 2
        top = (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side))
    image = image.resize((1024, 1024), Image.Resampling.LANCZOS)

image.save(ICO, format="ICO", sizes=[
    (256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)
])
image.save(ICNS, format="ICNS")
print(f"Generated {ICO} and {ICNS} from {SOURCE}")
