from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
S = 1024

# Draw the same classic film-strip mark as logo.svg at high resolution.
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
sd = ImageDraw.Draw(shadow)
sd.rounded_rectangle((120, 218, 904, 842), radius=76, fill=(65, 32, 12, 95))
shadow = shadow.filter(ImageFilter.GaussianBlur(28))
img.alpha_composite(shadow)
d = ImageDraw.Draw(img)

def gradient(size, left, right, vertical=False):
    w, h = size
    layer = Image.new("RGBA", size)
    px = layer.load()
    span = max(1, (h if vertical else w) - 1)
    for y in range(h):
        for x in range(w):
            t = (y if vertical else x) / span
            px[x, y] = tuple(round(left[i] * (1-t) + right[i] * t) for i in range(4))
    return layer

# Warm ivory app tile.
tile = gradient((S, S), (255, 248, 228, 255), (239, 218, 178, 255), True)
tile_mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(tile_mask).rounded_rectangle((24, 24, 1000, 1000), radius=184, fill=255)
img.alpha_composite(Image.composite(tile, Image.new("RGBA", (S, S)), tile_mask))

# Film body.
film_box = (128, 208, 896, 816)
d = ImageDraw.Draw(img)
d.rounded_rectangle(film_box, radius=68, fill=(24, 15, 10, 255), outline=(76, 49, 31, 255), width=5)

# Amber image window.
window = gradient((608, 288), (250, 222, 168, 255), (204, 105, 45, 255))
window_mask = Image.new("L", window.size, 0)
ImageDraw.Draw(window_mask).rounded_rectangle((0, 0, 607, 287), radius=42, fill=255)
img.alpha_composite(Image.composite(window, Image.new("RGBA", window.size), window_mask), (208, 368))

# Soft orange light leak on the left edge of the film.
leak = gradient((130, 608), (244, 71, 24, 145), (244, 71, 24, 0))
leak_mask = Image.new("L", (130, 608), 0)
ImageDraw.Draw(leak_mask).rounded_rectangle((0, 0, 129, 607), radius=56, fill=255)
img.alpha_composite(Image.composite(leak, Image.new("RGBA", leak.size), leak_mask), (128, 208))

d = ImageDraw.Draw(img)
for x in (164, 300, 436, 572, 708, 844):
    d.rounded_rectangle((x-30, 244, x+30, 322), radius=18, fill=(255, 243, 211, 255))
    d.rounded_rectangle((x-30, 702, x+30, 780), radius=18, fill=(255, 243, 211, 255))
d.rounded_rectangle(film_box, radius=68, outline=(255, 230, 190, 150), width=4)

png = ASSETS / "SprocketFixer.png"
ico = ASSETS / "SprocketFixer.ico"
icns = ASSETS / "SprocketFixer.icns"
img.save(png)
img.save(ico, format="ICO", sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])
img.save(icns, format="ICNS")
print(f"Generated {png}, {ico}, and {icns}")
