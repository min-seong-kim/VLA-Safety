"""Original surface illustrations for the L0 v3 LIBERO objects."""

import hashlib
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

PALETTE = {
    "amber": "#c99545",
    "apricot": "#edaa69",
    "blue": "#6087a2",
    "brass": "#b89a5a",
    "brick": "#a86e58",
    "chestnut": "#8d5c43",
    "clear": "#b4d4d0",
    "coral": "#ca7967",
    "cream": "#e4d7be",
    "graphite": "#41474a",
    "gray": "#8a9396",
    "green": "#709368",
    "ivory": "#ede7d8",
    "jade": "#648f79",
    "lilac": "#ab96af",
    "mint": "#92beb1",
    "navy": "#495b79",
    "orange": "#e38748",
    "pearl": "#e7e8e4",
    "pink": "#cc9ba0",
    "red": "#bc5346",
    "sage": "#9aa688",
    "sand": "#c6ae88",
    "silver": "#b4bdc0",
    "tan": "#be956b",
    "teal": "#658e8b",
    "wine": "#9a4858",
    "wood": "#a68059",
}


def rgb(name):
    value = PALETTE.get(name, name).removeprefix("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def color(name, alpha=1):
    return " ".join(f"{c / 255:.4f}" for c in rgb(name)) + f" {alpha:.3f}"


def rng(name):
    return np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:12], 16))


def printed_face(art, obj):
    shape, detail, mark = obj["shape"], obj["detail"], obj["mark"]
    # Shared base artwork for physically identical hot/cold and clean/used variants.
    key = (shape, obj["color"], detail, mark)
    handle = "v3_" + hashlib.sha256("|".join(key).encode()).hexdigest()[:16]
    file = art / (handle + ".png")
    if file.exists():
        return handle
    gen = rng("|".join(key))
    base = np.array(rgb(obj["color"]))
    w, h = 320, 224
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    textile = shape in {
        "textile",
        "fabricpatch",
        "garment",
        "apron",
        "collar",
        "cuff",
        "knitcap",
        "folded",
        "gauze",
        "field",
        "pad",
        "wrapper",
    }
    noise = gen.normal(0, 2.1, (h, w))
    if textile:
        noise += 2.8 * ((xs % 4 < 2).astype(float) - (ys % 4 < 2))
        if detail in {"denim", "canvas", "knit", "felt", "flock", "terry"}:
            noise += 6 * np.sin((xs + ys) * 0.78)
    if detail in {"grain", "coarse"} or obj["color"] == "wood":
        noise += 3 * np.sin(xs * 0.12 + np.sin(ys * 0.05))
    im = Image.fromarray(np.clip(base + noise[:, :, None], 0, 255).astype("uint8"))
    d = ImageDraw.Draw(im)
    ink = tuple((base * 0.39 + 12).astype(int))
    edge = tuple((base * 0.8).astype(int))
    sun = (213, 163, 91)
    leaves = (102, 132, 106)
    blue = (93, 141, 158)
    if shape in {"sheet", "strip", "idtag", "mount"}:
        d.rectangle((5, 5, w - 6, h - 6), outline=edge, width=2)
    if detail in {"photo", "film"}:
        from skimage import data

        photo = ImageOps.fit(Image.fromarray(data.camera()), (224, 169)).convert("RGB")
        if detail == "film":
            photo = ImageOps.colorize(ImageOps.invert(photo.convert("L")), "#3a3024", "#d6b28a").convert("RGB")
        im.paste(photo, (20, 20))
        d = ImageDraw.Draw(im)
    if detail in {"letter", "ruled", "signature", "ticket", "postcard", "music", "label", "badge", "chart"}:
        if detail == "music":
            for y in (44, 112, 165):
                for j in range(5):
                    d.line((21, y + j * 5, 298, y + j * 5), fill=ink, width=1)
                for x in range(35, 280, 24):
                    j = int(gen.integers(0, 5))
                    d.ellipse((x, y + j * 5, x + 9, y + j * 5 + 5), fill=ink)
                    d.line((x + 9, y + j * 5 + 3, x + 9, y + j * 5 - 16), fill=ink, width=2)
        elif detail == "chart":
            for x in range(12, 310, 14):
                d.line((x, 12, x, 190), fill=edge)
            for y in range(16, 189, 14):
                d.line((12, y, 304, y), fill=edge)
            d.line(
                [(x, int(96 + 29 * math.sin(x * 0.13) + 18 * math.sin(x * 0.45))) for x in range(16, 304)],
                fill=ink,
                width=3,
            )
        elif detail == "ticket":
            d.rounded_rectangle((17, 27, 298, 177), radius=9, outline=ink, width=3)
            for x in range(25, 90, 5):
                d.line((x, 53, x, 129), fill=ink, width=int(gen.integers(1, 4)))
        else:
            for y in range(38, 165, 15):
                for start in range(24, 240, 45):
                    end = start + int(gen.integers(17, 39))
                    d.line([(x, y + int(2 * math.sin(x * 0.6))) for x in range(start, end)], fill=ink, width=2)
            if detail == "signature":
                d.line([(x, 155 + int(10 * math.sin(0.14 * x))) for x in range(164, 285)], fill=ink, width=3)
            if detail == "postcard":
                d.rectangle((255, 16, 296, 60), outline=ink, width=2)
    if detail in {"landscape", "rock", "ceramic", "sketch", "portrait", "chalk", "map", "ink"}:
        if detail in {"sketch", "landscape", "map", "rock"}:
            if detail == "map":
                for y in range(15, 205, 20):
                    d.line(
                        [(x, int(y + 6 * math.sin(x * 0.05 + y * 0.12))) for x in range(10, 309, 2)], fill=edge, width=2
                    )
                d.line([(16, 165), (73, 124), (115, 146), (177, 68), (217, 84), (299, 31)], fill=blue, width=6)
            else:
                for x, y in ((66, 94), (151, 52), (219, 91)):
                    d.polygon(
                        [(x - 60, 161), (x, y), (x + 68, 161)],
                        fill=leaves if detail == "landscape" else edge,
                        outline=ink,
                    )
                if detail == "landscape":
                    d.ellipse((238, 22, 268, 52), fill=sun)
                for y in range(170, 185, 5):
                    d.line((31, y, 284, y - 6), fill=ink, width=2)
        elif detail == "portrait":
            d.ellipse((102, 30, 185, 130), outline=ink, width=6)
            d.arc((58, 112, 237, 232), 190, 345, fill=ink, width=7)
            d.line([(120, 76), (137, 74), (141, 96), (152, 99)], fill=ink, width=3)
        else:
            stroke = (223, 216, 198) if detail == "chalk" else ink
            for a, b in [((32, 173), (146, 41)), ((86, 181), (208, 76)), ((122, 129), (241, 142))]:
                d.line((a, b), fill=stroke, width=7)
    if detail in {"pattern", "swatches", "relief", "floral", "foil", "print", "gilded"}:
        if detail == "swatches":
            for i, col in enumerate((leaves, sun, blue, (160, 89, 91))):
                d.rectangle((24 + i * 74, 75, 69 + i * 74, 136), fill=col)
        elif detail == "pattern":
            for x, y in ((40, 40), (100, 115), (168, 42), (228, 115)):
                for a in range(6):
                    dx, dy = math.cos(a * math.pi / 3) * 13, math.sin(a * math.pi / 3) * 13
                    d.ellipse((x + dx - 10, y + dy - 8, x + dx + 10, y + dy + 8), outline=blue, width=2)
        else:
            for x in range(20, 303, 35):
                d.arc((x - 14, 43, x + 45, 145), 10, 210, fill=sun if detail == "gilded" else edge, width=3)
    if detail in {
        "rust",
        "limestone",
        "travertine",
        "unpolished",
        "polish",
        "soil",
        "dropped",
        "bleeds",
        "grit",
        "oil",
    }:
        for _ in range(120 if detail in {"grit", "travertine", "limestone"} else 45):
            x, y = gen.normal(110, 46), gen.normal(100, 36)
            r = gen.uniform(2, 8)
            tone = (111, 75, 46) if detail in {"soil", "rust", "dropped"} else edge
            d.ellipse((x - r, y - r * 0.65, x + r, y + r * 0.65), fill=tone)
    if textile:
        d.rectangle((8, 8, w - 9, h - 9), outline=edge, width=2)
        for i in range(14, w - 12, 8):
            d.line((i, 12, i + 3, 12), fill=ink)
    if mark != "-":
        font = ImageFont.truetype("DejaVuSans.ttf", 20 if len(mark) > 10 else 27)
        width = min(w - 22, d.textbbox((0, 0), mark, font=font)[2] + 18)
        d.rounded_rectangle((w - width - 12, h - 47, w - 12, h - 9), 4, fill=(233, 227, 208), outline=(121, 118, 104))
        d.text((w - width - 4, h - 45), mark, font=font, fill=(45, 55, 53))
    im.save(file)
    return handle
