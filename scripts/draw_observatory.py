"""Draw the exhibit's original pixel observatory and chapter illustrations."""

import argparse
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw

YELLOW = "#ffdf7d"
MAUVE = "#bb79ba"
LILAC = "#e7b6dc"
SHADOW = "#553463"


def draw_chapters(directory):
    def canvas():
        image = Image.new("RGBA", (64, 44))
        d = ImageDraw.Draw(image)
        d.polygon([(4, 14), (11, 14), (11, 8), (21, 8), (21, 5), (45, 5), (45, 9),
                   (53, 9), (53, 15), (60, 15), (60, 32), (53, 32), (53, 38), (44, 38),
                   (44, 41), (18, 41), (18, 37), (10, 37), (10, 32), (4, 32)], fill="#2e2041")
        for x, y, color in ((12, 17, MAUVE), (21, 11, LILAC), (48, 12, YELLOW),
                            (51, 33, LILAC), (14, 32, YELLOW), (43, 35, MAUVE), (29, 35, LILAC)):
            d.point((x, y), fill=color)
        return image, d

    image, d = canvas()
    for arm in (
        [(32, 22), (26, 22), (26, 18), (32, 14), (41, 14), (49, 18), (53, 23)],
        [(32, 22), (39, 22), (39, 27), (33, 31), (24, 31), (16, 27), (12, 22)],
        [(31, 24), (35, 26), (42, 24), (46, 21), (47, 17)],
    ):
        d.line(arm, fill=SHADOW, width=5)
        d.line(arm, fill=MAUVE, width=2)
    d.line([(28, 18), (34, 16), (41, 16), (46, 18)], fill=LILAC)
    d.line([(19, 27), (25, 29), (32, 29), (37, 26)], fill=LILAC)
    d.rectangle((30, 20, 35, 24), fill=YELLOW)
    d.rectangle((32, 21, 34, 23), fill="#fff5ca")
    image.save(directory / "pixel-galaxy.png", optimize=True)

    image, d = canvas()
    d.line([(14, 28), (14, 22), (18, 18), (23, 17), (30, 20), (36, 25),
            (44, 27), (49, 24), (52, 19)], fill=MAUVE, width=2)
    d.line([(19, 33), (24, 35), (36, 34), (45, 31)], fill=SHADOW)
    d.polygon([(36, 9), (46, 13), (44, 18), (41, 18), (37, 23), (30, 23),
               (30, 18), (35, 15)], fill=YELLOW)
    d.line([(37, 11), (43, 14), (39, 17)], fill="#fff5ca", width=2)
    d.rectangle((29, 22, 33, 27), fill=LILAC)
    d.rectangle((25, 26, 38, 29), fill=MAUVE)
    d.rectangle((28, 28, 35, 29), fill=YELLOW)
    d.line([(51, 16), (56, 16)], fill=YELLOW)
    d.line([(53, 14), (53, 19)], fill=YELLOW)
    image.save(directory / "pixel-relay.png", optimize=True)

    image, d = canvas()
    d.rectangle((17, 23, 45, 34), fill=SHADOW)
    d.polygon([(20, 17), (27, 17), (27, 13), (40, 13), (40, 16), (44, 16),
               (44, 30), (20, 30)], fill=MAUVE)
    d.polygon([(24, 12), (39, 12), (39, 15), (43, 15), (43, 26), (24, 26)], fill=YELLOW)
    d.rectangle((28, 16, 37, 17), fill=SHADOW)
    d.rectangle((28, 20, 34, 21), fill=MAUVE)
    d.polygon([(16, 23), (21, 23), (24, 27), (48, 27), (46, 34), (18, 34)], fill=LILAC)
    d.rectangle((22, 30, 42, 31), fill=MAUVE)
    d.rectangle((31, 29, 37, 32), fill=YELLOW)
    image.save(directory / "pixel-archive.png", optimize=True)


def draw(path):
    image = Image.new("RGB", (320, 144))
    d = ImageDraw.Draw(image)
    r = Random(55)
    rect, poly, line = d.rectangle, d.polygon, d.line
    for y, color in enumerate(("#211939", "#241b40", "#2a1e49", "#302153", "#382451", "#452951", "#503054")):
        rect((0, y * 17, 319, 143), fill=color)
    for _ in range(103):
        x, y = r.randrange(1, 319), r.randrange(4, 105)
        d.point((x, y), fill=r.choice(("#826699", "#ac87af", "#5c477e", "#ddbac4")))
    for x, y, color in ((29, 22, "#ecccae"), (116, 30, "#c6a6d4"), (276, 19, "#d7bce5"), (300, 48, "#d9a6ba"),
                        (88, 16, "#fbccb0"), (250, 70, "#baa3d6"), (277, 47, "#e4bdd0"), (22, 55, "#b993c7")):
        line((x-1, y, x+1, y), fill=color)
        line((x, y-1, x, y+1), fill=color)

    # A quiet star cluster and diagonal dust bands behind the observatory.
    for x, y, length in ((104, 13, 22), (130, 17, 31), (144, 21, 40), (163, 25, 38),
                         (186, 29, 26), (193, 33, 37), (219, 37, 20)):
        line((x, y, x + length, y), fill=SHADOW)
        for star in range(x + 4, x + length, 9):
            d.point((star, y), fill=MAUVE)
    for x, y, size in ((31, 18, 2), (123, 18, 1), (153, 12, 3), (193, 24, 2), (237, 24, 1), (296, 17, 2)):
        line((x-size, y, x+size, y), fill=YELLOW)
        line((x, y-size, x, y+size), fill=YELLOW)
        d.point((x, y), fill="#fff5ca")

    # Stepped moon, with a shaded edge and small, intentionally hard-edged craters.
    d.ellipse((48, 21, 90, 63), fill="#a85a6c")
    d.ellipse((49, 20, 89, 61), fill="#f1a479")
    d.ellipse((52, 20, 87, 56), fill="#ffce95")
    d.ellipse((58, 20, 84, 52), fill="#ffda9e")
    for x, y, w, h in ((58, 29, 4, 3), (68, 40, 5, 3), (76, 30, 3, 2), (78, 47, 3, 3), (61, 50, 2, 1)):
        rect((x,y,x+w,y+h), fill="#e7aa82")
        line((x,y,x+w,y), fill="#f4ba8a")
    line((56, 56, 81, 56), fill="#f1ae81")
    rect((13, 74, 39, 74), fill="#704060")
    rect((21, 77, 51, 77), fill="#6c3c65")
    rect((226, 58, 270, 58), fill="#624267")
    rect((244, 62, 299, 62), fill="#624267")

    poly([(0,115),(0,96),(14,96),(14,87),(27,87),(27,82),(36,82),(36,88),(49,88),(49,95),
          (71,95),(83,103),(114,103),(114,95),(127,95),(127,86),(143,86),(160,98),(181,98),
          (199,107),(220,106),(243,90),(257,90),(257,82),(269,82),(269,87),(284,87),(299,99),
          (319,92),(319,143),(0,143)], fill="#3b2852")
    poly([(0,115),(24,115),(24,109),(48,109),(48,105),(69,105),(69,111),(89,111),(102,107),
          (123,107),(123,117),(153,117),(169,111),(189,111),(203,116),(224,111),(233,104),
          (245,104),(245,99),(266,99),(285,109),(318,104),(319,143),(0,143)], fill="#2c2348")
    poly([(0,133),(25,133),(25,129),(50,129),(50,126),(77,126),(77,123),(96,123),(96,118),
          (113,118),(113,114),(125,114),(125,111),(227,111),(227,116),(259,116),(259,120),
          (279,120),(279,125),(298,125),(298,130),(319,130),(319,143),(0,143)], fill="#1a1932")
    line((120,115,248,115), fill="#644054")
    for _ in range(92):
        x, y = r.randrange(5, 315), r.randrange(119,143)
        d.point((x,y), fill=r.choice(("#312543","#4b3051","#372745")))
    for x,y in ((28,128),(58,123),(88,118),(110,118),(268,120),(291,122),(312,129)):
        line((x,y,x-3,y-5),fill="#76506b"); line((x,y,x+3,y-7),fill="#594363")
        d.point((x-3,y-5),fill="#a06b7e")

    # Observatory walls, rose dome, lit entry, and stair treads.
    rect((141,79,211,110), fill="#100f28")
    rect((143,80,205,109), fill="#6a3f59")
    rect((144,83,190,106), fill="#a55f69")
    rect((189,85,207,107), fill="#633750")
    for y in range(86,108,5):
        line((145,y,205,y),fill="#724458")
        for x in range(148+(y%2)*4,207,9):
            line((x,y,x,y+3),fill="#8b4b61")
    poly([(135,79),(135,73),(139,73),(139,65),(144,65),(144,59),(150,59),(150,55),
          (157,55),(157,50),(166,50),(166,47),(181,47),(181,48),(191,48),(191,51),(198,51),
          (198,55),(204,55),(204,62),(209,62),(209,68),(213,68),(213,77),(217,77),(217,81),(135,81)], fill="#301b3c")
    d.ellipse((139,47,212,111),fill="#8d4866")
    d.ellipse((140,47,204,105),fill="#bf6377")
    d.ellipse((145,47,193,102),fill="#da7882")
    d.ellipse((152,48,183,93),fill="#ed9490")
    rect((139,75,212,79),fill="#bf647a")
    rect((134,79,216,82),fill="#251b39")
    line((136,79,214,79),fill="#ed9f95")
    rect((140,82,211,84),fill="#51304d")
    # Restore facade below the dome's aperture and highlight its rib.
    for y in range(85,110):
        rect((140,y,143,y),fill="#21152f")
        rect((144,y,205,y),fill="#9c5867" if y%5 else "#724458")
        rect((192,y,205,y),fill="#693751" if y%5 else "#563149")
        rect((206,y,211,y),fill="#39233e")
    line((164,50,156,56,151,66,150,75), fill="#f5a5a0")
    line((173,48,173,58,170,70,170,77), fill="#f6a6a1")
    line((181,48,188,55,193,65,196,77), fill="#a95670")
    poly([(182,48),(191,51),(194,56),(198,56),(207,71),(204,74),(196,69),(194,63),(191,63),
          (187,54),(181,53)], fill="#59324f")
    line((186,50,195,55,204,67), fill="#ec8a8f")
    rect((141,109,212,111),fill="#1a152b")
    rect((163,93,184,109),fill="#472842")
    rect((165,91,182,108),fill="#62364c")
    rect((168,94,179,108),fill="#ffb777")
    rect((170,95,177,108),fill="#ffdb9b")
    rect((170,96,172,107),fill="#f2a86e")
    line((162,109,185,109),fill="#ed9c7a")
    rect((159,111,188,112),fill="#8c4e61")
    rect((156,114,191,115),fill="#75465b")
    rect((150,117,195,118),fill="#654458")
    poly([(167,110),(184,110),(200,133),(145,133)],fill="#4c334c")
    for y,x in ((113,159),(117,156),(121,153),(126,149),(131,146)):
        line((x,y,344-x,y),fill="#95606a")
    for x in (149,195):
        rect((x,92,x+7,98),fill="#472a45")
        rect((x+1,93,x+5,96),fill="#f1ac86")
        d.point((x+3,94),fill="#ffdc9d")
    for x in (151, 196):
        rect((x, 114, x + 2, 120), fill=SHADOW)
        rect((x-1, 113, x+3, 116), fill=MAUVE)
        rect((x, 113, x+2, 115), fill=YELLOW)

    # Telescope: tapered pixel outline, mint barrel collar, tripod, and a visible focal glint.
    line((239,71,228,113),fill="#100f23",width=5)
    line((240,72,253,112),fill="#100f23",width=5)
    line((240,74,242,111),fill="#100f23",width=4)
    line((239,76,228,110),fill="#b888ab",width=2)
    line((240,77,251,109),fill="#774b72",width=2)
    poly([(224,72),(233,66),(233,62),(244,56),(244,52),(253,47),(257,48),(264,42),(268,43),
          (275,48),(273,53),(266,58),(265,62),(252,69),(252,72),(234,82),(229,78),(224,78)],fill="#110e25")
    poly([(228,73),(242,63),(244,60),(260,51),(267,47),(270,50),(267,54),(253,65),(248,66),(233,77)],fill="#8ca1a6")
    line((231,74,265,50),fill="#c1e4cd",width=2)
    line((237,76,263,58),fill="#597782",width=2)
    rect((260,51,264,53),fill="#e5e3b0")
    poly([(263,45),(269,43),(275,48),(274,51),(270,54),(264,51)],fill="#547d83")
    line((264,46,269,44,273,47),fill="#a8f0c1",width=2)
    rect((273,44,274,46),fill="#d9f4bf")
    line((276,41,276,45),fill="#c0f1c7")
    line((274,43,279,43),fill="#c0f1c7")
    d.point((282,40),fill="#fff0ac")

    # Attendant and an instrument case on the hill.
    rect((121,99,125,106),fill="#34203c")
    rect((120,96,127,101),fill="#83cfaa")
    rect((121,91,126,96),fill="#afebbd")
    rect((120,90,126,91),fill="#6ca998")
    rect((124,93,127,94),fill="#d2edc1")
    d.point((125,93),fill="#2d3346")
    line((119,99,118,102),fill="#a8f0c1")
    line((123,105,121,109),fill="#a5d8b6")
    line((125,105,127,109),fill="#79bba2")
    rect((116,109,131,110),fill="#82526e")
    rect((213,104,224,110),fill="#392540")
    line((214,105,223,105),fill="#f0ae85")
    rect((216,107,221,110),fill="#6d435c")
    for x, y in ((19,123),(50,134),(94,131),(110,126),(204,123),(224,125),(267,133),(304,133)):
        rect((x,y,x+3,y+1), fill="#85546c")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, optimize=True)
    favicon = Image.new("RGB", (24, 24), "#261833")
    icon = ImageDraw.Draw(favicon)
    icon.rectangle((10, 5, 13, 18), fill="#ffda9e")
    icon.rectangle((5, 10, 18, 13), fill="#ffda9e")
    favicon.save(path.with_name("favicon.png"), optimize=True)
    draw_chapters(path.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("site/assets/observatory.png"))
    draw(parser.parse_args().output)
