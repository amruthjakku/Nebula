"""Embed the regenerated high-res diagrams into nebula.pptx.

Replaces the old low-res diagram images embedded in the deck with the PNGs
produced by docs/generate_diagrams.py, keeping each picture's position and
rescaling it (without distortion) to fit its original box.

Run with the project venv from the repo root:

    .venv\\Scripts\\python.exe docs\\embed_diagrams.py
"""

import os
import re
import struct
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PPTX = os.path.join(ROOT, "nebula.pptx")

# slide number -> regenerated diagram (None = leave the slide untouched)
MAP = {
    2: "docs/architecture/png/01-system-architecture.png",
    3: "docs/dfd/png/level-0-context.png",
    4: "docs/dfd/png/level-1-subsystems.png",
    5: "docs/dfd/png/level-2-detail.png",
    6: "docs/dfd/png/level-3-inference.png",
    7: "docs/uml/png/05-usecase.png",
    8: "docs/uml/png/01-class.png",
    9: "docs/uml/png/02-object.png",
    10: "docs/uml/png/06-sequence.png",
    11: "docs/uml/png/07-activity.png",
    12: "docs/uml/png/08-state-chart.png",
    13: "docs/uml/png/03-component.png",
    14: None,  # deck says "PACKAGE DIAGRAM"; no regenerated package figure yet
    15: "docs/uml/png/04-deployment.png",
}

PIC_RE = re.compile(r"<p:pic>.*?</p:pic>", re.S)
XFRM_RE = re.compile(
    r'<a:xfrm><a:off x="(-?\d+)" y="(-?\d+)"/><a:ext cx="(\d+)" '
    r'cy="(\d+)"/></a:xfrm>')
SRC_RECT_RE = re.compile(r"<a:srcRect[^/]*/>")


def png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG: %s" % path)
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def main():
    zin = zipfile.ZipFile(PPTX)
    names = zin.namelist()
    data = {n: zin.read(n) for n in names}
    zin.close()

    shutil.copyfile(PPTX, PPTX + ".bak")

    changed = []
    for slide, rel_path in sorted(MAP.items()):
        if rel_path is None:
            continue
        slide_name = "ppt/slides/slide%d.xml" % slide
        rels_name = "ppt/slides/_rels/slide%d.xml.rels" % slide
        slide_xml = data[slide_name].decode("utf-8")

        pic = PIC_RE.search(slide_xml)
        if not pic:
            print("slide %d: no picture, skipped" % slide)
            continue
        pic = pic.group(0)
        embed = re.search(r'<a:blip r:embed="([^"]+)"', pic).group(1)

        rels = data[rels_name].decode("utf-8")
        target = re.search(
            r'<Relationship Id="%s"[^>]*Target="([^"]+)"' % embed,
            rels).group(1)
        media_old = target.replace("../", "ppt/")

        img = os.path.join(ROOT, *rel_path.split("/"))
        w, h = png_size(img)
        ar = w / h

        xfrm = XFRM_RE.search(pic)
        ox, oy, ocx, ocy = (int(v) for v in xfrm.groups())
        ncx, ncy = ocx, round(ocx / ar)
        if ncy > ocy:
            ncy, ncx = ocy, round(ocy * ar)
        nox = ox + (ocx - ncx) // 2
        noy = oy + (ocy - ncy) // 2
        new_xfrm = ('<a:xfrm><a:off x="%d" y="%d"/>'
                    '<a:ext cx="%d" cy="%d"/></a:xfrm>'
                    % (nox, noy, ncx, ncy))

        new_pic = pic.replace(xfrm.group(0), new_xfrm)
        new_pic = SRC_RECT_RE.sub("", new_pic)
        data[slide_name] = slide_xml.replace(pic, new_pic).encode("utf-8")

        media_new = media_old
        if not media_old.lower().endswith(".png"):
            media_new = os.path.splitext(media_old)[0] + ".png"
            del data[media_old]
            data[rels_name] = rels.replace(
                target, target.rsplit(".", 1)[0] + ".png").encode("utf-8")
        data[media_new] = open(img, "rb").read()

        changed.append("slide %d: %s -> %s (%dx%d)" %
                       (slide, os.path.basename(media_old),
                        os.path.basename(media_new), w, h))

    order = [n for n in names if n in data]
    order += [n for n in data if n not in names]
    if "docProps/thumbnail.jpeg" in order:
        pass
    tmp = PPTX + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for n in order:
            zout.writestr(n, data[n])
    os.replace(tmp, PPTX)

    print("updated %d slides (backup at nebula.pptx.bak)" % len(changed))
    for line in changed:
        print("  " + line)


if __name__ == "__main__":
    main()
