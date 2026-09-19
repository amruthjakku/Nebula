"""Project Nebula — diagram generator (PPT-ready edition).

Large fonts, thick lines, 200 DPI PNGs for projection in slides.
Run with the project venv:

    .venv\\Scripts\\python.exe docs\\generate_diagrams.py

Outputs (15 PNGs + schema.sql):
    docs/uml/png/            01-class .. 09-collaboration
    docs/architecture/png/   01-system-architecture
    docs/dfd/png/            level-0 .. level-3
    docs/er/png/             01-er-diagram (+ schema.sql)
"""

import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")

NAVY = "#1f3a5f"
BLUE = "#2e74b5"
LIGHT = "#ddebf7"
GREEN = "#e2efda"
AMBER = "#fce4cc"
GREY = "#f2f2f2"
DARK = "#262626"

FS_TITLE = 20
FS = 11.0
FS_SMALL = 9.5
FS_TINY = 8.5
DPI = 200


# ---------------------------------------------------------------- helpers
def setup(w=20, h=12, ymax=100):
    fig, ax = plt.subplots(figsize=(w, h), dpi=DPI)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, ymax)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def title(ax, text):
    top = ax.get_ylim()[1]
    ax.text(50, top - 3.5, text, ha="center", va="center",
            fontsize=FS_TITLE, weight="bold", color=NAVY)


def save(fig, relpath):
    path = os.path.join(DOCS, relpath)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    size = os.path.getsize(path)
    print("wrote %s (%d bytes)" % (relpath, size))


def txt(ax, x, y, s, size=FS, bold=False, color=DARK, ha="center",
        va="center", italic=False, box=None):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size,
            weight="bold" if bold else "normal", color=color,
            style="italic" if italic else "normal",
            bbox=box)


def line(ax, x1, y1, x2, y2, color=DARK, ls="-", lw=1.7):
    ax.plot([x1, x2], [y1, y2], color=color, ls=ls, lw=lw,
            solid_capstyle="round", zorder=1)


def arrow(ax, x1, y1, x2, y2, color=DARK, ls="-", lw=1.7,
          label=None, lpos=0.5, loff=2.5, lsize=FS_TINY, fill=True):
    """Solid/dashed directed edge with triangular head + optional label."""
    ax.plot([x1, x2], [y1, y2], color=color, ls=ls, lw=lw,
            solid_capstyle="round", zorder=2)
    ang = math.atan2(y2 - y1, x2 - x1)
    hs = 2.8
    a1 = ang - 0.42
    a2 = ang + 0.42
    p1 = (x2, y2)
    p2 = (x2 - hs * math.cos(a1), y2 - hs * math.sin(a1))
    p3 = (x2 - hs * math.cos(a2), y2 - hs * math.sin(a2))
    ax.add_patch(Polygon([p1, p2, p3], closed=True,
                         fc=color if fill else "white",
                         ec=color, lw=1.2, zorder=3))
    if label:
        mx = x1 + (x2 - x1) * lpos
        my = y1 + (y2 - y1) * lpos + loff
        txt(ax, mx, my, label, size=lsize, box=dict(
            boxstyle="round,pad=0.25", fc="white", ec="none"))


def open_triangle(ax, x, y, ang, size=3.4, color=DARK):
    """Hollow triangular head (UML generalization), pointing along ang."""
    a1 = ang - 0.45
    a2 = ang + 0.45
    tip = (x, y)
    b = (x - size * math.cos(a1), y - size * math.sin(a1))
    c = (x - size * math.cos(a2), y - size * math.sin(a2))
    ax.add_patch(Polygon([tip, b, c], closed=True,
                         fc="white", ec=color, lw=1.6, zorder=3))


def gen_link(ax, x1, y1, x2, y2, color=DARK):
    """UML generalization: plain line + hollow triangle at parent end."""
    line(ax, x1, y1, x2, y2, color=color)
    open_triangle(ax, x2, y2, math.atan2(y2 - y1, x2 - x1), color=color)


def class_box(ax, x, y, w, name, attrs, methods=None, fill="white",
              stereo=None):
    """UML class box with name / attribute / method compartments."""
    methods = methods or []
    n_attr = len(attrs)
    n_meth = len(methods)
    row = 5.0
    head = 10.0
    h = head + n_attr * row + ((n_meth * row + 3.0) if n_meth else 1.5)
    top = y + h / 2
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h,
                           fc=fill, ec=DARK, lw=1.8, zorder=2))
    line(ax, x - w / 2, top - head, x + w / 2, top - head)
    if stereo:
        txt(ax, x, top - 3.2, stereo, size=FS_SMALL, color=BLUE)
        txt(ax, x, top - 6.8, name, bold=True, size=FS)
    else:
        txt(ax, x, top - head / 2, name, bold=True, size=FS)
    yy = top - head - 2.5
    for a in attrs:
        txt(ax, x - w / 2 + 1.5, yy, a, ha="left", size=FS_SMALL)
        yy -= row
    if n_meth:
        line(ax, x - w / 2, yy - 0.6, x + w / 2, yy - 0.6)
        yy -= 2.6
        for m in methods:
            txt(ax, x - w / 2 + 1.5, yy, m, ha="left",
                size=FS_SMALL)
            yy -= row
    return h


def actor(ax, x, y, label, scale=1.3):
    s = scale
    ax.add_patch(Circle((x, y + 5.2 * s), 1.7 * s, fc="white",
                        ec=DARK, lw=1.8, zorder=3))
    line(ax, x, y + 3.5 * s, x, y - 0.5 * s)                       # torso
    line(ax, x - 2.6 * s, y + 1.6 * s, x + 2.6 * s, y + 1.6 * s)  # arms
    line(ax, x, y - 0.5 * s, x - 2.2 * s, y - 4.0 * s)            # legs
    line(ax, x, y - 0.5 * s, x + 2.2 * s, y - 4.0 * s)
    txt(ax, x, y - 6.4 * s, label, size=FS, bold=True)


def oval(ax, x, y, w, h, label, fill=LIGHT):
    ax.add_patch(Ellipse((x, y), w, h, fc=fill, ec=BLUE, lw=1.8,
                         zorder=2))
    txt(ax, x, y, label, size=FS)


def cube(ax, x, y, w, h, depth=3.0, fill=GREY):
    """UML deployment node (3D box)."""
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=DARK, lw=1.8,
                           zorder=2))
    top = [(x, y + h), (x + depth, y + h + depth),
           (x + w + depth, y + h + depth), (x + w, y + h)]
    side = [(x + w, y), (x + w + depth, y + depth),
            (x + w + depth, y + h + depth), (x + w, y + h)]
    ax.add_patch(Polygon(top, closed=True, fc=fill, ec=DARK, lw=1.8,
                         zorder=1))
    ax.add_patch(Polygon(side, closed=True, fc="#e7e7e7", ec=DARK,
                         lw=1.8, zorder=1))


def dfd_process(ax, x, y, num, name):
    ax.add_patch(Circle((x, y), 8.5, fc="white", ec=DARK, lw=2.0,
                        zorder=2))
    line(ax, x - 7.2, y + 1.8, x + 7.2, y + 1.8)
    txt(ax, x, y + 4.8, num, bold=True, size=FS)
    parts = name.split("\n")
    if len(parts) == 1 and len(name) > 14:
        mid = name.find(" ", len(name) // 2 - 2)
        if mid > 0:
            parts = [name[:mid], name[mid + 1:]]
    for i, p in enumerate(parts[:2]):
        txt(ax, x, y - 2.0 - i * 3.4, p, size=FS_SMALL)


def dfd_entity(ax, x, y, w, h, name):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=GREY,
                           ec=DARK, lw=2.0, zorder=2))
    txt(ax, x, y, name, size=FS, bold=True)


def dfd_store(ax, x, y, w, code, name):
    ax.plot([x - w / 2, x + w / 2], [y + 2.4, y + 2.4], color=DARK,
            lw=1.9)
    ax.plot([x - w / 2, x + w / 2], [y - 2.4, y - 2.4], color=DARK,
            lw=1.9)
    line(ax, x - w / 2, y + 2.4, x - w / 2, y - 2.4)
    txt(ax, x - w / 2 + 1.0, y, code, ha="left", size=FS_SMALL,
        bold=True)
    txt(ax, x + 2.0, y, name, ha="left", size=FS_SMALL)


# ================================================================ 01 CLASS
def d01_class():
    fig, ax = setup(20, 14, 120)
    title(ax, "Nebula — UML Class Diagram (sklearn + rollback)")

    class_box(ax, 18, 94, 25, "PredictionRequest",
              ["features: float[4]", "model_version: str | None"],
              ["validate()"], fill=LIGHT)
    class_box(ax, 50, 94, 25, "PredictionResponse",
              ["label: str", "confidence: float", "model_version: str",
               "cache_hit: bool", "latency_ms: float"],
              [], fill=LIGHT)
    class_box(ax, 82, 94, 25, "PredictRouter",
              ["registry: ModelRegistry", "cache: CacheClient"],
              ["POST /predict()", "GET /models()",
               "POST /models/activate()"], fill=GREEN)

    class_box(ax, 18, 54, 27, "ModelLoader", ["artifact_path: str"],
              ["load()", "predict(X)"], stereo="<<abstract>>")
    class_box(ax, 50, 54, 27, "SklearnLoader",
              ["model: RandomForest"],
              ["load()", "predict(X)"], fill=AMBER)
    class_box(ax, 82, 54, 27, "ModelRegistry",
              ["versions: dict", "active: str"],
              ["list_versions()", "activate(v)", "get_active()"],
              fill=AMBER)

    class_box(ax, 26, 18, 27, "PredictionLogger",
              ["dsn: str"], ["log(row)", "history(version)"],
              fill=GREEN)
    class_box(ax, 56, 18, 27, "CacheClient",
              ["ttl_s: int = 3600"], ["get(k)", "set(k, v)"],
              fill=GREEN)
    class_box(ax, 88, 18, 18, "Metrics", ["hits/misses", "latency"],
              ["observe()"], fill=GREY)

    # --- relations (short local edges + one routed trunk, no crossings)
    line(ax, 30.5, 94, 37.5, 94)                       # produces
    txt(ax, 34, 96.8, "produces", size=FS_SMALL, italic=True)
    line(ax, 62.5, 94, 69.5, 94)                       # uses
    txt(ax, 66, 96.8, "uses", size=FS_SMALL, italic=True)
    gen_link(ax, 36.5, 54, 31.5, 54)                   # extends
    txt(ax, 34, 57, "extends", size=FS_SMALL, italic=True)
    arrow(ax, 63.5, 54, 68.5, 54, label="loads via", lpos=0.5)
    arrow(ax, 82, 74.9, 82, 73.2)                      # manages
    txt(ax, 85.5, 74, "manages", size=FS_SMALL, italic=True)
    # trunk: router left edge -> x=67 corridor -> y=36 bus
    line(ax, 69.5, 80, 67, 80)
    line(ax, 67, 80, 67, 36)
    line(ax, 67, 36, 26, 36)
    arrow(ax, 26, 36, 26, 32.2)                        # logs
    txt(ax, 23.0, 34.5, "logs", size=FS_SMALL, italic=True)
    arrow(ax, 56, 36, 56, 32.2)                        # caches
    txt(ax, 59.2, 34.5, "caches", size=FS_SMALL, italic=True)
    arrow(ax, 86, 34.9, 86, 30.4)                      # emits
    txt(ax, 89.2, 32.6, "emits", size=FS_SMALL, italic=True)
    save(fig, "uml/png/01-class.png")


# =============================================================== 02 OBJECT
def d02_object():
    fig, ax = setup()
    title(ax, "Nebula — UML Object Diagram (iris v2 active)")

    def obj(x, y, w, name, attrs, fill="white"):
        h = 8 + len(attrs) * 4.6
        top = y + h / 2
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=fill,
                               ec=DARK, lw=1.8, zorder=2))
        line(ax, x - w / 2, top - 8, x + w / 2, top - 8)
        txt(ax, x, top - 4, name, bold=True, size=FS)
        # underline (object names are underlined in UML)
        ax.plot([x - w / 2 + 2, x + w / 2 - 2], [top - 6.2, top - 6.2],
                color=DARK, lw=1.2)
        yy = top - 11
        for a in attrs:
            txt(ax, x - w / 2 + 1.5, yy, a, ha="left",
                size=FS_SMALL)
            yy -= 4.6

    obj(20, 68, 32, "iris_v2 : ModelVersion",
        ["version = 'v2'", "status = active", "acc = 0.97"], AMBER)
    obj(56, 68, 32, "iris_v1 : ModelVersion",
        ["version = 'v1'", "status = previous", "acc = 0.95"])
    obj(87, 68, 22, "registry",
        ["active -> iris_v2"], GREEN)
    obj(20, 38, 34, "req42 : PredictionRequest",
        ["features = [5.1, 3.5, 1.4, 0.2]", "version = None"], LIGHT)
    obj(56, 38, 32, "resp42 : PredictionResponse",
        ["label = setosa", "cache_hit = true"], LIGHT)
    obj(87, 38, 24, "e7 : RedisEntry",
        ["key = sha256(...)", "ttl = 3600"], GREEN)
    obj(36, 13, 34, "row101 : PredictionRow",
        ["latency_ms = 4.2", "cache_hit = true"], GREY)
    obj(72, 13, 32, "m : Metrics",
        ["hits = 128", "misses = 31"], GREY)

    line(ax, 36, 68, 40, 68)
    txt(ax, 38, 70.5, "previous", size=FS_SMALL, italic=True)
    line(ax, 72, 68, 76, 68)
    txt(ax, 74, 70.5, "points to", size=FS_SMALL, italic=True)
    line(ax, 20, 56.5, 20, 49.5)
    txt(ax, 24, 53, "input", size=FS_SMALL, italic=True)
    line(ax, 37, 42, 40, 42)
    txt(ax, 38.5, 44.8, "cached as", size=FS_SMALL, italic=True)
    line(ax, 56, 27, 47, 20)
    txt(ax, 55, 24.5, "logged", size=FS_SMALL, italic=True)
    line(ax, 56, 27, 61, 20)
    txt(ax, 61.5, 24.5, "counted", size=FS_SMALL, italic=True)
    save(fig, "uml/png/02-object.png")


# =========================================================== 03 COMPONENT
def d03_component():
    fig, ax = setup()
    title(ax, "Nebula — UML Component Diagram")

    def comp(x, y, w, h, name, ports):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=LIGHT,
                               ec=NAVY, lw=1.9, zorder=2))
        # component icon: small rect + two tabs
        ix, iy = x - w / 2 + 1.5, y + h / 2 - 6
        ax.add_patch(Rectangle((ix, iy), 4.5, 3.5, fc="white", ec=DARK,
                               lw=1.4, zorder=3))
        ax.add_patch(Rectangle((ix - 1.4, iy + 2.1), 1.4, 0.8,
                               fc="white", ec=DARK, lw=1.2, zorder=3))
        ax.add_patch(Rectangle((ix - 1.4, iy + 0.6), 1.4, 0.8,
                               fc="white", ec=DARK, lw=1.2, zorder=3))
        txt(ax, x + 2.5, y + h / 2 - 3.5, name, bold=True, size=FS)
        yy = y + h / 2 - 8.5
        for p in ports:
            txt(ax, x - w / 2 + 1.5, yy, p, ha="left",
                size=FS_SMALL, color=BLUE)
            yy -= 4.2

    comp(20, 62, 28, 24, "fastapi-app",
         ["+ REST /predict", "+ REST /models", "+ GET /metrics"])
    comp(53, 62, 24, 24, "model-files",
         ["+ iris v1/v2 .pkl"])
    comp(84, 62, 24, 24, "helm-chart",
         ["+ Deployment/Service", "+ HPA + Ingress"])
    comp(20, 29, 28, 20, "redis",
         ["+ RESP get/set"])
    comp(53, 29, 24, 20, "postgres",
         ["+ SQL predictions"])
    comp(84, 29, 24, 20, "monitoring",
         ["+ Prometheus scrape", "+ Grafana dashboards"])

    arrow(ax, 34, 62, 41, 62, ls="--", label="loads", lpos=0.5)
    arrow(ax, 65, 55, 72, 55, ls="--", label="deploys", lpos=0.5)
    line(ax, 20, 50, 20, 44)
    arrow(ax, 20, 44, 20, 39.5, label="caches", lpos=0.4)
    # logs: elbow under the top row into postgres top edge
    line(ax, 32, 50, 32, 45)
    line(ax, 32, 45, 53, 45)
    arrow(ax, 53, 45, 53, 39.5)
    txt(ax, 42, 47.5, "logs", size=FS_TINY,
        box=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    # scraped-by: routed around the right side (no crossings)
    line(ax, 20, 74, 20, 80)
    line(ax, 20, 80, 99, 80)
    line(ax, 99, 80, 99, 34)
    arrow(ax, 99, 34, 96.5, 34)
    txt(ax, 59.5, 82.5, "fastapi-app scraped by monitoring",
        size=FS_TINY,
        box=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    save(fig, "uml/png/03-component.png")


# ========================================================== 04 DEPLOYMENT
def d04_deployment():
    fig, ax = setup(20, 13)
    title(ax, "Nebula — UML Deployment Diagram")

    cube(ax, 4, 66, 24, 18, fill=LIGHT)
    txt(ax, 16, 81, "<<device>> Dev Machine", size=FS_SMALL, bold=True,
        color=BLUE)
    txt(ax, 16, 76.5, "train.py, uvicorn", size=FS_SMALL)
    txt(ax, 16, 72.5, "docker compose", size=FS_SMALL)

    cube(ax, 38, 66, 24, 18, fill=LIGHT)
    txt(ax, 50, 81, "<<execution>> GH Runner", size=FS_SMALL,
        bold=True, color=BLUE)
    txt(ax, 50, 76.5, "lint, pytest", size=FS_SMALL)
    txt(ax, 50, 72.5, "build + push", size=FS_SMALL)

    cube(ax, 72, 66, 24, 18, fill=AMBER)
    txt(ax, 84, 81, "<<registry>> ghcr.io", size=FS_SMALL, bold=True,
        color=BLUE)
    txt(ax, 84, 76.5, "nebula:v2 image", size=FS_SMALL)
    txt(ax, 84, 72.5, "helm chart", size=FS_SMALL)

    # K8s cluster node
    ax.add_patch(Rectangle((4, 8), 92, 46, fc="none", ec=NAVY, lw=2.2,
                           ls="--", zorder=1))
    txt(ax, 50, 51, "<<cluster>> Kubernetes (minikube/kind or cloud)",
        bold=True, color=NAVY, size=FS)

    cube(ax, 7, 26, 26, 18, fill=GREEN)
    txt(ax, 20, 41, "Worker: fastapi-pod xN", size=FS_SMALL, bold=True)
    txt(ax, 20, 37, "FastAPI + iris v2", size=FS_SMALL)
    txt(ax, 20, 33, "probes, /metrics", size=FS_SMALL)
    txt(ax, 20, 29.5, "HPA 2..10 pods", size=FS_SMALL)

    cube(ax, 37, 26, 24, 18, fill=GREY)
    txt(ax, 49, 41, "Worker: data", size=FS_SMALL, bold=True)
    txt(ax, 49, 37, "Redis (cache)", size=FS_SMALL)
    txt(ax, 49, 33, "Postgres (logs)", size=FS_SMALL)
    txt(ax, 49, 29.5, "PVC for PG", size=FS_SMALL)

    cube(ax, 65, 26, 28, 18, fill=GREY)
    txt(ax, 79, 41, "infra", size=FS_SMALL, bold=True)
    txt(ax, 79, 37, "NGINX Ingress", size=FS_SMALL)
    txt(ax, 79, 33, "Prometheus", size=FS_SMALL)
    txt(ax, 79, 29.5, "Grafana", size=FS_SMALL)

    arrow(ax, 28, 75, 38, 75, label="push", lpos=0.5)
    arrow(ax, 62, 75, 72, 75, label="push image", lpos=0.5)
    arrow(ax, 78, 66, 60, 54, ls="--", label="helm upgrade", lpos=0.5)
    arrow(ax, 33, 35, 37, 35, label="TCP/SQL", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 20, 26, 20, 12, label="metrics", lpos=0.5)
    line(ax, 20, 12, 65, 12)
    arrow(ax, 60, 12, 65, 26)
    save(fig, "uml/png/04-deployment.png")


# ============================================================= 05 USECASE
def d05_usecase():
    fig, ax = setup()
    title(ax, "Nebula — UML Use Case Diagram")

    ax.add_patch(Rectangle((24, 6), 52, 82, fc="none", ec=NAVY, lw=1.9,
                           zorder=1))
    txt(ax, 50, 85, "Nebula MLOps Platform", bold=True, color=NAVY)

    actor(ax, 10, 58, "End User")
    actor(ax, 10, 28, "Developer")
    actor(ax, 90, 44, "Ops Viewer")

    oval(ax, 50, 75, 32, 10, "Predict")
    oval(ax, 50, 63, 32, 10, "List models")
    oval(ax, 50, 51, 38, 10, "Activate / rollback")
    oval(ax, 50, 39, 34, 10, "View dashboard")
    oval(ax, 50, 26, 44, 10, "Push code: auto-deploy")
    oval(ax, 50, 14, 32, 10, "Train model")

    line(ax, 13.5, 60, 34, 73)   # user -> predict
    line(ax, 13.5, 30, 34, 64)   # dev -> list
    line(ax, 13.5, 26, 30, 26.5)  # dev -> push
    line(ax, 86.5, 46, 67, 40)   # ops -> dashboard
    line(ax, 86.5, 42, 67, 50)   # ops -> activate
    arrow(ax, 50, 58, 50, 56, ls="--")
    txt(ax, 50, 59.8, "<<extends>>", size=FS_TINY,
        box=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    arrow(ax, 63, 26, 63, 19, ls="--")
    txt(ax, 68.5, 22.5, "<<include>>", size=FS_TINY,
        box=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    save(fig, "uml/png/05-usecase.png")


# ============================================================ 06 SEQUENCE
def d06_sequence():
    fig, ax = setup(22, 13)
    title(ax, "Nebula — UML Sequence Diagram (POST /predict)")

    parts = ["Client", "Ingress", "FastAPI", "Redis", "Registry",
             "Postgres", "Prometheus"]
    n = len(parts)
    xs = [6 + i * (88 / (n - 1)) for i in range(n)]
    top = 88
    for x, p in zip(xs, parts):
        ax.add_patch(Rectangle((x - 6.5, top - 3.5), 13, 7, fc=LIGHT,
                               ec=NAVY, lw=1.7, zorder=3))
        txt(ax, x, top, p, size=FS_SMALL, bold=True)
        line(ax, x, top - 3.5, x, 8, ls=(0, (4, 3)), color="#888888")

    def msg(x1, x2, y, label, ret=False):
        arrow(ax, x1, y, x2, y, ls=(0, (4, 3)) if ret else "-",
              label=label, lpos=0.5, loff=2.2, lsize=FS_TINY)

    # activation bar on FastAPI
    ax.add_patch(Rectangle((xs[2] - 1.1, 24), 2.2, 54, fc="#fff2cc",
                           ec=DARK, lw=1.4, zorder=2))
    msg(xs[0], xs[1], 80, "1: POST /predict")
    msg(xs[1], xs[2], 74, "2: forward")
    msg(xs[2], xs[3], 68, "3: GET sha256(input)")
    # alt frame: y 64 (top) down to y 38 (bottom), divider at y 52
    fx0 = xs[0] - 5
    fx1 = xs[-1] + 5
    ax.add_patch(Rectangle((fx0, 38), fx1 - fx0, 26, fc="none",
                           ec=DARK, ls=(0, (4, 2)), lw=1.4, zorder=1))
    txt(ax, fx0 + 3, 62, "alt", size=FS_TINY, bold=True,
        box=dict(boxstyle="square,pad=0.3", fc="white", ec=DARK))
    txt(ax, fx0 + 9, 62, "[hit] cached path", size=FS_TINY, ha="left")
    msg(xs[3], xs[2], 58.5, "4a: cached prediction", ret=True)
    line(ax, fx0, 55, fx1, 55, color=DARK, ls=(0, (4, 2)))
    txt(ax, fx0 + 9, 53, "[miss] inference path", size=FS_TINY,
        ha="left")
    msg(xs[2], xs[4], 50, "4b: get_active()")
    msg(xs[2], xs[3], 46, "5: SETEX ttl=3600")
    msg(xs[2], xs[5], 42, "6: INSERT log")
    msg(xs[2], xs[6], 32, "7: observe()")
    msg(xs[2], xs[0], 27, "8: 200 + label", ret=True)
    save(fig, "uml/png/06-sequence.png")


# ============================================================ 07 ACTIVITY
def d07_activity():
    fig, ax = setup(20, 13)
    title(ax, "Nebula — UML Activity Diagram (predict + rollback)")

    # swimlanes
    for lx in (33, 66):
        line(ax, lx, 90, lx, 6, ls=(0, (4, 3)), color="#999999")
    txt(ax, 16, 91.5, "Client", bold=True, color=NAVY)
    txt(ax, 50, 91.5, "FastAPI App", bold=True, color=NAVY)
    txt(ax, 83, 91.5, "Redis / Postgres", bold=True, color=NAVY)

    def action(x, y, w, label):
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, y - 4), w, 8,
            boxstyle="round,pad=0.2,rounding_size=2.5", fc=LIGHT,
            ec=NAVY, lw=1.7, zorder=2))
        txt(ax, x, y, label, size=FS_SMALL)

    def diamond(x, y, s, label):
        ax.add_patch(Polygon([(x, y + s), (x + s, y), (x, y - s),
                              (x - s, y)], closed=True, fc="white",
                             ec=DARK, lw=1.8, zorder=2))
        txt(ax, x, y, label, size=FS_TINY)

    ax.add_patch(Circle((18, 86), 1.8, fc=DARK, ec=DARK, zorder=3))
    action(18, 79, 22, "POST /predict")
    arrow(ax, 18, 84, 18, 83)
    arrow(ax, 24, 76, 37, 71)
    action(50, 69, 28, "Validate + hash input")
    arrow(ax, 50, 65, 50, 62)
    diamond(50, 56, 6, "cached?")
    arrow(ax, 56, 56, 79, 56, label="[yes]", lpos=0.5)
    action(83, 52, 26, "Return cached resp")
    line(ax, 44, 56, 30, 56)
    arrow(ax, 30, 56, 30, 54.5, label="[no]", lpos=0.3)
    action(35, 50, 28, "Load active model")
    arrow(ax, 35, 46, 35, 44)
    action(35, 40, 28, "Run inference")
    arrow(ax, 40, 37, 61, 29.5)
    action(75, 27, 30, "SETEX cache + INSERT log")
    arrow(ax, 68, 23, 58, 19)
    action(50, 15, 32, "Respond + emit metrics")
    arrow(ax, 35, 13, 16, 10)
    # end node
    ax.add_patch(Circle((14, 9), 2.0, fc="white", ec=DARK, lw=1.6))
    ax.add_patch(Circle((14, 9), 1.1, fc=DARK, ec=DARK))
    # rollback note
    ax.add_patch(FancyBboxPatch(
        (70, 62), 26, 13, boxstyle="round,pad=0.3,rounding_size=1.5",
        fc=AMBER, ec=DARK, lw=1.4))
    txt(ax, 83, 71.5, "Rollback path:", size=FS_SMALL, bold=True)
    txt(ax, 83, 68.3, "POST /models/activate", size=FS_TINY)
    txt(ax, 83, 65.1, "switches active version", size=FS_TINY)
    save(fig, "uml/png/07-activity.png")


# ========================================================= 08 STATE CHART
def d08_state():
    fig, ax = setup()
    title(ax, "Nebula — UML State Chart (model version lifecycle)")

    def state(x, y, w, label, sub=None, fill="white"):
        h = 13 if sub else 9
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.2,rounding_size=3", fc=fill,
            ec=DARK, lw=1.8, zorder=2))
        if sub:
            txt(ax, x, y + 2.2, label, size=FS, bold=True)
            line(ax, x - w / 2, y - 0.5, x + w / 2, y - 0.5)
            txt(ax, x, y - 3.4, sub, size=FS_SMALL, color=BLUE)
        else:
            txt(ax, x, y, label, size=FS, bold=True)

    ax.add_patch(Circle((8, 62), 2.0, fc=DARK, ec=DARK, zorder=3))
    state(26, 62, 24, "Staged", "artifact uploaded")
    state(53, 62, 24, "Active", "serving traffic", fill=GREEN)
    state(80, 62, 24, "Previous", "rollback target", fill=AMBER)
    state(80, 32, 24, "Archived")
    state(26, 32, 24, "Failed", "quarantined")

    arrow(ax, 10.5, 62, 14, 62, label="upload", lpos=0.5)
    arrow(ax, 38, 62, 41, 62, label="activate", lpos=0.5)
    arrow(ax, 65, 62, 68, 62, label="supersede", lpos=0.5)
    # rollback curved
    ax.annotate("", xy=(59, 66), xytext=(74, 66),
                arrowprops=dict(arrowstyle="->", color=DARK,
                                connectionstyle="arc3,rad=0.35",
                                shrinkA=1, shrinkB=1))
    txt(ax, 66.5, 74, "rollback", size=FS_SMALL,
        box=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    arrow(ax, 80, 55, 80, 39, label="retire", lpos=0.5)
    arrow(ax, 42, 58, 31, 39, ls=(0, (4, 3)), label="validation fails",
          lpos=0.4)
    # self-heal
    ax.annotate("", xy=(19, 62), xytext=(19, 38),
                arrowprops=dict(arrowstyle="->", color=DARK,
                                ls="dashed",
                                connectionstyle="arc3,rad=0.4"))
    txt(ax, 10.5, 50, "fix + re-stage", size=FS_SMALL,
        box=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    # final
    ax.add_patch(Circle((94, 32), 2.0, fc="white", ec=DARK, lw=1.6))
    ax.add_patch(Circle((94, 32), 1.1, fc=DARK, ec=DARK))
    arrow(ax, 92, 32, 92, 32)
    save(fig, "uml/png/08-state-chart.png")


# ======================================================= 09 COLLABORATION
def d09_collab():
    fig, ax = setup()
    title(ax, "Nebula — UML Collaboration Diagram (predict flow)")

    def node(x, y, w, label):
        ax.add_patch(Rectangle((x - w / 2, y - 4), w, 8, fc=LIGHT,
                               ec=NAVY, lw=1.7, zorder=2))
        txt(ax, x, y, label, size=FS_SMALL, bold=True)

    node(14, 78, 22, "Client")
    node(42, 82, 22, "Ingress")
    node(66, 78, 22, "FastAPI")
    node(88, 62, 20, "Redis")
    node(84, 34, 24, "ModelRegistry")
    node(56, 26, 22, "Postgres")
    node(28, 34, 24, "Prometheus")

    line(ax, 25, 78.5, 31, 80)
    txt(ax, 28, 82.8, "1: POST /predict", size=FS_TINY)
    line(ax, 53, 81.5, 57, 79.5)
    txt(ax, 55, 83.8, "2: forward", size=FS_TINY)
    line(ax, 73, 74, 80, 66)
    txt(ax, 84.5, 72.5, "3: GET key", size=FS_TINY,
        box=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    line(ax, 83, 58, 83.5, 38)
    txt(ax, 86.5, 48.5, "4: get_active()", size=FS_TINY)
    line(ax, 73, 30.5, 66, 29.5)
    txt(ax, 69.5, 26.8, "5: INSERT", size=FS_TINY)
    line(ax, 45, 27, 39.5, 30)
    txt(ax, 42, 25, "6: observe()", size=FS_TINY)
    line(ax, 31, 78, 25, 76.5)
    txt(ax, 28, 73.2, "7: 200 + label", size=FS_TINY)
    # cache-hit return (dashed, parallel offset from link 3)
    ax.plot([84, 77], [66, 74], color=DARK, ls=(0, (3, 2)), lw=1.6)
    txt(ax, 75.5, 69.5, "4b: hit", size=FS_TINY, italic=True,
        box=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    save(fig, "uml/png/09-collaboration.png")


# ======================================================== 10 ARCHITECTURE
def d10_arch():
    fig, ax = setup(22, 13)
    title(ax, "Nebula — System Architecture (current scope)")

    def layer(x, y, w, h, head, body, fill):
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.2,rounding_size=2", fc=fill,
            ec=NAVY, lw=1.8, zorder=1))
        txt(ax, x, y + h / 2 - 4, head, bold=True, size=FS,
            color=NAVY)
        for i, b in enumerate(body):
            txt(ax, x, y + h / 2 - 9 - i * 4.4, b, size=FS_SMALL)

    layer(18, 72, 26, 26, "Client",
          ["REST calls", "GET /health", "POST /predict"], LIGHT)
    layer(50, 72, 30, 26, "Entry: NGINX Ingress + Service",
          ["routing / TLS", "fan-out to pods"], GREEN)
    layer(82, 72, 26, 26, "CI/CD: GitHub Actions",
          ["lint, pytest", "build + push ghcr.io", "helm upgrade"],
          AMBER)

    layer(30, 42, 34, 26, "FastAPI pods (HPA 2..10)",
          ["validate + hash", "iris v2 inference", "probes, /metrics"],
          "#fff2cc")
    layer(68, 42, 34, 26, "State + models",
          ["Redis: sha256 cache ttl=3600", "Postgres: prediction logs",
           "artifacts: iris v1/v2"], LIGHT)

    layer(50, 14, 64, 18, "Observability",
          ["Prometheus scrapes /metrics",
           "Grafana: RPS, p50/p95/p99, hit-ratio, replicas"], GREY)

    arrow(ax, 31, 72, 35, 72)
    arrow(ax, 65, 72, 69, 72, ls="--", label="deploys", lpos=0.5)
    arrow(ax, 50, 59, 50, 55)
    arrow(ax, 47, 42, 51, 42)
    arrow(ax, 30, 29, 30, 23)
    arrow(ax, 68, 29, 68, 23)
    save(fig, "architecture/png/01-system-architecture.png")


# ================================================================ DFD L0
def d11_dfd0():
    fig, ax = setup()
    title(ax, "Nebula — DFD Level 0 (Context Diagram)")

    ax.add_patch(FancyBboxPatch(
        (35, 36), 30, 24,
        boxstyle="round,pad=0.4,rounding_size=6", fc=LIGHT, ec=NAVY,
        lw=2.2, zorder=2))
    txt(ax, 50, 53.5, "0", bold=True, size=17, color=NAVY)
    txt(ax, 50, 47.5, "Nebula MLOps", bold=True, size=FS)
    txt(ax, 50, 43, "Platform", bold=True, size=FS)

    dfd_entity(ax, 10, 70, 17, 10, "End User")
    dfd_entity(ax, 10, 38, 17, 10, "Developer")
    dfd_entity(ax, 90, 70, 19, 10, "Container Registry")
    dfd_entity(ax, 90, 38, 17, 10, "Ops Viewer")

    arrow(ax, 18.5, 68, 35, 58, label="prediction req", lpos=0.4)
    arrow(ax, 35, 53, 18.5, 66, ls=(0, (4, 3)),
          label="prediction resp", lpos=0.6)
    arrow(ax, 18.5, 38, 35, 45, label="code + model push", lpos=0.4)
    arrow(ax, 65, 60, 80.5, 68, ls=(0, (4, 3)), label="pull image",
          lpos=0.5)
    arrow(ax, 80.5, 66, 65, 56, label="push image", lpos=0.5)
    arrow(ax, 65, 44, 81.5, 39, ls=(0, (4, 3)),
          label="metrics/dashboard", lpos=0.5)
    save(fig, "dfd/png/level-0-context.png")


# ================================================================ DFD L1
def d12_dfd1():
    fig, ax = setup(22, 13)
    title(ax, "Nebula — DFD Level 1 (Subsystems)")

    dfd_entity(ax, 8, 80, 14, 9, "User")
    dfd_entity(ax, 8, 50, 14, 9, "Developer")
    dfd_entity(ax, 92, 65, 14, 9, "Registry")

    dfd_process(ax, 30, 78, "1.0", "Model\nServing")
    dfd_process(ax, 30, 52, "2.0", "Caching &\nLogging")
    dfd_process(ax, 30, 26, "3.0", "CI/CD\nDeploy")
    dfd_process(ax, 62, 64, "4.0", "Monitoring &\nAutoscaling")
    dfd_process(ax, 62, 34, "5.0", "Model\nManagement")

    dfd_store(ax, 50, 89, 22, "D1", "Redis Cache")
    dfd_store(ax, 50, 11, 24, "D2", "PostgreSQL")
    dfd_store(ax, 84, 47, 22, "D3", "Model Artifacts")

    arrow(ax, 15, 80, 21.5, 79, label="request", lpos=0.4,
          lsize=FS_TINY)
    arrow(ax, 21.5, 76.5, 15, 77.5, ls=(0, (4, 3)), label="response",
          lpos=0.6, loff=-4.5, lsize=FS_TINY)
    arrow(ax, 15, 50, 21.5, 51, label="push", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 38, 77, 55, 66, label="metrics", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 38, 53, 55, 62, label="hit stats", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 38, 27, 55, 32, label="release", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 70, 64.5, 85, 65, ls=(0, (4, 3)), label="pull",
          lpos=0.5, loff=3.5, lsize=FS_TINY)
    arrow(ax, 85, 63, 70, 60.5, label="push img", lpos=0.5, loff=-5.0,
          lsize=FS_TINY)
    arrow(ax, 69, 36, 75, 43, label="read", lpos=0.5, lsize=FS_TINY)
    arrow(ax, 30, 69.5, 30, 60.5, label="lookup/log", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 42, 89, 36, 82, label="r/w", lpos=0.75, loff=4.0,
          lsize=FS_TINY)
    arrow(ax, 36, 15, 42, 12, label="insert", lpos=0.8, loff=3.0,
          lsize=FS_TINY)
    save(fig, "dfd/png/level-1-subsystems.png")


# ================================================================ DFD L2
def d13_dfd2():
    fig, ax = setup(22, 13)
    title(ax, "Nebula — DFD Level 2 (1.0 Serving + 3.0 CI/CD)")

    dfd_entity(ax, 7, 70, 12, 9, "User")
    dfd_process(ax, 26, 70, "1.1", "Validate\nInput")
    dfd_process(ax, 46, 70, "1.2", "Check\nCache")
    dfd_process(ax, 66, 70, "1.3", "Run\nInference")
    dfd_process(ax, 86, 70, "1.4", "Log &\nRespond")
    dfd_store(ax, 46, 87, 22, "D1", "Redis Cache")
    dfd_store(ax, 86, 87, 24, "D2", "PostgreSQL")
    dfd_store(ax, 70, 53, 22, "D3", "Model Artifacts")

    arrow(ax, 13, 70, 17.5, 70, label="req", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 34.5, 70, 37.5, 70, label="valid", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 54.5, 70, 57.5, 70, label="miss/key", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 74.5, 70, 77.5, 70, label="label", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 90, 61.5, 90, 57, ls=(0, (4, 3)), label="resp", lpos=0.5,
          lsize=FS_TINY)
    line(ax, 90, 57, 7, 57)
    arrow(ax, 12, 57, 7, 57)
    txt(ax, 48, 54.5, "response back to User", size=FS_TINY,
        italic=True)
    arrow(ax, 46, 78.5, 46, 84.8, label="lookup", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 66, 61.5, 68, 55.8, label="load v-active", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 80, 78.5, 83, 84.8, label="insert", lpos=0.5,
          lsize=FS_TINY)

    dfd_entity(ax, 7, 26, 12, 9, "Dev")
    dfd_process(ax, 26, 26, "3.1", "Lint +\nTest")
    dfd_process(ax, 46, 26, "3.2", "Build +\nPush")
    dfd_process(ax, 68, 26, "3.3", "Helm\nDeploy")
    dfd_entity(ax, 90, 26, 14, 9, "K8s")

    arrow(ax, 13, 26, 17.5, 26, label="push", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 34.5, 26, 37.5, 26, label="pass", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 54.5, 26, 59.5, 26, label="image", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 76.5, 26, 83, 26, label="release", lpos=0.5,
          lsize=FS_TINY)
    save(fig, "dfd/png/level-2-detail.png")


# ================================================================ DFD L3
def d14_dfd3():
    fig, ax = setup(22, 13)
    title(ax, "Nebula — DFD Level 3 (1.2 cache + 1.3 inference)")

    dfd_process(ax, 16, 66, "1.2.1", "Hash\nInput")
    dfd_process(ax, 40, 66, "1.2.2", "Lookup\nRedis")
    dfd_process(ax, 64, 66, "1.2.3", "Hit/Miss\nBranch")
    dfd_store(ax, 40, 84, 22, "D1", "Redis Cache")

    dfd_process(ax, 16, 34, "1.3.1", "Load\nActive v")
    dfd_process(ax, 38, 34, "1.3.2", "Pre-\nprocess")
    dfd_process(ax, 60, 34, "1.3.3", "Predict\n(sklearn)")
    dfd_process(ax, 84, 34, "1.3.4", "Postprocess\n+ metrics")
    dfd_store(ax, 16, 52, 22, "D3", "Model Artifacts")
    dfd_store(ax, 84, 52, 24, "D2", "PostgreSQL")

    arrow(ax, 24.5, 66, 31.5, 66, label="sha256", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 48.5, 66, 55.5, 66, label="entry?", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 40, 74.5, 40, 79.5, label="GET", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 58, 59, 44, 42.5, lpos=0.5, lsize=FS_TINY)
    txt(ax, 47, 58.5, "[miss]: features", size=FS_TINY,
        box=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    arrow(ax, 59, 62, 42, 41, ls=(0, (4, 3)),
          lpos=0.5, lsize=FS_TINY)
    txt(ax, 48, 55.5, "[hit]: cached label", size=FS_TINY, italic=True,
        box=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))

    arrow(ax, 24.5, 34, 29.5, 34, label="artifact", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 16, 42.5, 16, 47.5, label="read", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 46.5, 34, 51.5, 34, label="vector", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 68.5, 34, 75.5, 34, label="raw out", lpos=0.5,
          lsize=FS_TINY)
    arrow(ax, 84, 42.5, 84, 49.8, label="log", lpos=0.5,
          lsize=FS_TINY)
    save(fig, "dfd/png/level-3-inference.png")


# ==================================================================== ER
def d15_er():
    fig, ax = setup(20, 13, 115)
    title(ax, "Nebula — Database ER Diagram (PostgreSQL)")

    def entity(x, y, w, name, attrs):
        h = 9.5 + len(attrs) * 4.4
        top = y + h / 2
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="white",
                               ec=NAVY, lw=2.0, zorder=2))
        ax.add_patch(Rectangle((x - w / 2, top - 9.5), w, 9.5,
                               fc=NAVY, ec=NAVY, zorder=2))
        txt(ax, x, top - 4.7, name, bold=True, size=FS, color="white")
        yy = top - 12.5
        for a in attrs:
            txt(ax, x - w / 2 + 1.5, yy, a, ha="left",
                size=FS_SMALL)
            yy -= 4.4

    def diamond(x, y, label):
        s = 7.0
        ax.add_patch(Polygon([(x, y + s * 0.7), (x + s, y),
                              (x, y - s * 0.7), (x - s, y)],
                             closed=True, fc=AMBER, ec=DARK, lw=1.8,
                             zorder=2))
        txt(ax, x, y, label, size=FS_TINY, bold=True)

    entity(22, 62, 36, "model_versions",
           ["PK id SERIAL", "UQ version TEXT", "artifact_path TEXT",
            "is_active BOOL", "accuracy FLOAT",
            "created_at TIMESTAMPTZ"])
    entity(78, 68, 36, "predictions",
           ["PK id SERIAL", "FK model_version_id INT",
            "input_json JSONB", "output_json JSONB",
            "latency_ms FLOAT", "cache_hit BOOL",
            "created_at TIMESTAMPTZ"])
    entity(78, 22, 36, "deployments",
           ["PK id SERIAL", "image_tag TEXT", "git_sha CHAR(40)",
            "status TEXT", "FK model_version_id INT",
            "deployed_at TIMESTAMPTZ"])

    diamond(50, 66, "produces")
    diamond(50, 40, "ships")

    line(ax, 40, 63, 43, 64.5)
    line(ax, 57, 67.5, 60, 68.5)
    txt(ax, 41.5, 66, "1", size=FS, bold=True)
    txt(ax, 58.5, 70.5, "N", size=FS, bold=True)
    line(ax, 40, 55, 43, 42)
    line(ax, 57, 38, 60, 30)
    txt(ax, 41.5, 50, "1", size=FS, bold=True)
    txt(ax, 58.5, 32, "N", size=FS, bold=True)

    txt(ax, 50, 98,
        "Indexes: predictions(model_version_id, created_at), "
        "model_versions(is_active).  Redis cache is NOT in PG.",
        size=9, italic=True, color=BLUE)
    save(fig, "er/png/01-er-diagram.png")


SCHEMA_SQL = """-- Project Nebula — PostgreSQL schema (current scope)
CREATE TABLE IF NOT EXISTS model_versions (
    id SERIAL PRIMARY KEY,
    version TEXT UNIQUE NOT NULL,
    artifact_path TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    accuracy FLOAT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    model_version_id INT NOT NULL REFERENCES model_versions(id),
    input_json JSONB NOT NULL,
    output_json JSONB NOT NULL,
    latency_ms FLOAT NOT NULL,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_predictions_version_time
    ON predictions (model_version_id, created_at);
CREATE INDEX IF NOT EXISTS idx_model_versions_active
    ON model_versions (is_active) WHERE is_active;

CREATE TABLE IF NOT EXISTS deployments (
    id SERIAL PRIMARY KEY,
    image_tag TEXT NOT NULL,
    git_sha CHAR(40) NOT NULL,
    status TEXT NOT NULL,
    model_version_id INT REFERENCES model_versions(id),
    deployed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


def main():
    d01_class()
    d02_object()
    d03_component()
    d04_deployment()
    d05_usecase()
    d06_sequence()
    d07_activity()
    d08_state()
    d09_collab()
    d10_arch()
    d11_dfd0()
    d12_dfd1()
    d13_dfd2()
    d14_dfd3()
    d15_er()
    path = os.path.join(DOCS, "er", "schema.sql")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(SCHEMA_SQL)
    print("wrote er/schema.sql")


if __name__ == "__main__":
    main()
