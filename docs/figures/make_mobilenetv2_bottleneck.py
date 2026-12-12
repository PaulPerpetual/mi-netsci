"""Generate a diagram of the standard MobileNetV2 bottleneck block (SVG)."""
import re
import sys
from html import escape

OUT = sys.argv[1]
W, H = 1600, 1060

INK = "#1f2d3d"
MUTED = "#5b6b7c"
LINE = "#8a9bb0"
BOX_FILL = "#f4f7fb"
BOX_STROKE = "#9fb1c7"
TENSOR = "#cfdcec"
TENSOR_STROKE = "#7f97b5"
NONLIN = "#2f7d4f"      # ReLU6
LINEAR = "#b23a3a"      # no activation
A_COL = "#d9822b"       # hook A
B_COL = "#2f6db5"       # hook B
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

parts = []


def rich(s, size):
    """Turn 'C_{in}' into SVG tspans with a lowered, smaller subscript."""
    off = round(size * 0.28)
    out, pending_up = [], False
    for tok in re.split(r"(_\{[^}]*\})", s):
        if not tok:
            continue
        if tok.startswith("_{"):
            out.append(f'<tspan dy="{off}" font-size="{round(size*0.7)}">{escape(tok[2:-1])}</tspan>')
            pending_up = True
        else:
            dy = f' dy="{-off}"' if pending_up else ""
            out.append(f"<tspan{dy}>{escape(tok)}</tspan>")
            pending_up = False
    return "".join(out)


def text(x, y, s, size=18, weight="normal", fill=INK, anchor="middle", style=""):
    parts.append(
        f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}" xml:space="preserve" {style}>{rich(s, size)}</text>'
    )


def rect(x, y, w, h, fill, stroke, rx=10, sw=1.5, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def arrow(x1, y1, x2, y2, color=LINE, sw=2.2):
    parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" marker-end="url(#ah)"/>')


def tensor(x, cy, w, h, depth=14):
    """A slab drawn in light 3D: front face plus top and side faces."""
    y = cy - h / 2
    parts.append(
        f'<polygon points="{x},{y} {x+depth},{y-depth} {x+w+depth},{y-depth} {x+w},{y}" fill="#e3ebf5" stroke="{TENSOR_STROKE}" stroke-width="1.3"/>'
        f'<polygon points="{x+w},{y} {x+w+depth},{y-depth} {x+w+depth},{y+h-depth} {x+w},{y+h}" fill="#b9cbe1" stroke="{TENSOR_STROKE}" stroke-width="1.3"/>'
    )
    rect(x, y, w, h, TENSOR, TENSOR_STROKE, rx=2, sw=1.3)


def badge(cx, cy, letter, color):
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="17" fill="{color}"/>')
    text(cx, cy + 6.5, letter, size=18, weight="bold", fill="#ffffff")


def op_box(x, y, w, h, title, sub, act, act_color):
    rect(x, y, w, h, BOX_FILL, BOX_STROKE, rx=14)
    text(x + w / 2, y + 48, title, size=21, weight="bold")
    text(x + w / 2, y + 78, sub, size=17, fill=MUTED)
    parts.append(f'<line x1="{x+30}" y1="{y+102}" x2="{x+w-30}" y2="{y+102}" stroke="#d5dee9" stroke-width="1.2"/>')
    text(x + w / 2, y + 133, "BatchNorm", size=17, fill=MUTED)
    rect(x + 35, y + 150, w - 70, 34, "#ffffff", act_color, rx=17, sw=1.8)
    text(x + w / 2, y + 173, act, size=17, weight="bold", fill=act_color)


# ---------------------------------------------------------------- header
text(60, 62, "MobileNetV2 bottleneck block: inverted residual with a linear bottleneck", size=32, weight="bold", anchor="start")
text(60, 98, "Standard architecture (Sandler et al., 2018; torchvision). Narrow → wide → narrow, with no activation after the projection.",
     size=19, fill=MUTED, anchor="start")

# ---------------------------------------------------------------- main row
CY = 360
NARROW, WIDE = 90, 240

# input
tensor(70, CY, 34, NARROW)
text(94, CY + NARROW / 2 + 40, "Input", size=18, weight="bold")
text(94, CY + NARROW / 2 + 64, "H × W × C_{in}", size=17)

arrow(126, CY, 168, CY)
op_box(172, CY - 110, 250, 200, "1×1 conv (expand)", "C_{in} → t·C_{in} channels", "ReLU6", NONLIN)
arrow(422, CY, 462, CY)

tensor(466, CY, 34, WIDE)
text(490, CY + WIDE / 2 + 40, "H × W × t·C_{in}", size=17)

arrow(518, CY, 558, CY)
op_box(562, CY - 110, 250, 200, "3×3 depthwise conv", "stride s, one filter per channel", "ReLU6", NONLIN)
arrow(812, CY, 852, CY)

tensor(856, CY, 34, WIDE)
text(880, CY + WIDE / 2 + 40, "H/s × W/s × t·C_{in}", size=17)
badge(880, CY - WIDE / 2 - 36, "A", A_COL)

arrow(908, CY, 948, CY)
op_box(952, CY - 110, 250, 200, "1×1 conv (project)", "t·C_{in} → C_{out} channels", "no activation (linear)", LINEAR)
arrow(1202, CY, 1242, CY)

tensor(1246, CY, 34, NARROW)
text(1270, CY + NARROW / 2 + 40, "H/s × W/s × C_{out}", size=17)

arrow(1298, CY, 1335, CY)
parts.append(f'<circle cx="1360" cy="{CY}" r="23" fill="#ffffff" stroke="{INK}" stroke-width="2"/>')
text(1360, CY + 9, "+", size=28, weight="bold")
arrow(1383, CY, 1420, CY)

tensor(1424, CY, 34, NARROW)
text(1448, CY + NARROW / 2 + 40, "Output", size=18, weight="bold")
text(1448, CY + NARROW / 2 + 64, "→ next block", size=17, fill=MUTED)
badge(1448, CY - NARROW / 2 - 36, "B", B_COL)

# identity shortcut
SKIP_Y = 165
parts.append(
    f'<path d="M 87 {CY - NARROW/2 - 16} L 87 {SKIP_Y} L 1360 {SKIP_Y} L 1360 {CY - 27}" fill="none" '
    f'stroke="{INK}" stroke-width="2" stroke-dasharray="7 6" marker-end="url(#ahd)"/>'
)
text(723, SKIP_Y - 14, "identity shortcut: only when s = 1 and C_{in} = C_{out} (otherwise the output is the projection itself)",
     size=17, fill=INK)

# ---------------------------------------------------------------- hook cards
CARD_Y, CARD_H = 600, 225


def card(x, w, letter, color, title, lines):
    rect(x, CARD_Y, w, CARD_H, "#ffffff", color, rx=14, sw=2)
    badge(x + 34, CARD_Y + 38, letter, color)
    text(x + 62, CARD_Y + 45, title, size=21, weight="bold", anchor="start")
    for i, ln in enumerate(lines):
        text(x + 34, CARD_Y + 92 + i * 36, "•  " + ln, size=17.5, anchor="start")


card(60, 700, "A", A_COL, "Depthwise ReLU6 output (last nonlinearity)", [
    "Values are ≥ 0 (and ≤ 6): genuine post-activation units",
    "Wide: t·C_{in} channels (32 to 960 across the network)",
    "torchvision: hook block.conv[1], the depthwise stage (conv[0] if t = 1)",
    "Not passed on as is: the projection mixes it down to C_{out}",
])
card(840, 700, "B", B_COL, "Block output (projection + shortcut)", [
    "Linear: values can be negative; no ReLU is applied",
    "Narrow: C_{out} channels (16 to 320 across the network)",
    "This is the representation the next block receives",
    "torchvision: forward hook on model.features[i], i = 1 … 17",
])

# ---------------------------------------------------------------- pooling strip
PY = 855
rect(60, PY, 1480, 92, "#fbf8f2", "#e0d3bd", rx=14, sw=1.5)
text(800, PY + 54, "hook output (N, C, H\u2032, W\u2032)   \u2192   global average pool over H\u2032, W\u2032   \u2192   acts (N, C)   \u2192   drop dead channels (std \u2248 0)   \u2192   correlation matrix   \u2192   graph", size=18)

# ---------------------------------------------------------------- footer
text(60, 990, "Each convolution is followed by BatchNorm. ReLU6(x) = min(max(x, 0), 6). Expansion factor t = 6, except the first block (t = 1, no expand conv).",
     size=16, fill=MUTED, anchor="start")
text(60, 1018, "The network has 17 bottleneck blocks (torchvision model.features[1] to [17]), between a 3×3 stem conv and a final 1×1 conv to 1280 channels.",
     size=16, fill=MUTED, anchor="start")

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>
  <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="{LINE}"/></marker>
  <marker id="ahd" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker>
</defs>
<rect width="{W}" height="{H}" fill="#ffffff"/>
{chr(10).join(parts)}
</svg>
'''
with open(OUT, "w") as f:
    f.write(svg)
