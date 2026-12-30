"""Colours, line styles and markers of the SEAMS paper figures, grouped by the role they play.

The hues come from the Okabe-Ito palette, which stays distinguishable under the common forms of
colour blindness. The light ones are darkened until they stand out on white, and a line style or
a marker repeats what the colour says, so that the figures also read in greyscale.
`test_palette.py` checks the groups below.
"""

import numpy as np

from ..shared.plotting.style import INK

BLUE = "#0072b2"
SKY = "#4a9cca"  # Okabe-Ito sky blue, darkened
BLUISH_GREEN = "#009e73"
ORANGE = "#c58700"  # Okabe-Ito orange, darkened
VERMILLION = "#b84a00"  # Okabe-Ito vermillion, darkened
AUBERGINE = "#5f354c"  # Okabe-Ito purple, darkened
INDIGO = "#4a3aa7"
MUTED = "#6f6d68"
IDLE = "#c9c7bf"

GNN32 = AUBERGINE
GNN64 = VERMILLION
# Lines drawn together in the learning and adaptation panels.
SERIES = {
    "diffield": BLUE,
    "initial": MUTED,
    "teacher": INK,
    "gnn32": GNN32,
    "gnn64": GNN64,
    "frozen": ORANGE,
}
DASHED = (0, (3, 1.2))
DOTTED = (0, (1, 1.1))
DASH_DOTTED = (0, (4, 1.1, 1, 1.1))
# Snapshots: true zones in label order; regions matching no zone take the extra colours.
# Light and dark zones alternate, for greyscale, and every region has its own marker.
ZONES = (SKY, AUBERGINE, ORANGE, INDIGO)
EXTRA = ("#712e00", "#326e8f", MUTED, "#ac4b00", BLUISH_GREEN, BLUE, "#1e465d", "#a36085")
ZONE_MARKERS = ("o", "s", "^", "D")
EXTRA_MARKERS = ("v", "P", "p", "h", "<", ">", "8", "*")
WEIGHTS = (BLUISH_GREEN, INDIGO, VERMILLION)
WEIGHT_STYLES = ("-", DASH_DOTTED, DOTTED)
FAULTS = (ORANGE, INDIGO, BLUE)
FAULT_STYLES = (DOTTED, DASH_DOTTED, "-")
FAILED = VERMILLION
# Fill of the research-question tags of the paper, which carry white text.
RQ_TAGS = ("#0066a8", "#b84a00", "#9a3d6f")
# Fill of the design-challenge tags, DC1 to DC4, which also carry white text.
DC_TAGS = ("#16225a", "#00795a", "#b84a00", "#8800cc")
# Part of the viridis colour map that stands out on white: its end is a pale yellow.
VIRIDIS_RANGE = (0.0, 0.59)


def linear(rgb):
    """Linear light of sRGB values in [0, 1]."""
    rgb = np.asarray(rgb, dtype=float)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def contrast_on_white(rgb):
    """WCAG contrast ratio between white and sRGB values in [0, 1]."""
    return 1.05 / (linear(rgb) @ np.array([0.2126, 0.7152, 0.0722]) + 0.05)


def legible(rgb, contrast=3.0):
    """The same hues, darkened where needed to reach a contrast on white."""
    rgb = np.asarray(rgb, dtype=float)
    luminance = 1.05 / contrast_on_white(rgb) - 0.05
    scale = np.minimum(1, (1.05 / contrast - 0.05) / np.maximum(luminance, 1e-9))
    light = linear(rgb) * scale[..., None]
    return np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)
