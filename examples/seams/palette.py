"""Colours of the SEAMS paper figures, grouped by the role they play.

The hues come from the Okabe-Ito palette, which stays distinguishable under the common forms of
colour blindness; `test_palette.py` checks the groups below against simulations of them.
"""

from ..shared.plotting.style import INK, MUTED

BLUE = "#0072b2"
SKY = "#56b4e9"
BLUISH_GREEN = "#009e73"
YELLOW = "#f0e442"
ORANGE = "#e69f00"
VERMILLION = "#d55e00"
PURPLE = "#cc79a7"
INDIGO = "#4a3aa7"
IDLE = "#c9c7bf"

GNN32 = SKY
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
# Snapshots: true zones in label order; regions matching no zone take the extra colours.
ZONES = (SKY, YELLOW, INDIGO, PURPLE)
EXTRA = (BLUISH_GREEN, ORANGE, VERMILLION, BLUE, "#b4b2aa", "#5d5b56", "#d8a7b9", "#9fc7ea")
WEIGHTS = (BLUISH_GREEN, INDIGO, YELLOW)
FAULTS = (ORANGE, INDIGO, BLUE)
FAILED = VERMILLION
# Fill of the research-question tags of the paper, which carry white text.
RQ_TAGS = ("#0066a8", "#b84a00", "#9a3d6f")
# Fill of the design-challenge tags, DC1 to DC4, which also carry white text.
DC_TAGS = ("#16225a", "#00795a", "#b84a00", "#8800cc")
