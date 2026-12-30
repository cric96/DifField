"""The colours of the paper figures stay distinguishable for colour-blind readers."""

from itertools import combinations

import numpy as np
import pytest
from matplotlib import colormaps
from matplotlib.colors import to_rgb

from examples.seams import palette

# Machado, Oliveira and Fernandes (2009), full severity, applied to linear sRGB.
CVD = {
    "protanopia": [[0.152286, 1.052583, -0.204868],
                   [0.114503, 0.786281, 0.099216],
                   [-0.003882, -0.048116, 1.051998]],
    "deuteranopia": [[0.367322, 0.860646, -0.227968],
                     [0.280085, 0.672501, 0.047413],
                     [-0.011820, 0.042940, 0.968881]],
    "tritanopia": [[1.255528, -0.076749, -0.178779],
                   [-0.078411, 0.930809, 0.147602],
                   [0.004733, 0.691367, 0.303900]],
}  # fmt: skip
MIN_DISTANCE = 15.0  # CIE76 colour difference; 2.3 is barely noticeable, above 10 is clear
MIN_CONTRAST = 4.5  # WCAG AA for normal text
MIN_MARK_CONTRAST = 3.0  # WCAG AA for graphical objects
MIN_LIGHTNESS = 10.0  # difference in CIE lightness, which is what greyscale keeps


def _linear(hex_colour):
    return palette.linear(to_rgb(hex_colour))


def _lab(linear):
    xyz = np.array([[0.4124, 0.3576, 0.1805],
                    [0.2126, 0.7152, 0.0722],
                    [0.0193, 0.1192, 0.9505]]) @ np.clip(linear, 0, 1)  # fmt: skip
    f = np.cbrt(xyz / np.array([0.95047, 1.0, 1.08883]))
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _distance(first, second, vision):
    matrix = np.eye(3) if vision is None else np.array(CVD[vision])
    return float(np.linalg.norm(_lab(matrix @ _linear(first)) - _lab(matrix @ _linear(second))))


GROUPS = {
    "series": tuple(palette.SERIES.values()),
    "zones": palette.ZONES,
    "zones and extra regions": palette.ZONES + palette.EXTRA[:4],
    "weights": palette.WEIGHTS,
    "faults": palette.FAULTS,
    "research-question tags": palette.RQ_TAGS,
    "design-challenge tags": palette.DC_TAGS,
    "channel states": (palette.FAILED, palette.IDLE, palette.SERIES["diffield"]),
}


@pytest.mark.parametrize("vision", [None, *CVD])
@pytest.mark.parametrize("group", GROUPS)
def test_palette_keeps_colours_of_a_group_apart_when_seen_with(group, vision):
    colours = GROUPS[group]

    closest = min(_distance(a, b, vision) for a, b in combinations(colours, 2))

    assert closest >= MIN_DISTANCE


@pytest.mark.parametrize("colour", palette.RQ_TAGS + palette.DC_TAGS)
def test_palette_gives_tags_readable_white_text(colour):
    assert palette.contrast_on_white(to_rgb(colour)) >= MIN_CONTRAST


@pytest.mark.parametrize("colour", (palette.BLUE, palette.GNN64, palette.MUTED))
def test_palette_gives_coloured_text_enough_contrast(colour):
    assert palette.contrast_on_white(to_rgb(colour)) >= MIN_CONTRAST


@pytest.mark.parametrize(
    "colour",
    (*palette.SERIES.values(), *palette.ZONES, *palette.EXTRA, *palette.WEIGHTS, *palette.FAULTS),
)
def test_palette_gives_lines_and_points_enough_contrast(colour):
    assert palette.contrast_on_white(to_rgb(colour)) >= MIN_MARK_CONTRAST


def test_viridis_range_stands_out_on_white():
    lightest = colormaps["viridis"](palette.VIRIDIS_RANGE[1])[:3]

    assert palette.contrast_on_white(lightest) >= MIN_MARK_CONTRAST


def test_zones_that_touch_differ_in_lightness():
    # The zones lie on a two-by-two grid: top right, top left, bottom left, bottom right.
    lightness = [_lab(_linear(colour))[0] for colour in palette.ZONES]

    steps = np.abs(np.diff([*lightness, lightness[0]]))

    assert steps.min() >= MIN_LIGHTNESS


def test_styles_and_markers_repeat_what_colours_say():
    for styles in (palette.WEIGHT_STYLES, palette.FAULT_STYLES):
        assert len(set(styles)) == len(styles)
    markers = palette.ZONE_MARKERS + palette.EXTRA_MARKERS
    assert len(set(markers)) == len(markers) == len(palette.ZONES + palette.EXTRA)


def test_legible_darkens_only_light_colours():
    light, dark = to_rgb("#f0e442"), to_rgb(palette.INDIGO)

    result = palette.legible([light, dark])

    assert palette.contrast_on_white(result[0]) == pytest.approx(3.0)
    assert result[1] == pytest.approx(dark)
