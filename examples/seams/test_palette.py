"""The colours of the paper figures stay distinguishable for colour-blind readers."""

from itertools import combinations

import numpy as np
import pytest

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


def _linear(hex_colour):
    rgb = np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _lab(linear):
    xyz = np.array([[0.4124, 0.3576, 0.1805],
                    [0.2126, 0.7152, 0.0722],
                    [0.0193, 0.1192, 0.9505]]) @ np.clip(linear, 0, 1)  # fmt: skip
    f = np.cbrt(xyz / np.array([0.95047, 1.0, 1.08883]))
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _luminance(hex_colour):
    return float(np.array([0.2126, 0.7152, 0.0722]) @ _linear(hex_colour))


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
    contrast = 1.05 / (_luminance(colour) + 0.05)

    assert contrast >= MIN_CONTRAST
