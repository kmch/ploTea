#!/usr/bin/env python
"""
Draw the plotea logo: a hemispherical tea bowl that is half a globe, on a saucer that is its map.

The bowl's outer surface carries a graticule, its rim is the equator, and the saucer shows the
same graticule in a polar azimuthal-equidistant projection, its edge being the equator again.
Everything is computed from 3-D geometry under an orthographic view from ``ELEVATION`` degrees
above the horizon, so only the visible half of each graticule line is drawn.

Writes ``<out_dir>/plotea_logo.{svg,pdf,png}`` and a 64 px PNG to judge the icon at small size.

Usage
-----
    ./plot_logo.py OUT_DIR
"""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, PathPatch
from matplotlib.path import Path as MplPath

matplotlib.rcParams['svg.fonttype'] = 'none'
matplotlib.rcParams['svg.hashsalt'] = 'plotea'  # fixed clip-path ids, so an unchanged drawing writes an unchanged file
NO_DATE = {'svg': {'Date': None}, 'pdf': {'CreationDate': None}, 'png': {}}  # savefig metadata, likewise

ELEVATION   = 18.0          # camera elevation above the horizon, degrees
STEP        = 30.0          # meridian spacing, degrees
PARALLELS   = [-30.0]       # latitudes of the parallels drawn, degrees
TEA_DEPTH   = 0.26          # tea surface below the rim, as a fraction of the radius
PLATE_R     = 1.00          # saucer radius, in bowl radii
PLATE_T     = 0.12          # saucer thickness, in bowl radii

CUP         = 'dodgerblue'
CUP_INSIDE  = '#cfe6ff'
TEA         = 'limegreen'
PLATE_TOP   = '#c8c8c8'
PLATE_SIDE  = '#9a9a9a'
OUTLINE     = '#0b3a75'
PLATE_LINE  = 'black'

LW_OUTLINE  = 2.2           # points
LW_GRID     = 1.6
LW_PLATE    = 1.2

SIN_E = np.sin(np.radians(ELEVATION))
COS_E = np.cos(np.radians(ELEVATION))


def project(x, y, z):
    """
    Screen coordinates of 3-D points seen orthographically from the front (-y) and above.

    Examples
    --------
    >>> u, v = project(1.0, 0.0, 0.0)

    """
    return x, y * SIN_E + z * COS_E


def faces_viewer(x, y, z):
    """
    True where a unit-sphere point's outward normal (the point itself) faces the viewer.

    Examples
    --------
    >>> faces_viewer(0.0, -1.0, 0.0)
    True

    """
    return -y * COS_E + z * SIN_E > 0


def circle_xy(r, z, t):
    """
    Screen coordinates of a horizontal circle of radius ``r`` at height ``z``, at angles ``t``.

    Examples
    --------
    >>> u, v = circle_xy(1.0, 0.0, np.linspace(0, 2 * np.pi, 9))

    """
    return project(r * np.cos(t), r * np.sin(t), z * np.ones_like(t))


def closed_path(u, v):
    """
    A closed matplotlib path through the screen points ``u``, ``v``.

    Examples
    --------
    >>> p = closed_path(np.array([0, 1, 0]), np.array([0, 0, 1]))

    """
    verts = np.column_stack([u, v])
    verts = np.vstack([verts, verts[:1]])
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(verts) - 2) + [MplPath.CLOSEPOLY]
    return MplPath(verts, codes)


def screen_ellipse(r, z, **kw):
    """
    The screen ellipse of a horizontal circle of radius ``r`` at height ``z``, as a patch.

    Examples
    --------
    >>> e = screen_ellipse(1.0, 0.0, fc='none')

    """
    centre = project(0.0, 0.0, z)
    return Ellipse(centre, 2 * r, 2 * r * SIN_E, **kw)


def draw_plate(ax):
    """
    Draw the saucer: its side, its top and the projected graticule on the top.

    Examples
    --------
    >>> draw_plate(ax)

    """
    z_top = -1.0
    z_bot = -1.0 - PLATE_T
    t = np.linspace(np.pi, 2 * np.pi, 200)
    u_top, v_top = circle_xy(PLATE_R, z_top, t)
    u_bot, v_bot = circle_xy(PLATE_R, z_bot, t[::-1])
    side = closed_path(np.r_[u_top, u_bot], np.r_[v_top, v_bot])
    ax.add_patch(PathPatch(side, fc=PLATE_SIDE, ec=PLATE_LINE, lw=LW_OUTLINE, joinstyle='round', zorder=1))

    top = screen_ellipse(PLATE_R, z_top, fc=PLATE_TOP, ec=PLATE_LINE, lw=LW_OUTLINE, zorder=2)
    ax.add_patch(top)

    # Azimuthal equidistant about the south pole: radius grows linearly with colatitude.
    for lat in PARALLELS:
        r = PLATE_R * (90 + lat) / 90
        ax.add_patch(screen_ellipse(r, z_top, fc='none', ec=PLATE_LINE, lw=LW_PLATE, zorder=3))
    for lon in np.arange(-90, 270, STEP):
        lam = np.radians(lon)
        u, v = project(PLATE_R * np.cos(lam) * np.array([0, 1]), PLATE_R * np.sin(lam) * np.array([0, 1]), np.full(2, z_top))
        line, = ax.plot(u, v, color=PLATE_LINE, lw=LW_PLATE, solid_capstyle='butt', zorder=3)
        line.set_clip_path(top)


def draw_bowl(ax):
    """
    Draw the bowl: its outer surface with the visible graticule, the inside and the tea.

    Examples
    --------
    >>> draw_bowl(ax)

    """
    # Outer surface: the lower half of the sphere's silhouette, closed by the front half of the rim.
    phi = np.linspace(np.pi, 2 * np.pi, 300)
    t = np.linspace(2 * np.pi, np.pi, 300)
    u_rim, v_rim = circle_xy(1.0, 0.0, t)
    outer = closed_path(np.r_[np.cos(phi), u_rim], np.r_[np.sin(phi), v_rim])
    body = PathPatch(outer, fc=CUP, ec='none', zorder=10)
    ax.add_patch(body)

    lat = np.radians(np.linspace(0, -90, 400))
    for lon in np.arange(-90, 270, STEP):
        lam = np.radians(lon)
        x, y, z = np.cos(lat) * np.cos(lam), np.cos(lat) * np.sin(lam), np.sin(lat)
        draw_visible(ax, x, y, z, body)
    lam = np.radians(np.linspace(0, 360, 721))
    for lat in np.radians(PARALLELS):
        x, y, z = np.cos(lat) * np.cos(lam), np.cos(lat) * np.sin(lam), np.full_like(lam, np.sin(lat))
        draw_visible(ax, x, y, z, body)

    ax.add_patch(PathPatch(outer, fc='none', ec=OUTLINE, lw=LW_OUTLINE, joinstyle='round', zorder=12))

    # Inside wall and tea, seen through the rim; the wall has no thickness, so the rim is one line.
    inside = screen_ellipse(1.0, 0.0, fc=CUP_INSIDE, ec='none', zorder=13)
    ax.add_patch(inside)
    r_tea = np.sqrt(1.0 - TEA_DEPTH ** 2)
    tea = screen_ellipse(r_tea, -TEA_DEPTH, fc=TEA, ec='none', zorder=14)
    ax.add_patch(tea)
    tea.set_clip_path(inside)
    ax.add_patch(screen_ellipse(1.0, 0.0, fc='none', ec=OUTLINE, lw=LW_OUTLINE, zorder=17))
    u0, v0 = project(-0.35 * r_tea, 0.35 * r_tea, -TEA_DEPTH)
    shine = Ellipse((u0, v0), 0.42 * r_tea, 0.42 * r_tea * SIN_E, angle=4, fc='white', alpha=0.45, ec='none', zorder=16)
    ax.add_patch(shine)
    shine.set_clip_path(inside)


def draw_visible(ax, x, y, z, clip):
    """
    Plot a graticule line on the bowl's outer surface, keeping only the part facing the viewer.

    Examples
    --------
    >>> draw_visible(ax, x, y, z, body)

    """
    u, v = project(x, y, z)
    hidden = ~faces_viewer(x, y, z)
    u = np.where(hidden, np.nan, u)
    line, = ax.plot(u, v, color='white', lw=LW_GRID, solid_capstyle='round', zorder=11)
    line.set_clip_path(clip)


def draw_logo(size=4.0):
    """
    The logo on a new figure ``size`` inches wide, without axes.

    Examples
    --------
    >>> fig, ax = draw_logo()

    """
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    draw_plate(ax)
    draw_bowl(ax)
    ax.set_aspect('equal')
    x_min, x_max, y_min, y_max = logo_bounds()
    ax.set_xlim(x_min - 0.05, x_max + 0.05)
    ax.set_ylim(y_min - 0.05, y_max + 0.05)
    ax.axis('off')
    return fig, ax


def logo_bounds():
    """
    The logo's extent in bowl radii, ``(x_min, x_max, y_min, y_max)``, line widths aside.

    The sides are the wider of bowl and plate, the top is the back of the rim and the bottom
    is the front of the plate's underside.

    Examples
    --------
    >>> x_min, x_max, y_min, y_max = logo_bounds()

    """
    half_width = max(PLATE_R, 1.0)
    return -half_width, half_width, -1 - PLATE_T - PLATE_R * SIN_E, SIN_E


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_dir', type=Path, help='directory the logo files are written to')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig, _ = draw_logo()
    for ext in ['svg', 'pdf', 'png']:
        fig.savefig(args.out_dir / f'plotea_logo.{ext}', dpi=300, transparent=True, bbox_inches='tight', metadata=NO_DATE[ext])
    fig.savefig(args.out_dir / 'plotea_logo_64px.png', dpi=64 / 4.0, transparent=True, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
