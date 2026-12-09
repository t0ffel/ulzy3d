"""Clasps: the two pieces that close a Chain into a ring.

Every clasp adds two pieces to the flat, printed chain:
  start -- hinged to the first link: its body ends at x1 (outer knuckles there)
           and its free end, the mouth, faces -x.
  end   -- hinged to the last link: middle knuckle at x0, body runs toward +x.
Closing the bracelet brings the start piece's mouth to REACH past the end
piece's left edge (closed()): the ring's hinge-line length is then
LINKS * PITCH + span().

A clasp is a Clasp subclass; Chain(section, clasp=SomeClasp) builds it with the
chain. Parameters are class attributes (subclass to change them); values that
depend on the chain's width are set in derive(), which runs once the chain is
sized. Sizing (reach, length) must not depend on the width.

  BoxClasp    -- snap box: a two-prong tongue clicks into a box, release by
                 pinching the barbs through the box's side windows.
  ToggleClasp -- T-bar toggle: a rigid T drops into a roofed pocket of the ring
                 from the wrist side; tension and the roof hold it.
  LatchClasp  -- fold-over latch: a lever with a two-prong fork folds down into
                 the catch; diamond teeth snap into grooves. Lift to release.
"""
import math

from build123d import Box, Polygon, Pos, Rot, extrude

from .grid import rects


class Clasp:
    NAMES = ("start", "end")   # piece names: start piece, end piece
    LABEL = "clasp"
    SEGMENTS = 1               # rigid segments the closed clasp adds to the worn ring
    PULL_SLACK = 0.5           # mm, pulling the closed clasp apart this far must collide

    def __init__(self, chain):
        self.c = chain

    # ------------------------------------------------------ sizing (no width)

    def reach(self):
        """End piece's left edge -> start piece's mouth, when closed."""
        raise NotImplementedError

    def length(self):
        """Start piece body length along the chain (mouth -> hinge edge)."""
        raise NotImplementedError

    def span(self):
        """Closed-ring hinge-line length the clasp adds on top of LINKS * PITCH."""
        return self.reach() + self.length() + 2 * self.c.D

    def derive(self):
        """Width-dependent values; called once the chain's W is known."""

    # ---------------------------------------------------------- geometry

    def start(self, x1):
        raise NotImplementedError

    def end(self, x0):
        raise NotImplementedError

    def closed(self, pieces):
        """(start, end) with the start piece moved to where it sits when closed."""
        c = self.c
        return Pos(c.LINKS * c.PITCH + self.span(), 0, 0) * pieces[0], pieces[-1]

    def diamond(self, x0, x1, y, z, half):
        """Prism along x whose cross-section is a square turned 45 deg (half-diagonal
        `half`), centred on (y, z). Its sloped faces print without support."""
        s = half * math.sqrt(2)
        return Pos((x0 + x1) / 2, y, z) * Rot(45, 0, 0) * Box(x1 - x0, s, s)


class BoxClasp(Clasp):
    """Snap box (all PLA, printed in place with the chain).

    box    -- hinged to the first link; a sleeve open at its end and its
              underside, with a window in each side wall.
    tongue -- hinged to the last link; a fork of two prongs with outward
              barbs. Push it into the box: the prongs flex inward (in the print
              plane, so PLA layers are not loaded) and the barbs click into the
              windows. The barb tips sit flush with the outside of the box, so
              pinching both windows with two fingers releases it; then pull.
    """
    NAMES = ("box", "tongue")
    LABEL = "box + tongue"

    BOX_LEN = 21.0         # mm, box length (chain direction); long box -> long, gentle prongs
    SIDE_WALL = 1.2        # mm, box side walls
    END_WALL = 1.2         # mm, box closed end
    CAV_TOP = 2.3          # mm, cavity height (open underside); roof is CAV_TOP..T
    FIT = 0.2              # mm, clearance tongue <-> cavity (sides and top)
    NECK = 2.0             # mm, full-thickness plate between tongue hinge and tongue
    ROOT = 2.5             # mm, solid tongue before the fork
    PRONG_W = 1.3          # mm, prong width (stiffness of the snap)
    BARB_LEN = 2.5         # mm, barb ramp length
    BARB_Z = (1.0, 2.0)    # mm, barb z-range (window holds it vertically too)
    WIN_BOTTOM = 0.9       # mm, window starts here: solid strip below it in the box side
    RELIEF = 0.6           # mm, ornament engraving depth on the top roof (3 layers at 0.2 mm)
    ROOF_MIN = 0.6         # mm, minimum solid roof kept between cavity ceiling and relief floor

    def __init__(self, chain):
        super().__init__(chain)
        # barb height = prong deflection when snapping; the tip is flush with the
        # box outside, so pressing both windows releases
        self.BARB_H = self.FIT + self.SIDE_WALL
        self.CAV_L = self.BOX_LEN - self.END_WALL           # cavity length
        self.TONGUE_T = self.CAV_TOP - self.FIT
        self.TONGUE_L = self.CAV_L - 0.3
        self.BARB_X = self.TONGUE_L - 0.4 - self.BARB_LEN   # catch face, from box mouth when closed
        self.WIN_X = (self.BARB_X - 0.15, self.BARB_X + self.BARB_LEN + 0.3)
        self.WIN_Z = (self.WIN_BOTTOM, self.CAV_TOP)        # window z-range in the side walls

    def reach(self):
        return self.NECK

    def length(self):
        return self.BOX_LEN

    def derive(self):
        self.CAV_W = self.c.W - 2 * self.SIDE_WALL          # cavity width
        self.TONGUE_W = self.CAV_W - 2 * self.FIT

    def relief_cut(self, x0, x1):
        """Engrave the '.' void cells of the chain's ornament section into the box
        roof so the closed box reads as another link rather than a blank block."""
        c = self.c
        depth = min(self.RELIEF, c.T - self.CAV_TOP - self.ROOF_MIN)
        mx, my = (x1 - x0) / c.NCOLS, c.MODULE
        if depth <= c.CHAMFER + 0.05 or min(mx, my) < 1.2:
            return None
        voids = ["".join("#" if ch == "." else "." for ch in row) for row in c.SECTION]
        blocks = rects(voids)
        if not blocks:
            return None
        rim = max(self.SIDE_WALL, 1.25)
        x_lo, x_hi = x0 + rim, x1 - max(self.END_WALL, 1.25)
        y_lo, y_hi = rim, c.W - rim
        cuts = []
        for k, h, col, n in blocks:
            bx0, bx1 = max(x_lo, x0 + col * mx), min(x_hi, x0 + (col + n) * mx)
            by0, by1 = max(y_lo, c.W - (k + h) * my), min(y_hi, c.W - k * my)
            if bx1 - bx0 > 0.4 and by1 - by0 > 0.4:
                cuts.append(c.box(bx0, bx1, by0, by1, c.T - depth, c.T + 1))
        return cuts[0].fuse(*cuts[1:]) if cuts else None

    def start(self, x1):
        """Box ending at x1 (right edge, hinged to the first link); mouth faces -x."""
        c = self.c
        x0, W = x1 - self.BOX_LEN, c.W
        b = c.box(x0, x1, 0, W, 0, c.T)
        b -= c.box(x0 - 1, x0 + self.CAV_L, self.SIDE_WALL, W - self.SIDE_WALL, -1, self.CAV_TOP)
        b -= c.box(x0 + self.WIN_X[0], x0 + self.WIN_X[1], -1, W + 1, *self.WIN_Z)
        cut = self.relief_cut(x0, x1)
        if cut is not None:
            b -= cut
        return c.soften((b + c.outer_knuckles(x1)).clean())

    def barb(self, x_catch, y_edge, side):
        """Ramp barb on a prong edge: vertical catch face at x_catch, standing
        BARB_H proud of the edge, ramping back to it over BARB_LEN toward +x.
        Its root runs back through the prong, so it fuses to it by volume."""
        e, s, x1 = y_edge, side, x_catch + self.BARB_LEN
        root = e - s * self.PRONG_W
        plan = Polygon((x_catch, root), (x_catch, e + s * self.BARB_H), (x1, e), (x1, root),
                       align=None)
        b = extrude(plan, self.BARB_Z[1] - self.BARB_Z[0], dir=(0, 0, 1))
        return Pos(0, 0, self.BARB_Z[0]) * b

    def end(self, x0, barbs=True, squeeze=0.0):
        """Tongue starting at x0 (left edge, hinged to the last link).

        squeeze moves each prong (with its barb) inward by that many mm -- a rigid
        approximation of the prongs flexing, used to simulate snapping the clasp.
        """
        c = self.c
        YC, TW, TT = c.YC, self.TONGUE_W, self.TONGUE_T
        t = c.box(x0, x0 + self.NECK, 0, c.W, 0, c.T)
        m = x0 + self.NECK  # meets the box mouth when closed
        # root and prongs start at x0, inside the neck (and the root): they fuse
        # by overlapping volume, never by touching faces
        t += c.box(x0, m + self.ROOT, YC - TW / 2, YC + TW / 2, 0, TT)
        for side in (+1, -1):
            edge = YC + side * TW / 2
            prong = c.box(x0, m + self.TONGUE_L,
                          *sorted((edge, edge - side * self.PRONG_W)), 0, TT)
            if barbs:
                prong += self.barb(m + self.BARB_X, edge, side)
            t += Pos(0, -side * squeeze, 0) * prong
        return c.soften((t + c.middle_knuckle(x0)).clean())


class ToggleClasp(Clasp):
    """T-bar toggle (all PLA, printed in place with the chain).

    ring   -- hinged to the first link; a pocket open on the underside: a stem
              channel through the end wall, then a chamber across the band. The
              roof over the chamber is cut back to two lips along the side walls,
              leaving a window over the bar.
    toggle -- hinged to the last link; neck, stem and a rigid crossbar (a T).

    Closing: from the underside (wrist side) the T goes up into the pocket, stem
    into the channel, bar into the chamber. Pulled along the chain the bar bears
    on the end wall; the lips and the channel roof stop it going out the top, and
    when worn (window outward) the ring's curvature presses it up against them.
    Release: slacken the bracelet and push the bar down through the window.
    Nothing flexes, so nothing fatigues.
    """
    NAMES = ("ring", "toggle")
    LABEL = "ring + toggle"

    NECK = 2.0             # mm, full-thickness plate between toggle hinge and stem
    END_WALL = 1.6         # mm, ring wall the bar pulls against (stem channel through it)
    SIDE_WALL = 1.2        # mm, ring side walls along the chamber
    BACK = 3.0             # mm, solid ring between chamber and hinge
    ROOF_Z = 2.6           # mm, pocket height; roof (lips, channel roof) is ROOF_Z..T
    LIP = 1.2              # mm, roof lip width over each end of the bar
    FIT = 0.2              # mm, clearance toggle <-> pocket
    STEM_W = 3.2           # mm, stem width
    BAR_W = 3.0            # mm, crossbar size along the chain
    CHAMBER_SLACK = 0.4    # mm, extra chamber length behind the bar (room to tilt it in)

    def __init__(self, chain):
        super().__init__(chain)
        self.BAR_T = self.ROOF_Z - self.FIT                  # stem and bar height
        self.CHANNEL_W = self.STEM_W + 2 * self.FIT
        self.CHAMBER_L = self.BAR_W + 2 * self.FIT + self.CHAMBER_SLACK
        self.BAR_X = self.END_WALL + self.FIT                # bar's near face, from the mouth

    def reach(self):
        return self.NECK

    def length(self):
        return self.END_WALL + self.CHAMBER_L + self.BACK

    def derive(self):
        W = self.c.W
        self.CHAMBER_Y = (self.SIDE_WALL, W - self.SIDE_WALL)
        self.BAR_Y = (self.SIDE_WALL + self.FIT, W - self.SIDE_WALL - self.FIT)
        self.WIN_Y = (self.SIDE_WALL + self.LIP, W - self.SIDE_WALL - self.LIP)

    def start(self, x1):
        """Ring ending at x1 (right edge, hinged to the first link); mouth faces -x."""
        c = self.c
        x0 = x1 - self.length()
        ch = x0 + self.END_WALL                              # chamber start
        r = c.box(x0, x1, 0, c.W, 0, c.T)
        r -= c.box(x0 - 1, ch + 0.1, c.YC - self.CHANNEL_W / 2, c.YC + self.CHANNEL_W / 2,
                   -1, self.ROOF_Z)                          # stem channel
        r -= c.box(ch, ch + self.CHAMBER_L, *self.CHAMBER_Y, -1, self.ROOF_Z)  # chamber
        r -= c.box(ch, ch + self.CHAMBER_L, *self.WIN_Y, -1, c.T + 1)          # window
        return c.soften((r + c.outer_knuckles(x1)).clean())

    def end(self, x0):
        """Toggle starting at x0 (left edge, hinged to the last link)."""
        c = self.c
        t = c.box(x0, x0 + self.NECK, 0, c.W, 0, c.T)
        m = x0 + self.NECK                                   # meets the ring mouth when closed
        b = m + self.BAR_X
        # stem runs from inside the neck through the bar: fused by overlap
        t += c.box(x0, b + self.BAR_W, c.YC - self.STEM_W / 2, c.YC + self.STEM_W / 2, 0, self.BAR_T)
        t += c.box(b, b + self.BAR_W, *self.BAR_Y, 0, self.BAR_T)
        return c.soften((t + c.middle_knuckle(x0)).clean())


class LatchClasp(Clasp):
    """Fold-over latch (all PLA, printed in place with the chain).

    catch -- hinged to the first link; a pocket through it, open at the mouth,
             with a 45-degree diamond groove along each side wall.
    lever -- hinged to the last link; a full-width root, then a fork of two
             prongs, each with a diamond tooth on its outer edge near the tip.

    Closing: fold the lever down into the catch. The teeth ride over the groove
    lips, flexing the prongs inward (in the print plane, so PLA layers are not
    loaded), and snap into the grooves. Pulled along the chain the teeth bear on
    the grooves' ends. Release: lift the lever's end; the 45-degree faces cam the
    prongs in again. Works with either face of the bracelet outward.
    """
    NAMES = ("catch", "lever")
    LABEL = "catch + lever"

    ROOT = 2.0             # mm, full-thickness lever plate between hinge and fork
    MOUTH_GAP = 0.6        # mm, lever root <-> catch mouth when closed: room to fold
    PRONG_W = 1.4          # mm, prong width (stiffness of the snap)
    PRONG_L = 11.0         # mm, root -> prong tip; long prongs -> gentle flex
    TOOTH = 0.8            # mm, tooth height out of the prong edge (half-diagonal)
    TOOTH_L = 3.0          # mm, tooth length along the prong, ending at the tip
    FIT = 0.2              # mm, clearance prong <-> pocket wall, tooth <-> groove ends
    GROOVE_GAP = 0.3       # mm, groove half-diagonal minus tooth's (0.21 mm normal clearance)
    TIP_GAP = 0.8          # mm, prong tip <-> pocket end when closed
    SIDE_WALL = 1.2        # mm, catch side wall behind the groove
    BACK = 3.0             # mm, solid catch between pocket and hinge

    def __init__(self, chain):
        super().__init__(chain)
        self.GROOVE_H = self.TOOTH + self.GROOVE_GAP          # groove half-diagonal
        self.POCKET_L = self.PRONG_L - self.MOUTH_GAP + self.TIP_GAP
        self.TOOTH_X = self.PRONG_L - self.TOOTH_L            # tooth's near face, from the root

    def reach(self):
        return self.ROOT + self.MOUTH_GAP

    def length(self):
        return self.POCKET_L + self.BACK

    def derive(self):
        self.FORK_W = self.c.W - 2 * (self.SIDE_WALL + self.GROOVE_H)

    def start(self, x1):
        """Catch ending at x1 (right edge, hinged to the first link); mouth faces -x."""
        c = self.c
        x0 = x1 - self.length()
        root = x0 - self.MOUTH_GAP                           # where the lever root ends, closed
        pw = self.FORK_W / 2 + self.FIT
        k = c.box(x0, x1, 0, c.W, 0, c.T)
        k -= c.box(x0 - 1, x0 + self.POCKET_L, c.YC - pw, c.YC + pw, -1, c.T + 1)
        g0, g1 = root + self.TOOTH_X - self.FIT, x0 + self.POCKET_L
        for side in (+1, -1):
            k -= self.diamond(g0, g1, c.YC + side * self.FORK_W / 2, c.ZC, self.GROOVE_H)
        return c.soften((k + c.outer_knuckles(x1)).clean())

    def end(self, x0, teeth=True, squeeze=0.0):
        """Lever starting at x0 (left edge, hinged to the last link).

        squeeze moves each prong (with its tooth) inward by that many mm -- a rigid
        approximation of the prongs flexing, used to simulate snapping the latch.
        """
        c = self.c
        t = c.box(x0, x0 + self.ROOT, 0, c.W, 0, c.T)
        m = x0 + self.ROOT
        for side in (+1, -1):
            edge = c.YC + side * self.FORK_W / 2
            # from x0, inside the root plate: fused by overlap
            prong = c.box(x0, m + self.PRONG_L, *sorted((edge, edge - side * self.PRONG_W)),
                          0, c.T)
            if teeth:
                prong += self.diamond(m + self.TOOTH_X, m + self.PRONG_L, edge, c.ZC, self.TOOTH)
            t += Pos(0, -side * squeeze, 0) * prong
        return c.soften((t + c.middle_knuckle(x0)).clean())

    def hinge_x(self):
        """Lever hinge axis x (last link <-> lever), flat chain."""
        return self.c.LINKS * self.c.PITCH - self.c.D
