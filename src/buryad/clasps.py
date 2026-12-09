"""Clasps: the two pieces that close a Chain into a ring, composed from joint primitives.

Every clasp adds two pieces to the flat, printed chain:
  start -- hinged to the first link: its body ends at x1 (outer knuckles there)
           and its free end, the mouth, faces -x.
  end   -- hinged to the last link: middle knuckle at x0, body runs toward +x.
Closing the bracelet brings the start piece's mouth to REACH past the end
piece's left edge (closed()): the ring's hinge-line length is then
LINKS * PITCH + span().

Each clasp composes one or more joint primitives from `joints.py` and exposes
them via `clasp.joints()` so mechanical simulation runs automatically:

  BoxClasp    -- CantileverSnap + RampBarb (linear push-in snap box with relief)
  ToggleClasp -- TBarJoint (rigid T-bar dropped into a lip-roofed pocket)
  LatchClasp  -- CantileverSnap + DiamondDetent (fold-over camming latch)
"""
from build123d import Pos

from .grid import rects
from .joints import CantileverSnap, DiamondDetent, RampBarb, TBarJoint, box


class Clasp:
    NAMES = ("start", "end")   # piece names: start piece, end piece
    LABEL = "clasp"
    SEGMENTS = 1               # rigid segments the closed clasp adds to the worn ring
    PULL_SLACK = 0.5           # mm, pulling the closed clasp apart this far must collide

    diamond = staticmethod(DiamondDetent.prism)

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
        """Width-dependent values and joint primitives; called once the chain's W is known."""

    # ---------------------------------------------------------- geometry

    def start(self, x1):
        raise NotImplementedError

    def end(self, x0):
        raise NotImplementedError

    def closed(self, pieces):
        """(start, end) with the start piece moved to where it sits when closed."""
        c = self.c
        return Pos(c.LINKS * c.PITCH + self.span(), 0, 0) * pieces[0], pieces[-1]

    def joints(self):
        """Bound joint primitives for this clasp."""
        return []


class BoxClasp(Clasp):
    """Snap box (`CantileverSnap` + `RampBarb`, all PLA, printed in place with the chain).

    box    -- hinged to the first link; a sleeve open at its end and its
              underside, with a window in each side wall.
    tongue -- hinged to the last link; a two-prong cantilever fork with outward
              ramp barbs that click into the windows and release when pinched.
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
        self.BARB_H = self.FIT + self.SIDE_WALL
        self.CAV_L = self.BOX_LEN - self.END_WALL
        self.TONGUE_T = self.CAV_TOP - self.FIT
        self.TONGUE_L = self.CAV_L - 0.3
        self.BARB_X = self.TONGUE_L - 0.4 - self.BARB_LEN
        self.WIN_X = (self.BARB_X - 0.15, self.BARB_X + self.BARB_LEN + 0.3)
        self.WIN_Z = (self.WIN_BOTTOM, self.CAV_TOP)
        self._end_cache = {}

    def reach(self):
        return self.NECK

    def length(self):
        return self.BOX_LEN

    def derive(self):
        self.CAV_W = self.c.W - 2 * self.SIDE_WALL
        self.TONGUE_W = self.CAV_W - 2 * self.FIT
        self.barb_profile = RampBarb(
            height=self.BARB_H,
            length=self.BARB_LEN,
            z_range=self.BARB_Z,
            prong_w=self.PRONG_W,
            fit=self.FIT,
        )
        self.snap = CantileverSnap(
            prong_w=self.PRONG_W,
            prong_l=self.TONGUE_L,
            prong_t=self.TONGUE_T,
            outer_w=self.TONGUE_W,
            deflection=self.BARB_H,
            lever=self.BARB_X - self.ROOT,
            fit=self.FIT,
            detent=self.barb_profile,
            pull_slack=self.PULL_SLACK,
        )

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
                cuts.append(box(bx0, bx1, by0, by1, c.T - depth, c.T + 1))
        return cuts[0].fuse(*cuts[1:]) if cuts else None

    def start(self, x1):
        """Box ending at x1 (right edge, hinged to the first link); mouth faces -x."""
        c = self.c
        x0, W = x1 - self.BOX_LEN, c.W
        b = box(x0, x1, 0, W, 0, c.T)
        b -= box(x0 - 1, x0 + self.CAV_L, self.SIDE_WALL, W - self.SIDE_WALL, -1, self.CAV_TOP)
        b -= box(x0 + self.WIN_X[0], x0 + self.WIN_X[1], -1, W + 1, *self.WIN_Z)
        cut = self.relief_cut(x0, x1)
        if cut is not None:
            b -= cut
        return c.soften((b + c.outer_knuckles(x1)).clean())

    def barb(self, x_catch, y_edge, side):
        """Ramp barb on a prong edge at `x_catch`."""
        return self.barb_profile.barb(x_catch, y_edge, side)

    def end(self, x0, barbs=True, squeeze=0.0):
        """Tongue starting at x0 (left edge, hinged to the last link)."""
        key = (round(x0, 6), bool(barbs), round(squeeze, 6))
        if key in self._end_cache:
            return self._end_cache[key]
        c = self.c
        YC, TW, TT = c.YC, self.TONGUE_W, self.TONGUE_T
        t = box(x0, x0 + self.NECK, 0, c.W, 0, c.T)
        m = x0 + self.NECK
        t += box(x0, m + self.ROOT, YC - TW / 2, YC + TW / 2, 0, TT)
        tooth_fn = (lambda side, edge: self.barb_profile.barb(m + self.BARB_X, edge, side)) if barbs else None
        t += self.snap.fork(x0, m, YC, z0=0.0, tooth_fn=tooth_fn, squeeze=squeeze)
        res = c.soften((t + c.middle_knuckle(x0)).clean())
        self._end_cache[key] = res
        return res

    def insertion_trajectory(self):
        return CantileverSnap.linear_trajectory(self.TONGUE_L + 0.5, step=0.25)

    def joints(self):
        c = self.c
        end_x0 = c.hinge_axes()[-1] + c.D

        def resolve():
            box_closed, _ = self.closed(c._pieces)
            return (
                (box_closed, lambda sq: self.end(end_x0, squeeze=sq), self.insertion_trajectory()),
                {
                    "release_squeeze": self.BARB_H,
                    "retain_offsets": [(self.PULL_SLACK, 0.0, 0.0),
                                       (0.0, 0.0, -0.4),
                                       (0.0, 0.0, 0.4)],
                },
            )

        return [self.snap.bind(name=f"{c.name}/clasp({self.LABEL})", resolve=resolve)]


class ToggleClasp(Clasp):
    """T-bar toggle (`TBarJoint`, all PLA, printed in place with the chain).

    ring   -- hinged to the first link; underside pocket with end-wall stem channel,
              crossbar chamber, roof lips, and top release window.
    toggle -- hinged to the last link; neck, stem, and rigid crossbar (a T).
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
        self.BAR_T = self.ROOF_Z - self.FIT
        self.CHANNEL_W = self.STEM_W + 2 * self.FIT
        self.CHAMBER_L = self.BAR_W + 2 * self.FIT + self.CHAMBER_SLACK
        self.BAR_X = self.END_WALL + self.FIT

    def reach(self):
        return self.NECK

    def length(self):
        return self.END_WALL + self.CHAMBER_L + self.BACK

    def derive(self):
        self.tbar = TBarJoint(
            thickness=self.c.T,
            width=self.c.W,
            end_wall=self.END_WALL,
            side_wall=self.SIDE_WALL,
            roof_z=self.ROOF_Z,
            lip=self.LIP,
            fit=self.FIT,
            stem_w=self.STEM_W,
            bar_w=self.BAR_W,
            chamber_slack=self.CHAMBER_SLACK,
            pull_slack=self.PULL_SLACK,
        )
        self.CHAMBER_Y = self.tbar.chamber_y
        self.BAR_Y = self.tbar.bar_y
        self.WIN_Y = self.tbar.win_y

    def start(self, x1):
        """Ring ending at x1 (right edge, hinged to the first link); mouth faces -x."""
        c = self.c
        x0 = x1 - self.length()
        r = self.tbar.cut_pocket(box(x0, x1, 0, c.W, 0, c.T), x0)
        return c.soften((r + c.outer_knuckles(x1)).clean())

    def end(self, x0):
        """Toggle starting at x0 (left edge, hinged to the last link)."""
        c = self.c
        t = box(x0, x0 + self.NECK, 0, c.W, 0, c.T)
        t += self.tbar.build_tbar(x0, x0 + self.NECK)
        return c.soften((t + c.middle_knuckle(x0)).clean())

    def joints(self):
        c = self.c

        def resolve():
            ring_closed, toggle_closed = self.closed(c._pieces)
            x_mouth = c.hinge_axes()[-1] + c.D + self.NECK
            return (ring_closed, toggle_closed), {"x_mouth_closed": x_mouth}

        return [self.tbar.bind(name=f"{c.name}/clasp({self.LABEL})", resolve=resolve)]


class LatchClasp(Clasp):
    """Fold-over latch (`CantileverSnap` + `DiamondDetent`, all PLA, printed in place).

    catch -- hinged to the first link; a pocket through it, open at the mouth,
             with a 45-degree diamond groove along each side wall.
    lever -- hinged to the last link; a full-width root, then a two-prong fork
             with outward diamond teeth that cam inward on folding and lifting.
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
        self.detent = DiamondDetent(
            tooth_h=self.TOOTH,
            groove_gap=self.GROOVE_GAP,
            length=self.TOOTH_L,
            fit=self.FIT,
            thickness=chain.T,
        )
        self.GROOVE_H = self.detent.groove_h
        self.POCKET_L = self.PRONG_L - self.MOUTH_GAP + self.TIP_GAP
        self.TOOTH_X = self.PRONG_L - self.TOOTH_L
        self._end_cache = {}

    def reach(self):
        return self.ROOT + self.MOUTH_GAP

    def length(self):
        return self.POCKET_L + self.BACK

    def derive(self):
        self.FORK_W = self.c.W - 2 * (self.SIDE_WALL + self.GROOVE_H)
        self.snap = CantileverSnap(
            prong_w=self.PRONG_W,
            prong_l=self.PRONG_L,
            prong_t=self.c.T,
            outer_w=self.FORK_W,
            deflection=self.TOOTH,
            lever=self.TOOTH_X + self.TOOTH_L / 2,
            fit=self.FIT,
            detent=self.detent,
            pull_slack=self.PULL_SLACK,
        )

    def start(self, x1):
        """Catch ending at x1 (right edge, hinged to the first link); mouth faces -x."""
        c = self.c
        x0 = x1 - self.length()
        root = x0 - self.MOUTH_GAP
        pw = self.FORK_W / 2 + self.FIT
        k = box(x0, x1, 0, c.W, 0, c.T)
        k -= box(x0 - 1, x0 + self.POCKET_L, c.YC - pw, c.YC + pw, -1, c.T + 1)
        g0, g1 = root + self.TOOTH_X - self.FIT, x0 + self.POCKET_L
        for side in (+1, -1):
            k -= self.detent.groove(g0, g1, c.YC + side * self.FORK_W / 2, c.ZC)
        return c.soften((k + c.outer_knuckles(x1)).clean())

    def end(self, x0, teeth=True, squeeze=0.0):
        """Lever starting at x0 (left edge, hinged to the last link)."""
        key = (round(x0, 6), bool(teeth), round(squeeze, 6))
        if key in self._end_cache:
            return self._end_cache[key]
        c = self.c
        t = box(x0, x0 + self.ROOT, 0, c.W, 0, c.T)
        m = x0 + self.ROOT
        tooth_fn = (lambda side, edge: self.detent.tooth(m + self.TOOTH_X, edge, c.ZC)) if teeth else None
        t += self.snap.fork(x0, m, c.YC, z0=0.0, tooth_fn=tooth_fn, squeeze=squeeze)
        res = c.soften((t + c.middle_knuckle(x0)).clean())
        self._end_cache[key] = res
        return res

    def hinge_x(self):
        """Lever hinge axis x (last link <-> lever), flat chain."""
        return self.c.LINKS * self.c.PITCH - self.c.D

    def fold_trajectory(self):
        return CantileverSnap.fold_trajectory(self.hinge_x(), self.c.ZC)

    def joints(self):
        c = self.c
        end_x0 = c.hinge_axes()[-1] + c.D

        def resolve():
            catch_closed, _ = self.closed(c._pieces)
            return (
                (catch_closed, lambda sq: self.end(end_x0, squeeze=sq), self.fold_trajectory()),
                {
                    "squeeze_limit": self.TOOTH + 0.2,
                    "release_squeeze": self.TOOTH,
                    "retain_offsets": [(self.PULL_SLACK, 0.0, 0.0),
                                       (0.0, 0.0, -0.4),
                                       (0.0, 0.0, 0.4)],
                },
            )

        return [self.snap.bind(name=f"{c.name}/clasp({self.LABEL})", resolve=resolve)]
