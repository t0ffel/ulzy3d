"""Clasps: the two pieces that close a Chain into a ring, composed from joint primitives.

Every clasp adds two pieces to the flat, printed chain:
  start -- hinged to the first link: its body ends at x1 (outer knuckles there)
           and its free end, the mouth, faces -x.
  end   -- hinged to the last link: middle knuckle at x0, body runs toward +x.
Closing the bracelet brings the start piece's mouth to REACH past the end
piece's left edge (closed()): the ring's hinge-line length is then
LINKS * PITCH + span().

Each clasp composes one or more joint primitives from `joints/` and exposes
them via `clasp.joints()` so mechanical simulation runs automatically:

  BoxClasp    -- CantileverSnap + RampBarb (linear push-in snap box with relief)
  ToggleClasp -- TBarJoint (rigid T-bar dropped into a lip-roofed pocket)
  LatchClasp  -- CantileverSnap + DiamondDetent (fold-over camming latch)
"""
import math
from dataclasses import dataclass

from manifold3d import JoinType, Manifold, OpType

from .grid import rects
from .joints import CantileverSnap, DiamondDetent, RampBarb, RevoluteHinge, TBarJoint, box
from .joints.solids import bounds, rod_y

CHAMFER_STEP = 0.05    # mm, a chamfer is built in steps this tall: a tenth of the finest layer
SLICE_IN = 1e-3        # mm, the outline is read this far inside the top and bottom faces


def chamfer_cut(part: Manifold, z: float, size: float, top: bool) -> Manifold:
    """What to take off `part` to chamfer, at 45 deg and `size` deep, the outline of its flat face
    at height z (its top face if `top`, else its bottom), in steps CHAMFER_STEP tall. Each step
    is that outline set in by the chamfer's depth at the step's middle height, so the steps
    take off the volume a straight chamfer does. Only walls standing upright through the
    chamfer's height are cut true: anything bulging out beyond the face's outline there would
    be cut away with it (guard it, see Frame.soften)."""
    face = part.slice(z - SLICE_IN if top else z + SLICE_IN)
    n = max(1, math.ceil(size / CHAMFER_STEP - 1e-9))
    h = size / n
    beyond = face.offset(0.1, JoinType.Miter)         # past the walls: no coplanar faces
    steps = []
    for k in range(n):                                 # step k is k steps from the face
        inset = size - (k + 0.5) * h                   # at the face the most, then less
        ring = beyond - face.offset(-inset, JoinType.Miter)
        out = 1.0 if k == 0 else 0.0                   # the step at the face runs out past it
        z0 = z - (k + 1) * h if top else z + k * h - out
        steps.append(ring.extrude(h + out).translate((0, 0, z0)))
    return Manifold.batch_boolean(steps, OpType.Add)


@dataclass(frozen=True)
class Frame:
    """The sized cross-section every piece of a chain shares: all a clasp knows about its chain."""
    W: float                   # mm, width (y)
    MODULE: float              # mm, ornament grid cell size
    SECTION: tuple[str, ...]   # ornament grid of a link
    hinge: RevoluteHinge
    CHAMFER: float             # mm, on the top outline
    BED_CHAMFER: float         # mm, on the bottom outline

    @property
    def T(self):
        """Thickness."""
        return self.hinge.thickness

    @property
    def YC(self):
        """Mid-width."""
        return self.W / 2

    @property
    def ZC(self):
        """Hinge axis height."""
        return self.hinge.zc

    def outer_knuckles(self, x_edge):
        """Two outer knuckles on the right edge of a full-width piece, joined by the pin."""
        return self.hinge.outer_knuckles(x_edge, self.W)

    def middle_knuckle(self, x_edge):
        """Middle knuckle on the left edge of a full-width piece, with clearance hole."""
        return self.hinge.middle_knuckle(x_edge, self.W)

    def soften(self, part, axes=()):
        """Chamfer the edges of a piece's top outline (CHAMFER) and bottom outline
        (BED_CHAMFER, smaller: thin strokes keep their grip on the bed). Only
        removes material, so clearances can only grow.

        The whole outline of the top face and of the bottom face is chamfered, holes and
        engraving included. Horizontal edges at intermediate heights (tongue/prong tops,
        barbs, windows) sit inside other pieces when worn and are deliberately left sharp.

        Nothing within a knuckle's radius of the hinge axes at x in `axes` is touched: a
        knuckle meets top and bottom at an obtuse angle, so there is nothing to soften, and a
        chamfer there would leave a near-flat lip on the first layer."""
        z0, z1 = bounds(part)[2::3]
        cut = (chamfer_cut(part, z1, self.CHAMFER, top=True)
               + chamfer_cut(part, z0, self.BED_CHAMFER, top=False))
        if axes:
            r = self.hinge.knuckle_r + 0.01
            cut -= Manifold.batch_boolean([rod_y(x, self.ZC, -1, self.W + 1, r) for x in axes],
                                          OpType.Add)
        return part - cut


class Clasp:
    """Built from a Frame, complete after __init__. The chain is sized around the clasp's
    length before that Frame exists, so reach() and length() are classmethods: they may
    use class constants only."""
    NAMES = ("start", "end")   # piece names: start piece, end piece
    LABEL = "clasp"
    SEGMENTS = 1               # rigid segments the closed clasp adds to the worn ring
    PULL_SLACK = 0.5           # mm, pulling the closed clasp apart this far must collide

    diamond = staticmethod(DiamondDetent.prism)

    def __init__(self, frame):
        self.frame = frame

    # ------------------------------------------------------ sizing (no width)

    @classmethod
    def reach(cls):
        """End piece's left edge -> start piece's mouth, when closed."""
        raise NotImplementedError

    @classmethod
    def length(cls):
        """Start piece body length along the chain (mouth -> hinge edge)."""
        raise NotImplementedError

    # ---------------------------------------------------------- geometry

    def start(self, x1):
        raise NotImplementedError

    def end(self, x0):
        raise NotImplementedError

    def joints(self, name, x_end, closed):
        """Bound joint primitives for this clasp, called `name`.

        x_end: left edge of the end piece in the chain. closed: function returning the
        closed (start, end) pieces; call it only when a joint resolves, it builds geometry."""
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

    def __init__(self, frame):
        super().__init__(frame)
        self.BARB_H = self.FIT + self.SIDE_WALL
        self.CAV_L = self.BOX_LEN - self.END_WALL
        self.TONGUE_T = self.CAV_TOP - self.FIT
        self.TONGUE_L = self.CAV_L - 0.3
        self.BARB_X = self.TONGUE_L - 0.4 - self.BARB_LEN
        self.WIN_X = (self.BARB_X - 0.15, self.BARB_X + self.BARB_LEN + 0.3)
        self.WIN_Z = (self.WIN_BOTTOM, self.CAV_TOP)
        self.CAV_W = frame.W - 2 * self.SIDE_WALL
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
        self._end_cache = {}

    @classmethod
    def reach(cls):
        return cls.NECK

    @classmethod
    def length(cls):
        return cls.BOX_LEN

    def relief_cut(self, x0, x1):
        """Engrave the '.' void cells of the chain's ornament section into the box
        roof so the closed box reads as another link rather than a blank block."""
        f = self.frame
        depth = min(self.RELIEF, f.T - self.CAV_TOP - self.ROOF_MIN)
        mx, my = (x1 - x0) / len(f.SECTION[0]), f.MODULE
        if depth <= f.CHAMFER + 0.05 or min(mx, my) < 1.2:
            return None
        voids = ["".join("#" if ch == "." else "." for ch in row) for row in f.SECTION]
        blocks = rects(voids)
        if not blocks:
            return None
        rim = max(self.SIDE_WALL, 1.25)
        x_lo, x_hi = x0 + rim, x1 - max(self.END_WALL, 1.25)
        y_lo, y_hi = rim, f.W - rim
        cuts = []
        for k, h, col, n in blocks:
            bx0, bx1 = max(x_lo, x0 + col * mx), min(x_hi, x0 + (col + n) * mx)
            by0, by1 = max(y_lo, f.W - (k + h) * my), min(y_hi, f.W - k * my)
            if bx1 - bx0 > 0.4 and by1 - by0 > 0.4:
                cuts.append(box(bx0, bx1, by0, by1, f.T - depth, f.T + 1))
        return Manifold.batch_boolean(cuts, OpType.Add) if cuts else None

    def start(self, x1):
        """Box ending at x1 (right edge, hinged to the first link); mouth faces -x."""
        f = self.frame
        x0, W = x1 - self.BOX_LEN, f.W
        b = box(x0, x1, 0, W, 0, f.T)
        b -= box(x0 - 1, x0 + self.CAV_L, self.SIDE_WALL, W - self.SIDE_WALL, -1, self.CAV_TOP)
        b -= box(x0 + self.WIN_X[0], x0 + self.WIN_X[1], -1, W + 1, *self.WIN_Z)
        cut = self.relief_cut(x0, x1)
        if cut is not None:
            b -= cut
        return f.soften(b + f.outer_knuckles(x1), [x1 + f.hinge.d])

    def barb(self, x_catch, y_edge, side):
        """Ramp barb on a prong edge at `x_catch`."""
        return self.barb_profile.barb(x_catch, y_edge, side)

    def end(self, x0, barbs=True, squeeze=0.0):
        """Tongue starting at x0 (left edge, hinged to the last link)."""
        key = (round(x0, 6), bool(barbs), round(squeeze, 6))
        if key in self._end_cache:
            return self._end_cache[key]
        f = self.frame
        YC, TW, TT = f.YC, self.TONGUE_W, self.TONGUE_T
        t = box(x0, x0 + self.NECK, 0, f.W, 0, f.T)
        m = x0 + self.NECK
        t += box(x0, m + self.ROOT, YC - TW / 2, YC + TW / 2, 0, TT)
        tooth_fn = (lambda side, edge: self.barb_profile.barb(m + self.BARB_X, edge, side)) if barbs else None
        t += self.snap.fork(x0, m, YC, z0=0.0, tooth_fn=tooth_fn, squeeze=squeeze)
        res = f.soften(t + f.middle_knuckle(x0), [x0 - f.hinge.d])
        self._end_cache[key] = res
        return res

    def insertion_trajectory(self):
        return CantileverSnap.linear_trajectory(self.TONGUE_L + 0.5, step=0.25)

    def joints(self, name, x_end, closed):
        def resolve():
            box_closed, _ = closed()
            prong_fn = lambda sq: self.end(x_end, squeeze=sq)
            return (
                ({"catch": box_closed, "prong": prong_fn(0.0)}, self.insertion_trajectory()),
                {
                    "prong_fn": prong_fn,
                    "release_squeeze": self.BARB_H,
                    "retain_offsets": [(self.PULL_SLACK, 0.0, 0.0),
                                       (0.0, 0.0, -0.4),
                                       (0.0, 0.0, 0.4)],
                },
            )

        return [self.snap.bind(name=name, resolve=resolve)]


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

    def __init__(self, frame):
        super().__init__(frame)
        self.BAR_T = self.ROOF_Z - self.FIT
        self.CHANNEL_W = self.STEM_W + 2 * self.FIT
        self.CHAMBER_L = self.chamber_l()
        self.BAR_X = self.END_WALL + self.FIT
        self.tbar = TBarJoint(
            thickness=frame.T,
            width=frame.W,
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

    @classmethod
    def chamber_l(cls):
        """Crossbar chamber length along the chain."""
        return cls.BAR_W + 2 * cls.FIT + cls.CHAMBER_SLACK

    @classmethod
    def reach(cls):
        return cls.NECK

    @classmethod
    def length(cls):
        return cls.END_WALL + cls.chamber_l() + cls.BACK

    def start(self, x1):
        """Ring ending at x1 (right edge, hinged to the first link); mouth faces -x."""
        f = self.frame
        x0 = x1 - self.length()
        r = self.tbar.cut_pocket(box(x0, x1, 0, f.W, 0, f.T), x0)
        return f.soften(r + f.outer_knuckles(x1), [x1 + f.hinge.d])

    def end(self, x0):
        """Toggle starting at x0 (left edge, hinged to the last link)."""
        f = self.frame
        t = box(x0, x0 + self.NECK, 0, f.W, 0, f.T)
        t += self.tbar.build_tbar(x0, x0 + self.NECK)
        return f.soften(t + f.middle_knuckle(x0), [x0 - f.hinge.d])

    def joints(self, name, x_end, closed):
        def resolve():
            ring_closed, toggle_closed = closed()
            return ({"pocket": ring_closed, "bar": toggle_closed},), {"x_mouth_closed": x_end + self.NECK}

        return [self.tbar.bind(name=name, resolve=resolve)]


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

    def __init__(self, frame):
        super().__init__(frame)
        self.detent = DiamondDetent(
            tooth_h=self.TOOTH,
            groove_gap=self.GROOVE_GAP,
            length=self.TOOTH_L,
            fit=self.FIT,
            thickness=frame.T,
        )
        self.GROOVE_H = self.detent.groove_h
        self.POCKET_L = self.pocket_l()
        self.TOOTH_X = self.PRONG_L - self.TOOTH_L
        self.FORK_W = frame.W - 2 * (self.SIDE_WALL + self.GROOVE_H)
        self.snap = CantileverSnap(
            prong_w=self.PRONG_W,
            prong_l=self.PRONG_L,
            prong_t=frame.T,
            outer_w=self.FORK_W,
            deflection=self.TOOTH,
            lever=self.TOOTH_X + self.TOOTH_L / 2,
            fit=self.FIT,
            detent=self.detent,
            pull_slack=self.PULL_SLACK,
        )
        self._end_cache = {}

    @classmethod
    def pocket_l(cls):
        """Catch pocket length, mouth -> pocket end."""
        return cls.PRONG_L - cls.MOUTH_GAP + cls.TIP_GAP

    @classmethod
    def reach(cls):
        return cls.ROOT + cls.MOUTH_GAP

    @classmethod
    def length(cls):
        return cls.pocket_l() + cls.BACK

    def start(self, x1):
        """Catch ending at x1 (right edge, hinged to the first link); mouth faces -x."""
        f = self.frame
        x0 = x1 - self.length()
        root = x0 - self.MOUTH_GAP
        pw = self.FORK_W / 2 + self.FIT
        k = box(x0, x1, 0, f.W, 0, f.T)
        k -= box(x0 - 1, x0 + self.POCKET_L, f.YC - pw, f.YC + pw, -1, f.T + 1)
        g0, g1 = root + self.TOOTH_X - self.FIT, x0 + self.POCKET_L
        for side in (+1, -1):
            k -= self.detent.groove(g0, g1, f.YC + side * self.FORK_W / 2, f.ZC)
        return f.soften(k + f.outer_knuckles(x1), [x1 + f.hinge.d])

    def end(self, x0, teeth=True, squeeze=0.0):
        """Lever starting at x0 (left edge, hinged to the last link)."""
        key = (round(x0, 6), bool(teeth), round(squeeze, 6))
        if key in self._end_cache:
            return self._end_cache[key]
        f = self.frame
        t = box(x0, x0 + self.ROOT, 0, f.W, 0, f.T)
        m = x0 + self.ROOT
        tooth_fn = (lambda side, edge: self.detent.tooth(m + self.TOOTH_X, edge, f.ZC)) if teeth else None
        t += self.snap.fork(x0, m, f.YC, z0=0.0, tooth_fn=tooth_fn, squeeze=squeeze)
        res = f.soften(t + f.middle_knuckle(x0), [x0 - f.hinge.d])
        self._end_cache[key] = res
        return res

    def fold_trajectory(self, x_end):
        """Lever (left edge x_end) folding about its hinge to the last link."""
        return CantileverSnap.fold_trajectory(x_end - self.frame.hinge.d, self.frame.ZC)

    def joints(self, name, x_end, closed):
        def resolve():
            catch_closed, _ = closed()
            prong_fn = lambda sq: self.end(x_end, squeeze=sq)
            return (
                ({"catch": catch_closed, "prong": prong_fn(0.0)}, self.fold_trajectory(x_end)),
                {
                    "prong_fn": prong_fn,
                    "squeeze_limit": self.TOOTH + 0.2,
                    "release_squeeze": self.TOOTH,
                    "retain_offsets": [(self.PULL_SLACK, 0.0, 0.0),
                                       (0.0, 0.0, -0.4),
                                       (0.0, 0.0, 0.4)],
                },
            )

        return [self.snap.bind(name=name, resolve=resolve)]
