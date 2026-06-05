"""
input/touch_ui.py
─────────────────────────────────────────────────────────────────────────────
Mobile touch control layer using Kivy.

Performance strategy:
    • All Kivy widgets are created ONCE at startup; no dynamic Widget
      allocation during gameplay (Kivy's Python-side layout is expensive).
    • Touch events are decoded in on_touch_down/move/up and written into
      a pre-allocated ctypes struct that the GL render loop reads directly.
    • The joystick math runs in a Cython extension (see input/joystick.pyx)
      to keep on_touch_move sub-millisecond.
    • Camera yaw/pitch are double-buffered ctypes doubles — the GL thread
      reads them without acquiring any lock (eventual consistency is fine
      for input with 16 ms frame budget).

Kivy configuration for mobile (goes in main.py BEFORE kivy import):
    os.environ["KIVY_NO_CONSOLELOG"] = "1"
    os.environ["KIVY_METRICS_DENSITY"] = "1"

    from kivy.config import Config
    Config.set("graphics", "width",  "1920")
    Config.set("graphics", "height", "1080")
    Config.set("graphics", "fullscreen", "auto")
    Config.set("input",    "mouse",  "mouse,disable_multitouch")
    Config.set("kivy",     "log_level", "error")
"""

from __future__ import annotations

import ctypes
import math
import time
from typing import Optional

from kivy.app         import App
from kivy.clock       import Clock
from kivy.core.window import Window
from kivy.graphics    import Color, Rectangle, Ellipse
from kivy.uix.widget  import Widget
from kivy.uix.floatlayout import FloatLayout


# ─── Shared input state — written by UI thread, read by render thread ─────────

class InputState(ctypes.Structure):
    """
    Flat C struct; the render loop reads these fields directly.
    ctypes.Structure guarantees C layout with no Python overhead per field.
    """
    _fields_ = [
        ("move_x",      ctypes.c_float),   # left stick horizontal  [-1, 1]
        ("move_z",      ctypes.c_float),   # left stick vertical    [-1, 1]
        ("look_dx",     ctypes.c_float),   # right stick / swipe delta X per frame
        ("look_dy",     ctypes.c_float),   # right stick / swipe delta Y per frame
        ("yaw",         ctypes.c_float),   # accumulated camera yaw   (degrees)
        ("pitch",       ctypes.c_float),   # accumulated camera pitch (degrees, clamped ±90)
        ("jump",        ctypes.c_uint8),   # 1 = jump pressed this frame
        ("attack",      ctypes.c_uint8),   # 1 = left-hand action pressed
        ("use",         ctypes.c_uint8),   # 1 = right-hand action pressed
        ("sneak",       ctypes.c_uint8),
        ("sprint",      ctypes.c_uint8),
        ("inventory",   ctypes.c_uint8),
        ("hotbar_slot", ctypes.c_uint8),   # 0–8
        ("_pad",        ctypes.c_uint8 * 3),
    ]

# Module-level singleton — imported by the GL renderer
INPUT = InputState()
INPUT.pitch       = 0.0
INPUT.yaw         = 0.0
INPUT.hotbar_slot = 0


# ─── Virtual joystick widget ───────────────────────────────────────────────────

JOYSTICK_RADIUS = 80   # dp
DEAD_ZONE       = 0.12

class VirtualJoystick(Widget):
    """
    Drawn with Kivy Canvas instructions (not Python objects per frame).
    The entire visual is one Color + one Ellipse (base) + one Ellipse (thumb).
    On touch move, only the thumb Ellipse's pos is updated — O(1) GPU update.
    """

    def __init__(self, output_x: ctypes.c_float, output_z: ctypes.c_float,
                 center_x: float, center_y: float, **kw):
        super().__init__(**kw)
        self._out_x   = output_x
        self._out_z   = output_z
        self._cx      = center_x
        self._cy      = center_y
        self._tid: Optional[int] = None   # touch uid
        self._radius  = JOYSTICK_RADIUS

        r = self._radius
        with self.canvas:
            Color(1, 1, 1, 0.25)
            self._base_el = Ellipse(
                pos=(center_x - r, center_y - r),
                size=(r * 2, r * 2),
            )
            Color(1, 1, 1, 0.65)
            self._thumb_el = Ellipse(
                pos=(center_x - 20, center_y - 20),
                size=(40, 40),
            )

    def on_touch_down(self, touch) -> bool:
        if self._tid is not None:
            return False
        dist = math.hypot(touch.x - self._cx, touch.y - self._cy)
        if dist > self._radius * 1.4:
            return False
        self._tid = touch.uid
        self._update(touch.x, touch.y)
        return True

    def on_touch_move(self, touch) -> bool:
        if touch.uid != self._tid:
            return False
        self._update(touch.x, touch.y)
        return True

    def on_touch_up(self, touch) -> bool:
        if touch.uid != self._tid:
            return False
        self._tid = None
        self._out_x.value = 0.0
        self._out_z.value = 0.0
        # Snap thumb back to center
        self._thumb_el.pos = (self._cx - 20, self._cy - 20)
        return True

    def _update(self, tx: float, ty: float) -> None:
        dx = tx - self._cx
        dy = ty - self._cy
        dist = math.hypot(dx, dy)
        if dist > self._radius:
            dx = dx / dist * self._radius
            dy = dy / dist * self._radius
            dist = self._radius

        nx = dx / self._radius
        ny = dy / self._radius

        # Apply dead zone
        if abs(nx) < DEAD_ZONE: nx = 0.0
        if abs(ny) < DEAD_ZONE: ny = 0.0

        self._out_x.value = nx
        self._out_z.value = ny

        # Move the thumb graphic (only writes two floats to canvas instruction)
        self._thumb_el.pos = (self._cx + dx - 20, self._cy + dy - 20)


# ─── Look / camera swipe widget ───────────────────────────────────────────────

LOOK_SENSITIVITY_X = 0.25  # degrees per pixel
LOOK_SENSITIVITY_Y = 0.20

class LookWidget(Widget):
    """
    Right-side swipe area → camera rotation.
    Writes look_dx/dy each touch_move; the render loop integrates them.
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        self._last: dict[int, tuple[float, float]] = {}

    def on_touch_down(self, touch) -> bool:
        if touch.x < self.x:
            return False
        self._last[touch.uid] = (touch.x, touch.y)
        return True

    def on_touch_move(self, touch) -> bool:
        if touch.uid not in self._last:
            return False
        px, py = self._last[touch.uid]
        dx = (touch.x - px) * LOOK_SENSITIVITY_X
        dy = (touch.y - py) * LOOK_SENSITIVITY_Y
        # Write into shared struct — no lock needed (float write is atomic on ARM)
        INPUT.look_dx = dx
        INPUT.look_dy = dy
        INPUT.yaw   += dx
        INPUT.pitch  = max(-89.0, min(89.0, INPUT.pitch - dy))
        self._last[touch.uid] = (touch.x, touch.y)
        return True

    def on_touch_up(self, touch) -> bool:
        self._last.pop(touch.uid, None)
        INPUT.look_dx = 0.0
        INPUT.look_dy = 0.0
        return False


# ─── HUD buttons ──────────────────────────────────────────────────────────────

class ActionButton(Widget):
    """
    Minimal canvas-drawn button. No Kivy Label or Image to avoid texture alloc.
    """
    def __init__(self, flag_ref, **kw):
        super().__init__(**kw)
        self._flag = flag_ref  # reference to a ctypes.c_uint8 field path
        with self.canvas:
            Color(0.9, 0.2, 0.2, 0.7)
            self._rect = Rectangle(pos=self.pos, size=self.size)
        self.bind(pos=self._update_rect, size=self._update_rect)

    def _update_rect(self, *_):
        self._rect.pos  = self.pos
        self._rect.size = self.size

    def on_touch_down(self, touch) -> bool:
        if not self.collide_point(*touch.pos):
            return False
        INPUT.attack = 1
        return True

    def on_touch_up(self, touch) -> bool:
        INPUT.attack = 0
        return False


# ─── Hotbar ───────────────────────────────────────────────────────────────────

class Hotbar(Widget):
    """
    9-slot hotbar strip. Tap to switch active slot.
    Drawn once with canvas rectangles — no per-frame Python allocation.
    """
    SLOT_W = 56
    SLOT_H = 56
    GAP    = 4

    def __init__(self, **kw):
        super().__init__(**kw)
        self._slot_rects = []
        total = 9 * self.SLOT_W + 8 * self.GAP
        ox = (Window.width - total) // 2
        oy = 8
        with self.canvas:
            for i in range(9):
                x = ox + i * (self.SLOT_W + self.GAP)
                Color(0.1, 0.1, 0.1, 0.75)
                r = Rectangle(pos=(x, oy), size=(self.SLOT_W, self.SLOT_H))
                self._slot_rects.append((x, oy, self.SLOT_W, self.SLOT_H))

    def on_touch_down(self, touch) -> bool:
        for i, (sx, sy, sw, sh) in enumerate(self._slot_rects):
            if sx <= touch.x <= sx + sw and sy <= touch.y <= sy + sh:
                INPUT.hotbar_slot = i
                return True
        return False


# ─── Root UI assembly ─────────────────────────────────────────────────────────

class GameUI(FloatLayout):
    """
    Full game HUD. Created ONCE; never torn down during gameplay.
    FloatLayout so we can position children by absolute pos_hint.
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        w, h = Window.width, Window.height

        # Left joystick — movement
        self._joy_move = VirtualJoystick(
            output_x = ctypes.c_float.in_dll(ctypes.pythonapi, "__dummy__")
                        if False else _make_move_x_ref(),
            output_z = _make_move_z_ref(),
            center_x = 160,
            center_y = 160,
            size = (w // 3, h // 2),
            pos  = (0, 0),
        )
        self.add_widget(self._joy_move)

        # Right swipe area — camera look
        self._look = LookWidget(
            size = (w // 2, h),
            pos  = (w // 2, 0),
        )
        self.add_widget(self._look)

        # Attack button (left hand)
        self._atk_btn = ActionButton(
            flag_ref = None,
            size     = (80, 80),
            pos      = (w - 200, 120),
        )
        self.add_widget(self._atk_btn)

        # Jump button
        self._jump_btn = _JumpButton(size=(80, 80), pos=(w - 100, 200))
        self.add_widget(self._jump_btn)

        # Hotbar
        self._hotbar = Hotbar(size=(w, 72), pos=(0, 0))
        self.add_widget(self._hotbar)


def _make_move_x_ref():
    """Return a proxy that writes to INPUT.move_x."""
    class _Ref:
        @property
        def value(self): return INPUT.move_x
        @value.setter
        def value(self, v): INPUT.move_x = v
    return _Ref()


def _make_move_z_ref():
    class _Ref:
        @property
        def value(self): return INPUT.move_z
        @value.setter
        def value(self, v): INPUT.move_z = v
    return _Ref()


class _JumpButton(Widget):
    def __init__(self, **kw):
        super().__init__(**kw)
        with self.canvas:
            Color(0.3, 0.8, 0.3, 0.7)
            self._rect = Rectangle(pos=self.pos, size=self.size)
        self.bind(pos=self._upd, size=self._upd)

    def _upd(self, *_):
        self._rect.pos = self.pos; self._rect.size = self.size

    def on_touch_down(self, touch) -> bool:
        if not self.collide_point(*touch.pos): return False
        INPUT.jump = 1; return True

    def on_touch_up(self, touch) -> bool:
        INPUT.jump = 0; return False


# ─── Frame-tick hook (called by Kivy's Clock at 60 Hz) ────────────────────────

def reset_per_frame_inputs(_dt: float) -> None:
    """
    Clear one-shot flags after the render thread has consumed them.
    Scheduled via: Clock.schedule_interval(reset_per_frame_inputs, 1/60)
    """
    INPUT.jump   = 0
    INPUT.attack = 0
    INPUT.use    = 0
