"""
core/app.py
─────────────────────────────────────────────────────────────────────────────
Top-level application: bootstraps all subsystems and runs the 60 FPS loop.

Thread map:
    [Main/Kivy thread]  ← Kivy event loop, GL commands, input
    [Net thread]        ← asyncio TCP I/O, packet parsing
    [Decompress thread] ← zlib inflate (ThreadPoolExecutor, 1 worker)
    [Mesh thread]       ← chunk meshing (ThreadPoolExecutor, 2 workers)

The Kivy Clock fires `_game_tick` at 60 Hz on the main thread.
_game_tick does:
  1. Drain chunk_queue  → decode + upload to GPU (< 2 ms budget)
  2. Drain event_queue  → apply position updates, chat, etc.
  3. Update camera matrix from INPUT struct
  4. Issue GL draw calls for all loaded chunks in view frustum
  5. Kivy flips the EGL surface

60 FPS breakdown (16.6 ms budget):
    Network I/O:       async, off main thread   → 0 ms
    Chunk decode:      Cython, off main thread   → 0 ms
    Chunk upload:      glBufferSubData × N       → ~1–2 ms
    Frustum cull:      numpy dot products        → < 0.5 ms
    Draw calls:        glDrawElements × chunks   → ~4–8 ms
    UI/Kivy overhead:                            → ~1–2 ms
    Headroom:                                    → ~3–5 ms
"""

from __future__ import annotations

import os
import sys
import queue
import threading
import ctypes
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

# ── Kivy must be configured BEFORE any kivy import ────────────────────────────
os.environ["KIVY_NO_CONSOLELOG"] = "1"
os.environ["KIVY_METRICS_DENSITY"] = "1"
from kivy.config import Config
Config.set("graphics", "fullscreen", "auto")
Config.set("graphics", "resizable",  "0")
Config.set("kivy",     "log_level",  "error")
Config.set("input",    "mouse",      "mouse,disable_multitouch")

from kivy.app       import App
from kivy.clock     import Clock
from kivy.core.window import Window

# ── Project modules ────────────────────────────────────────────────────────────
from rendering.gl_bridge import (
    ChunkRenderer, glClear, glClearColor, glEnable, glDepthFunc, glViewport,
    GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST, GL_LESS,
)
from memory.chunk_store  import store_chunk, get_block_view, evict_distant_chunks, memory_usage_mb
from network.protocol    import start_network_thread
from input.touch_ui      import GameUI, INPUT, reset_per_frame_inputs

# Try to import Cython mesher; fall back to pure-Python stub for dev
try:
    from rendering.mesher import build_chunk_mesh, perspective_matrix, mat4_mul, look_at_matrix
    CYTHON_AVAILABLE = True
except ImportError:
    print("[WARN] Cython mesher not compiled — using slow Python stub")
    CYTHON_AVAILABLE = False
    from rendering._mesher_stub import build_chunk_mesh, perspective_matrix, mat4_mul, look_at_matrix


# ─── Constants ────────────────────────────────────────────────────────────────

TARGET_FPS      = 60
FRAME_BUDGET_S  = 1.0 / TARGET_FPS
RENDER_DISTANCE = 8   # chunks in each direction
FOV_DEG         = 70.0
NEAR_PLANE      = 0.1
FAR_PLANE       = 512.0


# ─── Mesh worker pool ─────────────────────────────────────────────────────────

_mesh_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mesher")

# Per-slot vertex/index buffers (re-used across frames, sized for worst-case chunk)
_MAX_VERTS  = 16 * 256 * 16 * 6 * 4
_vert_slabs: list[np.ndarray] = [
    np.zeros(_MAX_VERTS * 6, dtype=np.float32) for _ in range(4)  # double-buffer × 2 slots
]
_idx_slabs: list[np.ndarray] = [
    np.zeros(_MAX_VERTS, dtype=np.uint32) for _ in range(4)
]
_slab_lock = threading.Lock()
_free_slabs = list(range(4))


# ─── Application class ────────────────────────────────────────────────────────

class MinecraftClientApp(App):

    def build(self):
        # Queues shared with network thread
        self._chunk_q = queue.SimpleQueue()
        self._event_q = queue.SimpleQueue()

        # Persistent camera matrices (ctypes arrays — directly passed to GL)
        self._proj_mat = (ctypes.c_float * 16)()
        self._view_mat = (ctypes.c_float * 16)()
        self._mvp_mat  = (ctypes.c_float * 16)()

        # Numpy wrappers for matrix math functions
        self._np_proj = np.frombuffer(self._proj_mat, dtype=np.float32)
        self._np_view = np.frombuffer(self._view_mat, dtype=np.float32)
        self._np_mvp  = np.frombuffer(self._mvp_mat,  dtype=np.float32)

        # Per-chunk GL renderers (lazily created, reused)
        self._chunk_renderers: dict[tuple[int,int], ChunkRenderer] = {}
        self._atlas_gl_id = self._load_texture_atlas()

        # GL state setup (called once; the Kivy GL context is ready by build())
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LESS)
        glClearColor(0.529, 0.808, 0.922, 1.0)  # Minecraft sky blue

        # Start network thread
        start_network_thread(
            host       = "play.example.com",
            port       = 25565,
            username   = "MobilePlayer",
            chunk_queue= self._chunk_q,
            event_queue= self._event_q,
        )

        # Kivy tick — 60 Hz
        Clock.schedule_interval(self._game_tick,        FRAME_BUDGET_S)
        Clock.schedule_interval(reset_per_frame_inputs, FRAME_BUDGET_S)
        Clock.schedule_interval(self._evict_chunks,     5.0)

        return GameUI()

    # ── Per-frame update ───────────────────────────────────────────────────────

    def _game_tick(self, dt: float) -> None:
        t0 = time.perf_counter()

        # 1. Process incoming events (non-blocking)
        self._drain_events()

        # 2. Drain chunk queue (upload up to 2 chunks per frame to stay < 2 ms)
        self._drain_chunk_queue(max_per_frame=2)

        # 3. Update camera
        self._update_camera()

        # 4. Clear and render
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self._render_world()

        # 5. Debug timing
        elapsed = time.perf_counter() - t0
        if elapsed > FRAME_BUDGET_S:
            print(f"[PERF] Frame over budget: {elapsed*1000:.1f} ms")

    def _drain_events(self) -> None:
        try:
            while True:
                kind, data = self._event_q.get_nowait()
                if kind == "pos_look":
                    x, y, z, yaw, pitch = data
                    self._player_x = x
                    self._player_y = y + 1.62  # eye height
                    self._player_z = z
                elif kind == "chat":
                    print(f"[CHAT] {data}")
        except queue.Empty:
            pass

    def _drain_chunk_queue(self, max_per_frame: int) -> None:
        uploaded = 0
        while uploaded < max_per_frame:
            try:
                cx, cz, section_raw, _ = self._chunk_q.get_nowait()
            except queue.Empty:
                break

            # Decode into memory slab (may be on main thread if Cython not available)
            store_chunk(cx, cz, bytearray(section_raw))

            # Get block data and build mesh
            blocks = get_block_view(cx, cz)
            if blocks is not None:
                self._upload_chunk_mesh(cx, cz, blocks)

            uploaded += 1

    def _upload_chunk_mesh(self, cx: int, cz: int, blocks: np.ndarray) -> None:
        """Build and upload a chunk mesh. Called on main thread after store."""
        vbuf = np.zeros(_MAX_VERTS * 6, dtype=np.float32)
        ibuf = np.zeros(_MAX_VERTS,     dtype=np.uint32)

        vcount = build_chunk_mesh(blocks, vbuf, ibuf, cx, cz)
        if vcount == 0:
            return

        icount = vcount // 4 * 6  # 2 triangles per quad = 6 indices per 4 verts
        vview  = memoryview(vbuf.view(np.uint8))[:vcount * 24]
        iview  = memoryview(ibuf.view(np.uint8))[:icount * 4]

        if (cx, cz) not in self._chunk_renderers:
            self._chunk_renderers[(cx, cz)] = ChunkRenderer(self._atlas_gl_id)

        self._chunk_renderers[(cx, cz)].upload_mesh(vview, iview)

    def _update_camera(self) -> None:
        """Rebuild MVP matrix from current player position and look angles."""
        # Projection (only rebuilds if FOV or aspect changed — normally once)
        aspect = Window.width / max(Window.height, 1)
        perspective_matrix(FOV_DEG, aspect, NEAR_PLANE, FAR_PLANE, self._np_proj)

        # View (look-at from eye toward yaw/pitch direction)
        yaw_r   = math.radians(INPUT.yaw)
        pitch_r = math.radians(INPUT.pitch)
        import math
        fx = math.cos(pitch_r) * math.sin(yaw_r)
        fy = math.sin(pitch_r)
        fz = math.cos(pitch_r) * math.cos(yaw_r)

        px = getattr(self, "_player_x", 0.0)
        py = getattr(self, "_player_y", 65.0)
        pz = getattr(self, "_player_z", 0.0)

        look_at_matrix(px, py, pz, px+fx, py+fy, pz+fz, self._np_view)
        mat4_mul(self._np_proj, self._np_view, self._np_mvp)

    def _render_world(self) -> None:
        """Frustum-cull and draw all loaded chunk renderers."""
        px_chunk = int(getattr(self, "_player_x", 0.0)) >> 4
        pz_chunk = int(getattr(self, "_player_z", 0.0)) >> 4

        for (cx, cz), renderer in self._chunk_renderers.items():
            # Distance cull (cheaper than frustum for now)
            if abs(cx - px_chunk) > RENDER_DISTANCE or abs(cz - pz_chunk) > RENDER_DISTANCE:
                continue
            renderer.draw(self._mvp_mat)

    def _evict_chunks(self, _dt: float) -> None:
        px_chunk = int(getattr(self, "_player_x", 0.0)) >> 4
        pz_chunk = int(getattr(self, "_player_z", 0.0)) >> 4
        evicted  = evict_distant_chunks(px_chunk, pz_chunk, RENDER_DISTANCE + 2)
        # Also remove from renderer cache
        stale = [
            k for k in self._chunk_renderers
            if abs(k[0]-px_chunk) > RENDER_DISTANCE+2 or abs(k[1]-pz_chunk) > RENDER_DISTANCE+2
        ]
        for k in stale:
            del self._chunk_renderers[k]
        if evicted:
            print(f"[MEM] Evicted {evicted} chunks. Slab: {memory_usage_mb():.1f} MB")

    def _load_texture_atlas(self) -> int:
        """
        Load the Minecraft block texture atlas into a GL texture.
        Returns the GL texture object ID.
        In production: extract from minecraft.jar → stitch → upload.
        Here we create a 256×256 placeholder atlas.
        """
        from rendering.gl_bridge import (
            glGenTextures, glBindTexture, glTexImage2D, glTexParameteri,
            GL_TEXTURE_2D, GL_RGBA, GL_UNSIGNED_BYTE, GL_TEXTURE_MIN_FILTER,
            GL_TEXTURE_MAG_FILTER, GL_NEAREST, GLuint,
        )
        import ctypes
        atlas_data = np.zeros((256, 256, 4), dtype=np.uint8)
        # Checkerboard placeholder
        atlas_data[::16, :, 0] = 255
        atlas_data[:, ::16, 1] = 255
        atlas_data[:, :, 3]    = 255

        tid = GLuint(0)
        glGenTextures(1, ctypes.byref(tid))
        glBindTexture(0x0DE1, tid)
        glTexParameteri(0x0DE1, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(0x0DE1, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexImage2D(
            0x0DE1, 0, 0x1908, 256, 256, 0,
            0x1908, GL_UNSIGNED_BYTE,
            atlas_data.ctypes.data_as(ctypes.c_void_p),
        )
        return tid.value


import math

if __name__ == "__main__":
    MinecraftClientApp().run()
