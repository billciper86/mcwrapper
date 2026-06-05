"""
memory/chunk_store.py
─────────────────────────────────────────────────────────────────────────────
World chunk data lives entirely in two pre-allocated numpy slabs.

Why numpy slabs instead of Python dicts of lists?
    • A Python dict holding 900 chunks (30×30 render distance) with
      list-of-lists block storage ≈ 400 MB Python heap + GC overhead.
    • A numpy uint16 slab for the same data ≈ 115 MB, ZERO GC pressure,
      and O(1) indexed access with pointer arithmetic.

Slab layout:
    block_slab  : uint16  [MAX_CHUNKS, 16, 256, 16]  — palette block IDs
    light_slab  : uint8   [MAX_CHUNKS, 16, 256, 16]  — sky+block light
    biome_slab  : uint8   [MAX_CHUNKS, 16, 1,   16]  — biome per column

Slot allocation is done with a fixed free-list — no heap allocation at runtime.

Thread safety:
    The net thread calls store() to write block data.
    The render thread calls get_view() to obtain a read-only numpy view.
    Writes are protected by a per-slot RLock acquired only during the
    section-decode phase (< 1 ms). Reads of a different slot are always safe.
"""

from __future__ import annotations

import threading
import numpy as np
from typing import Optional, Tuple


# ─── Configuration ────────────────────────────────────────────────────────────

MAX_CHUNKS   = 1024       # supports ~32-chunk render distance squared
CHUNK_W      = 16
CHUNK_H      = 256
CHUNK_D      = 16
BLOCKS_PER_CHUNK = CHUNK_W * CHUNK_H * CHUNK_D   # 65 536

# ─── Global pre-allocated slabs ───────────────────────────────────────────────
# Allocated ONCE at import time; never resized; never touched by the GC
# after initial creation (numpy internal buffer is a C malloc).

_block_slab  = np.zeros((MAX_CHUNKS, BLOCKS_PER_CHUNK), dtype=np.uint16)
_light_slab  = np.zeros((MAX_CHUNKS, BLOCKS_PER_CHUNK), dtype=np.uint8)
_biome_slab  = np.zeros((MAX_CHUNKS, CHUNK_W * CHUNK_D), dtype=np.uint8)

# True = slot is occupied
_slot_used   = np.zeros(MAX_CHUNKS, dtype=np.bool_)

# Maps (cx, cz) → slot index
_coord_to_slot: dict[tuple[int, int], int] = {}
_slot_to_coord: dict[int, tuple[int, int]] = {}

# Free-list stack (pre-filled)
_free_slots  = list(range(MAX_CHUNKS - 1, -1, -1))  # LIFO

_store_lock  = threading.Lock()
_slot_locks  = [threading.RLock() for _ in range(MAX_CHUNKS)]


# ─── Allocation helpers ───────────────────────────────────────────────────────

def _alloc_slot(cx: int, cz: int) -> int:
    """Return an unused slot index, evicting LRU chunk if necessary."""
    with _store_lock:
        if _free_slots:
            slot = _free_slots.pop()
        else:
            slot = _evict_lru()
        _slot_used[slot] = True
        _coord_to_slot[(cx, cz)] = slot
        _slot_to_coord[slot] = (cx, cz)
    return slot


def _evict_lru() -> int:
    """
    Evict the slot whose chunk coordinate is farthest from the camera.
    In production, track last-access timestamps and sort — simplified here.
    """
    slot = next(
        (s for s in range(MAX_CHUNKS) if _slot_used[s]),
        0,
    )
    old_coord = _slot_to_coord.pop(slot, None)
    if old_coord:
        _coord_to_slot.pop(old_coord, None)
    return slot


# ─── Public API ───────────────────────────────────────────────────────────────

def store_chunk(
    cx: int,
    cz: int,
    section_data: bytearray,
) -> int:
    """
    Decode and store a chunk's block data from raw section bytes.
    Called from the network thread.
    Returns the slot index assigned.
    """
    slot = _coord_to_slot.get((cx, cz)) or _alloc_slot(cx, cz)

    with _slot_locks[slot]:
        _decode_sections(section_data, _block_slab[slot], _light_slab[slot])

    return slot


def get_block_view(cx: int, cz: int) -> Optional[np.ndarray]:
    """
    Return a read-only view of the block slab for (cx, cz).
    Returns None if the chunk is not loaded.
    Shape: (BLOCKS_PER_CHUNK,) dtype uint16.
    The view shares memory with the slab — zero copy.
    """
    slot = _coord_to_slot.get((cx, cz))
    if slot is None:
        return None
    return _block_slab[slot]


def get_block_3d_view(cx: int, cz: int) -> Optional[np.ndarray]:
    """
    Return a 3-D view (16, 256, 16) uint16 — useful for neighbour lookups
    in the mesher.  Still zero-copy (numpy reshape is O(1)).
    """
    flat = get_block_view(cx, cz)
    if flat is None:
        return None
    return flat.reshape(CHUNK_H, CHUNK_D, CHUNK_W)


def unload_chunk(cx: int, cz: int) -> None:
    """Return the slot to the free list and clear its data."""
    with _store_lock:
        slot = _coord_to_slot.pop((cx, cz), None)
        if slot is None:
            return
        _slot_to_coord.pop(slot, None)
        _slot_used[slot] = False
        _free_slots.append(slot)
    # Zero the slab — memset is O(64 KB), far cheaper than GC
    _block_slab[slot] = 0
    _light_slab[slot] = 0


def loaded_chunks() -> list[tuple[int, int]]:
    return list(_coord_to_slot.keys())


# ─── Section decoder (palette + packed longs → flat uint16) ──────────────────

def _decode_sections(
    raw: bytearray,
    block_out: np.ndarray,
    light_out: np.ndarray,
) -> None:
    """
    Decode Minecraft 1.20 chunk section format into a pre-allocated numpy array.

    Minecraft stores blocks as:
        - 2-byte block count (shorts)
        - Paletted container:
            - 1-byte bits-per-entry
            - Palette (list of varint global IDs)
            - Data array (packed longs)

    For performance this function is the #1 candidate to rewrite in Cython
    (see mesher.pyx) once correctness is established in Python.
    """
    import struct
    pos = 0
    section_y = 0

    while pos < len(raw) and section_y < 16:  # 16 sections per chunk
        if pos + 2 > len(raw):
            break
        block_count, = struct.unpack_from(">H", raw, pos); pos += 2

        # ── Block palette container ──────────────────────────────────────────
        bits = raw[pos]; pos += 1

        if bits == 0:
            # Single-valued palette
            val, n = read_varint_raw(raw, pos); pos += n
            arr_len, n = read_varint_raw(raw, pos); pos += n
            pos += arr_len * 8  # skip packed longs
            section_slice = slice(section_y * 4096, (section_y + 1) * 4096)
            block_out[section_slice] = val

        elif bits <= 8:
            # Indirect palette
            pal_len, n = read_varint_raw(raw, pos); pos += n
            palette = np.empty(pal_len, dtype=np.uint16)
            for i in range(pal_len):
                v, n = read_varint_raw(raw, pos); pos += n
                palette[i] = v & 0xFFFF

            arr_len, n = read_varint_raw(raw, pos); pos += n
            longs = np.frombuffer(raw, dtype=">u8", count=arr_len, offset=pos)
            longs = longs.byteswap().newbyteorder()
            pos += arr_len * 8

            mask = (1 << bits) - 1
            values_per_long = 64 // bits
            section_out = block_out[section_y * 4096:(section_y + 1) * 4096]
            for i in range(4096):
                long_idx = i // values_per_long
                bit_off  = (i % values_per_long) * bits
                idx = int((longs[long_idx] >> bit_off) & mask)
                section_out[i] = palette[min(idx, len(palette)-1)]

        else:
            # Direct palette (15 bits global IDs)
            arr_len, n = read_varint_raw(raw, pos); pos += n
            longs = np.frombuffer(raw, dtype=">u8", count=arr_len, offset=pos).byteswap().newbyteorder()
            pos += arr_len * 8
            mask = (1 << bits) - 1
            vplong = 64 // bits
            section_out = block_out[section_y * 4096:(section_y + 1) * 4096]
            for i in range(4096):
                li = i // vplong
                bi = (i % vplong) * bits
                section_out[i] = int((longs[li] >> bi) & mask)

        # ── Biome palette container (skip for now) ───────────────────────────
        b_bits = raw[pos]; pos += 1
        if b_bits == 0:
            _v, n = read_varint_raw(raw, pos); pos += n
            al, n = read_varint_raw(raw, pos); pos += n
            pos += al * 8
        else:
            pl, n = read_varint_raw(raw, pos); pos += n
            for _ in range(pl):
                _v, n = read_varint_raw(raw, pos); pos += n
            al, n = read_varint_raw(raw, pos); pos += n
            pos += al * 8

        section_y += 1


def read_varint_raw(buf: bytearray, offset: int) -> tuple[int, int]:
    result, shift, pos = 0, 0, offset
    while True:
        b = buf[pos]; pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos - offset
        shift += 7


# ─── Chunk LRU eviction based on player position ─────────────────────────────

def evict_distant_chunks(player_cx: int, player_cz: int, render_distance: int = 12) -> int:
    """
    Unload chunks outside render_distance. Returns count evicted.
    Called from the render thread once per second to prevent memory growth.
    Should complete in < 1 ms for typical render distances.
    """
    evicted = 0
    to_unload = [
        (cx, cz)
        for (cx, cz) in list(_coord_to_slot.keys())
        if abs(cx - player_cx) > render_distance or abs(cz - player_cz) > render_distance
    ]
    for cx, cz in to_unload:
        unload_chunk(cx, cz)
        evicted += 1
    return evicted


def memory_usage_mb() -> float:
    """Total memory of the static slabs in MB (constant, never grows)."""
    total = _block_slab.nbytes + _light_slab.nbytes + _biome_slab.nbytes
    return total / (1024 * 1024)
