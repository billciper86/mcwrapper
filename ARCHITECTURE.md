# Minecraft Java Edition Mobile Wrapper — Architecture Blueprint

## Overview

A lightweight, maximum-performance Python client that proxies connections to
existing Minecraft Java Edition servers and renders the world on Android/iOS.

```
┌─────────────────────────────────────────────────────────────────────────┐
│  MINECRAFT JAVA SERVER (unmodified)                                     │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │ TCP / Minecraft Protocol 1.20.x
                    ┌────────────▼────────────────────────────────┐
                    │         NETWORK THREAD (asyncio)            │
                    │  ┌─────────────────────────────────────┐    │
                    │  │  RingBuffer (4 MB bytearray)        │    │
                    │  │  PacketReader (zero-copy slices)    │    │
                    │  │  PacketWriter (scratch bytearray)   │    │
                    │  │  zlib inflate → ThreadPoolExecutor  │    │
                    │  └──────────────┬──────────────────────┘    │
                    └─────────────────│────────────────────────────┘
                                      │ chunk_queue / event_queue
                    ┌─────────────────▼────────────────────────────┐
                    │         MAIN / RENDER THREAD (Kivy)          │
                    │                                              │
                    │  ┌──────────────────────────────────────┐   │
                    │  │  ChunkStore (numpy slabs, no GC)     │   │
                    │  │  [uint16: 1024×65536] ~115 MB fixed  │   │
                    │  └──────────┬───────────────────────────┘   │
                    │             │ memoryview (zero-copy)         │
                    │  ┌──────────▼───────────────────────────┐   │
                    │  │  Cython Mesher (GIL released)        │   │
                    │  │  Face culling → packed float32 verts │   │
                    │  └──────────┬───────────────────────────┘   │
                    │             │ numpy memoryview              │
                    │  ┌──────────▼───────────────────────────┐   │
                    │  │  GL Bridge (ctypes → libGLESv3.so)   │   │
                    │  │  glBufferSubData (zero CPU copy)     │   │
                    │  │  glDrawElements (1 call/chunk)       │   │
                    │  └──────────────────────────────────────┘   │
                    │                                              │
                    │  ┌──────────────────────────────────────┐   │
                    │  │  Kivy GameUI (created once, static)  │   │
                    │  │  InputState (ctypes struct, no GC)   │   │
                    │  └──────────────────────────────────────┘   │
                    └──────────────────────────────────────────────┘
```

---

## Module Reference

| File | Role | Native boundary |
|---|---|---|
| `rendering/gl_bridge.py` | ctypes → OpenGL ES 3.0 | **NATIVE** — every call crosses into `libGLESv3.so` |
| `rendering/mesher.pyx` | Face-culling mesher + matrix math | **NATIVE** — Cython compiles to C, GIL released |
| `network/protocol.py` | Async TCP + Minecraft packet codec | Python asyncio; zlib via C extension |
| `memory/chunk_store.py` | Pre-allocated numpy chunk storage | numpy C buffer — no GC after init |
| `input/touch_ui.py` | Kivy touch → ctypes InputState | Kivy GL canvas; ctypes struct I/O |
| `core/app.py` | 60 Hz game loop | Orchestrator |
| `build/setup_cython.py` | Cython build configuration | — |

---

## 1. High-Performance Rendering Bridge

### Why ctypes over cffi or SWIG?

| Approach | Overhead/call | Compile step | GIL behaviour |
|---|---|---|---|
| ctypes | ~200 ns | None | Released for duration |
| cffi (ABI) | ~150 ns | None | Released for duration |
| Cython cdef | ~5–20 ns | Required | Fully controllable |
| Raw C extension | ~5 ns | Required | Fully controllable |

For the GL hot path (thousands of calls per frame), Cython `cdef` functions
are preferred. ctypes is used for the GL function wrappers because:
- No compile step at development time
- On Android/iOS the GL driver is a system .so — ctypes loads it directly
- The per-call overhead (200 ns × 500 calls = 0.1 ms) is acceptable

### Zero-copy GPU upload path

```
Chunk block data  →  Cython mesher (GIL released)  →  numpy float32 slab
                                                              │
                                                    memoryview(no copy)
                                                              │
                                                    glBufferSubData
                                                    (DMA transfer to GPU)
```

**Never do this (creates Python objects, hits GC):**
```python
# BAD: list comprehension allocates ~500 KB of Python floats per chunk
verts = [x for block in chunk for face in block.faces for v in face.verts]
gl.BufferData(verts)
```

**Do this instead:**
```python
# GOOD: pre-allocated numpy slab, zero Python allocation
vcount = mesher.build_chunk_mesh(blocks, vert_slab, idx_slab, cx, cz)
vbo.upload_full(memoryview(vert_slab.view(np.uint8))[:vcount * 24])
```

---

## 2. Network Architecture

### Packet flow (inbound)

```
TCP socket → asyncio.StreamReader → RingBuffer (bytearray)
    → VarInt length framing → bytearray slice
    → [if compressed] run_in_executor(zlib.decompress)
    → PacketReader.read_* → chunk_queue.put_nowait()
```

### Why a ring buffer over asyncio.Queue?

`asyncio.Queue` creates a Python `deque` entry (object allocation) per enqueue.
For 20 packets/second this is negligible, but for chunk data (up to 100 chunks
on login) it becomes measurable. The ring buffer:
- **Pre-allocated** at connection start: zero GC pressure
- **O(1) write/read**: pointer arithmetic, no memory allocation
- **memoryview slices**: downstream code reads without copying

### Keep the event loop tight

```python
# CORRECT: yield control every iteration
async def _recv_loop(self):
    while connected:
        raw = await self._reader.read(65536)  # suspends here
        self._ring.write_bytes(raw)
        await self._drain_ring()              # synchronous parse

# WRONG: blocks event loop, delays keep-alive
async def _recv_loop_bad(self):
    while connected:
        raw = await self._reader.read(1)  # 1 byte at a time → terrible
        ...
```

---

## 3. Memory Management

### Why numpy slabs beat Python objects

For 900 chunks (30-chunk render distance):

| Storage | Memory | GC objects | Access latency |
|---|---|---|---|
| dict of lists | ~400 MB | ~59 million | O(1) + GC pauses |
| numpy uint16 slab | ~115 MB | 2 (the ndarray + buffer) | O(1), cache-friendly |

### Avoiding GC pauses

GC pauses occur when Python's cyclic collector runs. Strategies:

1. **Pre-allocate everything at startup** — no `new` objects in the hot path
2. **Use `ctypes.Structure` for shared state** — C structs, invisible to GC
3. **Use `bytearray` not `bytes`** — mutable, can be updated in-place
4. **Tune GC thresholds** (optional):
   ```python
   import gc
   gc.set_threshold(10000, 10, 10)  # less frequent gen-2 collection
   ```
4. **`gc.freeze()`** after startup — freeze all long-lived objects so GC
   skips them during collection passes:
   ```python
   # After all module-level objects are created:
   import gc
   gc.collect()
   gc.freeze()   # Python 3.7+ — objects before this point are never scanned
   ```

### Memory budget for 12-chunk render distance

| Component | Size |
|---|---|
| Block slab (1024 chunks × 65536 × 2B) | 128 MB |
| Light slab (1024 chunks × 65536 × 1B) | 64 MB |
| GPU VBOs (8 chunks × 6 MB each) | 48 MB |
| Network ring buffer | 4 MB |
| Python interpreter + Kivy | ~50 MB |
| **Total** | **~294 MB** |

This fits comfortably on any device with ≥ 1 GB RAM.

---

## 4. Input System

### Why ctypes.Structure over Kivy properties

Kivy's observable properties trigger Python callback chains on every write.
For touch move at 120 Hz:
- Kivy property: ~5000 Python function calls/second
- ctypes struct field write: ~120 C memory writes/second (40× less work)

### Touch latency

Android's touch event latency is ~8–16 ms at the OS level — irreducible.
Our Kivy on_touch_move handler runs in ~0.05 ms, adding negligible overhead.

---

## 5. Where to Offload to Native (Decision Matrix)

| Task | Python OK? | Native required when... |
|---|---|---|
| GL function calls | ✅ (ctypes) | Never — ctypes is fast enough |
| Chunk meshing | ❌ in CPython | **Always** — use Cython; 100× speedup |
| Packet VarInt decode | ✅ (< 1 µs) | If > 10k packets/sec |
| zlib decompress | ✅ (C extension) | Built-in zlib module is already native |
| Matrix math (MVP) | ❌ in CPython | **Always** — use Cython or numpy |
| Touch input processing | ✅ | Only if doing complex gesture recognition |
| NBT parsing | ❌ | Use `mutf8`/`nbtlib` C extension |
| Audio | ✅ | Use SDL2 via Kivy's audio backend |

---

## 6. Android Deployment (python-for-android)

```bash
# Install p4a
pip install python-for-android

# Build APK
p4a apk \
  --requirements=python3,kivy,numpy,cython \
  --private ./mcwrapper \
  --package=com.example.mcwrapper \
  --name "MCWrapper" \
  --version 0.1 \
  --orientation landscape \
  --arch arm64-v8a \
  --permission INTERNET \
  --add-source rendering/mesher.pyx
```

**p4a build recipe additions needed:**

The Cython mesher needs to be registered as a p4a recipe:

```python
# .p4a/recipes/mesher/__init__.py
from pythonforandroid.recipe import CythonRecipe

class MesherRecipe(CythonRecipe):
    name = 'mesher'
    version = '0.1'
    src_filename = '../../rendering/mesher.pyx'
    depends = ['python3', 'numpy']
    site_packages_name = 'rendering'

recipe = MesherRecipe()
```

---

## 7. iOS Deployment (kivy-ios)

```bash
# Install kivy-ios toolchain
pip install kivy-ios

# Build dependencies
toolchain build python3 kivy numpy

# Create Xcode project
toolchain create MCWrapper /path/to/mcwrapper
cd MCWrapper-ios
open MCWrapper.xcodeproj
```

Add `mesher.pyx` to the Xcode build phase as a Cython source.
Set `GCC_OPTIMIZATION_LEVEL = 3` and `ENABLE_BITCODE = NO`.

---

## 8. Performance Checklist

Before profiling, verify these are in place:

- [ ] `mesher.pyx` compiled with `-O3 -ffast-math`
- [ ] `gc.freeze()` called after module initialization
- [ ] `asyncio` event loop on a dedicated thread (not main thread)
- [ ] Kivy `Config.set("graphics", "maxfps", "60")`
- [ ] OpenGL ES depth test enabled, backface culling enabled
- [ ] Chunk VBOs pre-allocated (no `glBufferData` after startup)
- [ ] Ring buffer sized to 2× max expected packet burst
- [ ] numpy slab allocated once with `np.zeros(..., dtype=np.uint16)`
- [ ] `ctypes` function signatures declared explicitly (avoids varargs slowpath)
- [ ] `Clock.schedule_interval` used (not `Clock.schedule_once` in a loop)

---

## 9. Profiling

```python
# Frame profiling (add to _game_tick):
import cProfile, pstats, io

def profile_frame(func):
    pr = cProfile.Profile()
    pr.enable()
    func()
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(20)
    print(s.getvalue())

# GPU profiling: use Android GPU Inspector or Xcode Metal Debugger
# to identify draw call bottlenecks and overdraw.

# Memory profiling:
import tracemalloc
tracemalloc.start()
# ... run 100 frames ...
snapshot = tracemalloc.take_snapshot()
for stat in snapshot.statistics("lineno")[:10]:
    print(stat)
```

---

## 10. Limitations & Future Work

| Limitation | Mitigation |
|---|---|
| Minecraft's NBT tag format is complex | Use `nbtlib` (C-backed) |
| Entity rendering not implemented | Implement as billboard sprites first |
| No encryption (offline mode only) | Add `cryptography` lib + Yggdrasil auth |
| Sound not implemented | Use Kivy's SoundLoader with `.ogg` files from jar |
| No shader lighting (full Minecraft lighting complex) | Add per-vertex light from `light_slab` |
| Python mesher fallback is slow | Block gameplay until Cython build succeeds |
| Cross-version protocol changes | Use `quarry` or `mcipc` for protocol abstraction |
