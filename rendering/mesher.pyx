# rendering/mesher.pyx
# ─────────────────────────────────────────────────────────────────────────────
# Cython extension: chunk face-culling mesher + matrix math
# Compile with:
#   cythonize -i mesher.pyx  (desktop dev)
#   or via kivy-ios / python-for-android build recipe
#
# This module replaces every Python-level loop with typed C loops.
# GIL is released for the entire mesh-build phase so the network thread
# can receive packets concurrently.
# ─────────────────────────────────────────────────────────────────────────────

# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False

cimport cython
from libc.string  cimport memset, memcpy
from libc.stdlib  cimport malloc, free
from libc.math    cimport sinf, cosf, tanf

import numpy as np
cimport numpy as cnp

# ─── Public Python-visible constants ──────────────────────────────────────────
CHUNK_W  = 16
CHUNK_H  = 256
CHUNK_D  = 16
SECTION_H = 16   # 16 sections of 16 blocks vertically

# UV atlas: 16×16 tiles, each tile 1/16th of the texture
cdef float UV_TILE = 1.0 / 16.0

# Face directions (dx, dy, dz, normal_index)
cdef int[6][3] FACE_DIRS = [
    [ 0,  1,  0],   # top
    [ 0, -1,  0],   # bottom
    [ 0,  0,  1],   # south
    [ 0,  0, -1],   # north
    [ 1,  0,  0],   # east
    [-1,  0,  0],   # west
]

# Pre-baked light multipliers per face (Minecraft uses this convention)
cdef float[6] FACE_LIGHT = [1.0, 0.5, 0.8, 0.8, 0.6, 0.6]

# Vertex positions for each face (4 verts × 3 floats, unit cube origin at 0,0,0)
cdef float[6][4][3] FACE_VERTS = [
    # top
    [[0,1,0],[1,1,0],[1,1,1],[0,1,1]],
    # bottom
    [[0,0,1],[1,0,1],[1,0,0],[0,0,0]],
    # south (+Z)
    [[0,0,1],[1,0,1],[1,1,1],[0,1,1]],
    # north (-Z)
    [[1,0,0],[0,0,0],[0,1,0],[1,1,0]],
    # east  (+X)
    [[1,0,1],[1,0,0],[1,1,0],[1,1,1]],
    # west  (-X)
    [[0,0,0],[0,0,1],[0,1,1],[0,1,0]],
]

cdef float[6][4][2] FACE_UV_BASE = [
    [[0,1],[1,1],[1,0],[0,0]],  # top
    [[0,1],[1,1],[1,0],[0,0]],  # bottom
    [[0,1],[1,1],[1,0],[0,0]],  # south
    [[0,1],[1,1],[1,0],[0,0]],  # north
    [[0,1],[1,1],[1,0],[0,0]],  # east
    [[0,1],[1,1],[1,0],[0,0]],  # west
]


# ─── Block atlas UV lookup (index → tile col, row) ───────────────────────────
# Simplified: block_id → (atlas_col, atlas_row) per face.
# A full game would use a structured array of block definitions.
cdef unsigned char[256][6][2] BLOCK_UV_TABLE  # populated at module init


def init_block_uv_table(dict block_defs):
    """
    Called once at startup with a dict {block_id: [(col,row)×6]}.
    Writes into the C-level lookup table — O(1) access from mesher.
    """
    cdef int bid, face
    for bid, faces in block_defs.items():
        for face in range(6):
            BLOCK_UV_TABLE[bid][face][0] = faces[face][0]
            BLOCK_UV_TABLE[bid][face][1] = faces[face][1]


# ─── Main mesher ──────────────────────────────────────────────────────────────

cdef int FLOATS_PER_VERT = 6   # x,y,z, u,v, light
cdef int BYTES_PER_VERT  = 24  # 6 × float32
cdef int MAX_FACE_COUNT  = 16 * 256 * 16 * 6  # absolute worst case

@cython.nogil
cdef int _build_mesh_c(
    unsigned short* blocks,       # [16*256*16] palette block IDs
    float* vert_buf,              # output: vertices (pre-allocated)
    unsigned int* idx_buf,        # output: indices  (pre-allocated)
    int cx, int cz,               # chunk world coords (for absolute positions)
) nogil:
    """
    Pure C inner loop — GIL released.
    Returns total vertex count written.
    """
    cdef int x, y, z, face, v, nx, ny, nz
    cdef int idx = 0         # vertex write cursor
    cdef int iidx = 0        # index write cursor
    cdef unsigned int base_v = 0
    cdef unsigned short bid, nbid
    cdef float wx, wy, wz, u0, v0, light

    for y in range(CHUNK_H):
        for z in range(CHUNK_D):
            for x in range(CHUNK_W):
                bid = blocks[y * CHUNK_D * CHUNK_W + z * CHUNK_W + x]
                if bid == 0:
                    continue  # air

                for face in range(6):
                    nx = x + FACE_DIRS[face][0]
                    ny = y + FACE_DIRS[face][1]
                    nz = z + FACE_DIRS[face][2]

                    # Bounds-check neighbour; exposed faces at chunk edge always drawn
                    if 0 <= nx < CHUNK_W and 0 <= ny < CHUNK_H and 0 <= nz < CHUNK_D:
                        nbid = blocks[ny * CHUNK_D * CHUNK_W + nz * CHUNK_W + nx]
                        if nbid != 0:
                            continue  # face culled

                    # UV tile origin for this block/face
                    u0 = BLOCK_UV_TABLE[bid][face][0] * UV_TILE
                    v0 = BLOCK_UV_TABLE[bid][face][1] * UV_TILE
                    light = FACE_LIGHT[face]
                    wx = <float>(cx * CHUNK_W + x)
                    wy = <float>y
                    wz = <float>(cz * CHUNK_D + z)

                    base_v = idx // FLOATS_PER_VERT

                    for v in range(4):
                        vert_buf[idx + 0] = wx + FACE_VERTS[face][v][0]
                        vert_buf[idx + 1] = wy + FACE_VERTS[face][v][1]
                        vert_buf[idx + 2] = wz + FACE_VERTS[face][v][2]
                        vert_buf[idx + 3] = u0 + FACE_UV_BASE[face][v][0] * UV_TILE
                        vert_buf[idx + 4] = v0 + FACE_UV_BASE[face][v][1] * UV_TILE
                        vert_buf[idx + 5] = light
                        idx += FLOATS_PER_VERT

                    # Two triangles per quad (indices: 0,1,2  0,2,3)
                    idx_buf[iidx]   = base_v
                    idx_buf[iidx+1] = base_v + 1
                    idx_buf[iidx+2] = base_v + 2
                    idx_buf[iidx+3] = base_v
                    idx_buf[iidx+4] = base_v + 2
                    idx_buf[iidx+5] = base_v + 3
                    iidx += 6

    return idx // FLOATS_PER_VERT


def build_chunk_mesh(
    cnp.ndarray[cnp.uint16_t, ndim=1] blocks not None,
    cnp.ndarray[cnp.float32_t,ndim=1] vert_buf not None,
    cnp.ndarray[cnp.uint32_t, ndim=1] idx_buf not None,
    int cx, int cz,
) -> int:
    """
    Python-callable entry point. Returns vertex count.
    All arrays are numpy arrays with C layout — the inner loop
    runs fully without the GIL.
    """
    cdef unsigned short* bptr = <unsigned short*>blocks.data
    cdef float*          vptr = <float*>vert_buf.data
    cdef unsigned int*   iptr = <unsigned int*>idx_buf.data
    cdef int vcount

    with nogil:
        vcount = _build_mesh_c(bptr, vptr, iptr, cx, cz)
    return vcount


# ─── Matrix math (avoids numpy overhead for single 4×4 ops) ──────────────────

def perspective_matrix(
    float fov_deg, float aspect, float near, float far,
    cnp.ndarray[cnp.float32_t, ndim=1] out not None,
) -> None:
    """Fill out[16] with a column-major perspective matrix."""
    cdef float f = 1.0 / tanf(fov_deg * 0.008726646)  # deg→rad /2
    cdef float nf = 1.0 / (near - far)
    cdef float* p = <float*>out.data
    memset(p, 0, 16 * 4)
    p[0]  = f / aspect
    p[5]  = f
    p[10] = (far + near) * nf
    p[11] = -1.0
    p[14] = 2.0 * far * near * nf


def look_at_matrix(
    float ex, float ey, float ez,     # eye
    float cx_, float cy, float cz_,   # center
    cnp.ndarray[cnp.float32_t, ndim=1] out not None,
) -> None:
    """Fill out[16] with a column-major look-at matrix (Y-up)."""
    cdef float fx = cx_ - ex, fy = cy - ey, fz = cz_ - ez
    cdef float rl = 1.0 / (fx*fx + fy*fy + fz*fz)**0.5
    fx *= rl; fy *= rl; fz *= rl
    # up = (0,1,0); right = forward × up
    cdef float rx = fz, ry = 0.0, rz = -fx
    cdef float ux = fy*rz - fz*ry, uy = fz*rx - fx*rz, uz = fx*ry - fy*rx
    cdef float* p = <float*>out.data
    p[0]=rx; p[1]=ux; p[2]=-fx; p[3]=0
    p[4]=ry; p[5]=uy; p[6]=-fy; p[7]=0
    p[8]=rz; p[9]=uz; p[10]=-fz;p[11]=0
    p[12]=-(rx*ex+ry*ey+rz*ez)
    p[13]=-(ux*ex+uy*ey+uz*ez)
    p[14]= (fx*ex+fy*ey+fz*ez)
    p[15]=1


def mat4_mul(
    cnp.ndarray[cnp.float32_t,ndim=1] a not None,
    cnp.ndarray[cnp.float32_t,ndim=1] b not None,
    cnp.ndarray[cnp.float32_t,ndim=1] out not None,
) -> None:
    """Column-major 4×4 multiply: out = a × b. No Python objects created."""
    cdef float* ap = <float*>a.data
    cdef float* bp = <float*>b.data
    cdef float* op = <float*>out.data
    cdef int i, j, k
    cdef float s
    for j in range(4):
        for i in range(4):
            s = 0.0
            for k in range(4):
                s += ap[k*4+i] * bp[j*4+k]
            op[j*4+i] = s
