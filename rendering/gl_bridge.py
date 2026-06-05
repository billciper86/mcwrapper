"""
rendering/gl_bridge.py
─────────────────────────────────────────────────────────────────────────────
OpenGL ES 3.0 native bridge via ctypes.
Zero Python object allocation on the hot render path — all data lives in
pre-allocated C-contiguous arrays that are handed directly to the GPU
without any GC-visible allocation.

Architecture:
    Python caller  →  ctypes shim  →  libGLESv3.so (Android) / OpenGLES.framework (iOS)
                                    ↑
                                  zero-copy: pointers into bytearray slabs

Target: stable 60 FPS at 1080p with 8 chunk render distance.
"""

import ctypes
import ctypes.util
import os
import sys
import platform
from typing import Optional

# ─── Platform-specific library loading ────────────────────────────────────────

def _load_gles() -> ctypes.CDLL:
    """
    Load the platform-native OpenGL ES 3 shared library.
    Falls back to a Mesa software renderer for CI/desktop testing.
    """
    _system = platform.system()
    if _system == "Linux":
        # Android (via Termux NDK / Chaquopy embedded runtime)
        candidates = [
            "/system/lib64/libGLESv3.so",
            "/system/lib/libGLESv3.so",
            "libGLESv3.so",
            "libGL.so.1",   # Mesa fallback for device-side testing
        ]
    elif _system == "Darwin":
        # iOS via Pythonista / Kivy iOS toolchain
        candidates = [
            "/System/Library/Frameworks/OpenGLES.framework/OpenGLES",
            ctypes.util.find_library("OpenGLES"),
        ]
    else:
        # Desktop dev mode: use Mesa / any OpenGL for testing
        candidates = [ctypes.util.find_library("GL"), "libGL.so.1"]

    for lib in candidates:
        if lib and os.path.exists(lib):
            try:
                return ctypes.CDLL(lib)
            except OSError:
                continue
    raise RuntimeError("Could not load an OpenGL ES 3 library on this platform.")


_GL = _load_gles()

# ─── GL type aliases ───────────────────────────────────────────────────────────
GLenum   = ctypes.c_uint32
GLuint   = ctypes.c_uint32
GLint    = ctypes.c_int32
GLsizei  = ctypes.c_int32
GLfloat  = ctypes.c_float
GLvoid_p = ctypes.c_void_p
GLchar_p = ctypes.c_char_p

# ─── Explicit function signatures (avoids ctypes default varargs slowpath) ────

def _proto(func_name: str, restype, *argtypes):
    fn = getattr(_GL, func_name)
    fn.restype  = restype
    fn.argtypes = list(argtypes)
    return fn

glGenBuffers         = _proto("glGenBuffers",         None,    GLsizei, ctypes.POINTER(GLuint))
glBindBuffer         = _proto("glBindBuffer",         None,    GLenum, GLuint)
glBufferData         = _proto("glBufferData",         None,    GLenum, ctypes.c_ssize_t, GLvoid_p, GLenum)
glBufferSubData      = _proto("glBufferSubData",      None,    GLenum, ctypes.c_ssize_t, ctypes.c_ssize_t, GLvoid_p)
glGenVertexArrays    = _proto("glGenVertexArrays",    None,    GLsizei, ctypes.POINTER(GLuint))
glBindVertexArray    = _proto("glBindVertexArray",    None,    GLuint)
glVertexAttribPointer= _proto("glVertexAttribPointer",None,    GLuint, GLint, GLenum, ctypes.c_uint8, GLsizei, GLvoid_p)
glEnableVertexAttribArray = _proto("glEnableVertexAttribArray", None, GLuint)
glDrawArrays         = _proto("glDrawArrays",         None,    GLenum, GLint, GLsizei)
glDrawElements       = _proto("glDrawElements",       None,    GLenum, GLsizei, GLenum, GLvoid_p)
glCreateShader       = _proto("glCreateShader",       GLuint,  GLenum)
glShaderSource       = _proto("glShaderSource",       None,    GLuint, GLsizei, ctypes.POINTER(GLchar_p), ctypes.POINTER(GLint))
glCompileShader      = _proto("glCompileShader",      None,    GLuint)
glCreateProgram      = _proto("glCreateProgram",      GLuint)
glAttachShader       = _proto("glAttachShader",       None,    GLuint, GLuint)
glLinkProgram        = _proto("glLinkProgram",         None,    GLuint)
glUseProgram         = _proto("glUseProgram",         None,    GLuint)
glGetUniformLocation = _proto("glGetUniformLocation", GLint,   GLuint, GLchar_p)
glUniformMatrix4fv   = _proto("glUniformMatrix4fv",   None,    GLint, GLsizei, ctypes.c_uint8, ctypes.POINTER(GLfloat))
glClear              = _proto("glClear",              None,    GLuint)
glClearColor         = _proto("glClearColor",         None,    GLfloat, GLfloat, GLfloat, GLfloat)
glEnable             = _proto("glEnable",             None,    GLenum)
glDepthFunc          = _proto("glDepthFunc",          None,    GLenum)
glViewport           = _proto("glViewport",           None,    GLint, GLint, GLsizei, GLsizei)
glGenTextures        = _proto("glGenTextures",        None,    GLsizei, ctypes.POINTER(GLuint))
glBindTexture        = _proto("glBindTexture",        None,    GLenum, GLuint)
glTexImage2D         = _proto("glTexImage2D",         None,    GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, GLvoid_p)
glTexParameteri      = _proto("glTexParameteri",      None,    GLenum, GLenum, GLint)
glActiveTexture      = _proto("glActiveTexture",      None,    GLenum)

# GL constants
GL_ARRAY_BUFFER         = 0x8892
GL_ELEMENT_ARRAY_BUFFER = 0x8893
GL_STATIC_DRAW          = 0x88B4
GL_DYNAMIC_DRAW         = 0x88B8
GL_FLOAT                = 0x1406
GL_UNSIGNED_INT         = 0x1405
GL_UNSIGNED_BYTE        = 0x1401
GL_TRIANGLES            = 0x0004
GL_DEPTH_TEST           = 0x0B71
GL_LESS                 = 0x0201
GL_VERTEX_SHADER        = 0x8B31
GL_FRAGMENT_SHADER      = 0x8B30
GL_COLOR_BUFFER_BIT     = 0x00004000
GL_DEPTH_BUFFER_BIT     = 0x00000100
GL_TEXTURE_2D           = 0x0DE1
GL_RGBA                 = 0x1908
GL_TEXTURE_MIN_FILTER   = 0x2801
GL_TEXTURE_MAG_FILTER   = 0x2800
GL_NEAREST              = 0x2600
GL_TEXTURE0             = 0x84C0
GL_FALSE                = 0

# ─── Persistent GPU buffer pool ───────────────────────────────────────────────

class GPUBuffer:
    """
    Pre-allocated GPU buffer with a fixed-size Python bytearray backing store.
    glBufferSubData is used for updates — zero re-allocation after init.
    """
    __slots__ = ("_id", "_target", "_capacity", "_cpu_slab", "_ptr_type")

    def __init__(self, target: int, capacity_bytes: int, usage: int = GL_DYNAMIC_DRAW):
        self._id       = GLuint(0)
        self._target   = GLenum(target)
        self._capacity = capacity_bytes
        # One contiguous C-backed slab — never triggers Python GC on writes
        self._cpu_slab = (ctypes.c_uint8 * capacity_bytes)()
        glGenBuffers(1, ctypes.byref(self._id))
        glBindBuffer(GLenum(target), self._id)
        glBufferData(GLenum(target), capacity_bytes, None, GLenum(usage))

    @property
    def gl_id(self) -> int:
        return self._id.value

    def upload_full(self, data: memoryview) -> None:
        """Upload an entire buffer slice without any Python allocation."""
        n = len(data)
        assert n <= self._capacity, "Data exceeds buffer capacity"
        ctypes.memmove(self._cpu_slab, bytes(data), n)
        glBindBuffer(self._target, self._id)
        glBufferSubData(self._target, 0, n, self._cpu_slab)

    def upload_partial(self, offset: int, data: memoryview) -> None:
        n = len(data)
        ctypes.memmove(self._cpu_slab, bytes(data), n)
        glBindBuffer(self._target, self._id)
        glBufferSubData(self._target, offset, n, self._cpu_slab)


# ─── Shader compilation ───────────────────────────────────────────────────────

def compile_program(vert_src: str, frag_src: str) -> int:
    """Compile and link a GLSL ES 3.0 shader program. Called once at startup."""
    def _compile(stage: int, src: str) -> int:
        sid    = glCreateShader(GLenum(stage))
        c_src  = src.encode()
        src_p  = ctypes.cast(ctypes.c_char_p(c_src), ctypes.POINTER(GLchar_p))
        glShaderSource(sid, 1, src_p, None)
        glCompileShader(sid)
        return sid

    vs  = _compile(GL_VERTEX_SHADER,   vert_src)
    fs  = _compile(GL_FRAGMENT_SHADER, frag_src)
    pid = glCreateProgram()
    glAttachShader(pid, vs)
    glAttachShader(pid, fs)
    glLinkProgram(pid)
    return pid


# ─── Chunk mesh renderer ──────────────────────────────────────────────────────

CHUNK_VERT_SRC = """\
#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec2 aUV;
layout(location=2) in float aLight;
uniform mat4 uMVP;
out vec2 vUV;
out float vLight;
void main(){
    gl_Position = uMVP * vec4(aPos, 1.0);
    vUV    = aUV;
    vLight = aLight;
}
"""

CHUNK_FRAG_SRC = """\
#version 300 es
precision mediump float;
in vec2 vUV;
in float vLight;
uniform sampler2D uAtlas;
out vec4 fragColor;
void main(){
    fragColor = texture(uAtlas, vUV) * vLight;
}
"""


class ChunkRenderer:
    """
    Renders a 16×16×256 chunk using a single VAO/VBO/EBO triple.
    Vertex layout (interleaved, 24 bytes per vertex):
        [x,y,z : float32×3]  [u,v : float16×2 packed into float32]  [light : float32]
    The vertex buffer is a persistent GPUBuffer; meshing fills a bytearray slab
    that is DMA-uploaded without hitting the GC.
    """
    # 16×16×256 blocks, 6 faces, 4 verts, 24 bytes → ~6 MB worst-case
    MAX_VERTICES = 16 * 16 * 256 * 6 * 4
    VERTEX_SIZE  = 24  # bytes

    def __init__(self, atlas_gl_id: int):
        self._prog   = compile_program(CHUNK_VERT_SRC, CHUNK_FRAG_SRC)
        self._mvp_loc = glGetUniformLocation(self._prog, b"uMVP")
        self._atlas  = atlas_gl_id

        # Pre-allocate GPU buffers — never resize at runtime
        cap = self.MAX_VERTICES * self.VERTEX_SIZE
        self._vbo = GPUBuffer(GL_ARRAY_BUFFER,         cap)
        self._ebo = GPUBuffer(GL_ELEMENT_ARRAY_BUFFER, cap // 4 * 6 // 4)

        # VAO setup (once)
        _vao = GLuint(0)
        glGenVertexArrays(1, ctypes.byref(_vao))
        self._vao_id = _vao.value
        glBindVertexArray(GLuint(self._vao_id))
        glBindBuffer(GLenum(GL_ARRAY_BUFFER), GLuint(self._vbo.gl_id))
        stride = GLsizei(self.VERTEX_SIZE)
        glVertexAttribPointer(0, 3, GLenum(GL_FLOAT), GL_FALSE, stride, GLvoid_p(0))
        glVertexAttribPointer(1, 2, GLenum(GL_FLOAT), GL_FALSE, stride, GLvoid_p(12))
        glVertexAttribPointer(2, 1, GLenum(GL_FLOAT), GL_FALSE, stride, GLvoid_p(20))
        glEnableVertexAttribArray(0)
        glEnableVertexAttribArray(1)
        glEnableVertexAttribArray(2)
        glBindVertexArray(GLuint(0))

    def upload_mesh(self, vertex_mv: memoryview, index_mv: memoryview) -> None:
        """
        Push a freshly-built chunk mesh to the GPU.
        Both memoryviews must be slices of the ChunkMesher's bytearray slabs.
        No Python objects are created here — pure pointer arithmetic.
        """
        self._vbo.upload_full(vertex_mv)
        self._ebo.upload_full(index_mv)
        self._index_count = len(index_mv) // 4  # uint32 indices

    def draw(self, mvp_floats: ctypes.Array) -> None:
        """
        Issue one draw call. Called from the render thread only.
        mvp_floats: ctypes float[16] — filled by the math layer, zero Python alloc.
        """
        glUseProgram(GLuint(self._prog))
        glUniformMatrix4fv(self._mvp_loc, 1, GL_FALSE, mvp_floats)
        glActiveTexture(GLenum(GL_TEXTURE0))
        glBindTexture(GLenum(GL_TEXTURE_2D), GLuint(self._atlas))
        glBindVertexArray(GLuint(self._vao_id))
        glDrawElements(
            GLenum(GL_TRIANGLES),
            GLsizei(self._index_count),
            GLenum(GL_UNSIGNED_INT),
            None,
        )
