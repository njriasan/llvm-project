"""Minimal ctypes binding of the HIP runtime: load a code object, launch, time.

DO NOT MERGE: benchmark support for the ds_read2_b64 gating prototype.
"""
import ctypes
import os

c_void_p, c_size_t, c_int, c_uint = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint


class HipDeviceProp(ctypes.Structure):
    # Only the leading fields are read; the struct is over-allocated below.
    _fields_ = [("name", ctypes.c_char * 256)]


class Hip:
    def __init__(self, device=0):
        path = os.environ.get("HIP_LIB", "")
        cands = [path] if path else [os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib", "libamdhip64.so"),
                                     "libamdhip64.so"]
        last = None
        for c in cands:
            try:
                self.lib = ctypes.CDLL(c)
                break
            except OSError as e:
                last = e
        else:
            raise last
        L = self.lib
        L.hipSetDevice.argtypes = [c_int]
        L.hipMalloc.argtypes = [ctypes.POINTER(c_void_p), c_size_t]
        L.hipMemset.argtypes = [c_void_p, c_int, c_size_t]
        L.hipMemcpy.argtypes = [c_void_p, c_void_p, c_size_t, c_int]
        L.hipModuleLoadData.argtypes = [ctypes.POINTER(c_void_p), ctypes.c_char_p]
        L.hipModuleGetFunction.argtypes = [ctypes.POINTER(c_void_p), c_void_p, ctypes.c_char_p]
        L.hipModuleLaunchKernel.argtypes = [c_void_p, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
                                            c_uint, c_void_p, ctypes.POINTER(c_void_p), ctypes.POINTER(c_void_p)]
        L.hipDeviceSynchronize.argtypes = []
        L.hipEventCreate.argtypes = [ctypes.POINTER(c_void_p)]
        L.hipEventRecord.argtypes = [c_void_p, c_void_p]
        L.hipEventSynchronize.argtypes = [c_void_p]
        L.hipEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), c_void_p, c_void_p]
        L.hipDeviceGetAttribute.argtypes = [ctypes.POINTER(c_int), c_int, c_int]
        L.hipGetErrorString.restype = ctypes.c_char_p
        L.hipGetErrorString.argtypes = [c_int]
        self.check(L.hipSetDevice(device), "hipSetDevice")
        self.device = device
        self.modules = []

    def check(self, st, what):
        if st != 0:
            raise RuntimeError(f"{what}: {self.lib.hipGetErrorString(st).decode()} ({st})")

    def attr(self, a):
        v = c_int()
        self.check(self.lib.hipDeviceGetAttribute(ctypes.byref(v), a, self.device), "attr")
        return v.value

    def num_cus(self):
        return self.attr(HIP_ATTR_MULTIPROCESSOR_COUNT)

    def warp_size(self):
        return self.attr(HIP_ATTR_WARP_SIZE)

    def malloc(self, n):
        p = c_void_p()
        self.check(self.lib.hipMalloc(ctypes.byref(p), n), "hipMalloc")
        return p.value

    def memset(self, p, v, n):
        self.check(self.lib.hipMemset(p, v, n), "hipMemset")

    def d2h(self, dst, src, n):
        self.check(self.lib.hipMemcpy(dst, src, n, 2), "d2h")

    def load(self, blob, name):
        m, f = c_void_p(), c_void_p()
        self.check(self.lib.hipModuleLoadData(ctypes.byref(m), blob), "module load")
        self.check(self.lib.hipModuleGetFunction(ctypes.byref(f), m, name.encode()), "get function " + name)
        self.modules.append(m)
        return f

    def launch(self, f, grid, block, args):
        """args: list of ctypes scalars (c_void_p / c_int ...), in kernel order."""
        params = (c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), c_void_p) for a in args])
        self.check(self.lib.hipModuleLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, None, params, None), "launch")

    def sync(self):
        self.check(self.lib.hipDeviceSynchronize(), "sync")

    def event(self):
        e = c_void_p()
        self.check(self.lib.hipEventCreate(ctypes.byref(e)), "event")
        return e

    def record(self, e):
        self.check(self.lib.hipEventRecord(e, None), "record")

    def elapsed(self, a, b):
        self.check(self.lib.hipEventSynchronize(b), "event sync")
        ms = ctypes.c_float()
        self.check(self.lib.hipEventElapsedTime(ctypes.byref(ms), a, b), "elapsed")
        return ms.value


# hipDeviceAttribute_t values (ROCm 6/7).
HIP_ATTR_WARP_SIZE = 87
HIP_ATTR_MULTIPROCESSOR_COUNT = 63
