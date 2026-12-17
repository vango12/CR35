"""Windows x64, local-session, versioned latest-value channels shared with C++."""
import ctypes as ct
from pathlib import Path
import math

U64 = ct.c_uint64
Six = ct.c_double * 6
Points = ct.c_double * 21
HEADER = [('sequence', U64), ('time_ns', U64)]
PHASES = ('waiting', 'tracking', 'braking', 'stopped', 'fault')


class ActionFrame(ct.Structure):
    _fields_ = HEADER + [('normalized', Six), ('valid', U64)]


class RobotFrame(ct.Structure):
    _fields_ = HEADER + [('position', Six), ('velocity', Six), ('acceleration', Six),
                         ('phase', U64), ('action_sequence', U64), ('valid', U64)]


class HumanFrame(ct.Structure):
    _fields_ = HEADER + [('xyz_m', Points), ('velocity_m_s', Points), ('valid', U64)]


TYPES = {'DSAC_ACTION': ActionFrame, 'ROBOT_STATE': RobotFrame, 'HUMAN_STATE': HumanFrame}


def load_library(dll=None):
    dll = dll or Path(__file__).resolve().parents[1] / 'build/controller/Release/cr35_ipc.dll'
    lib = ct.CDLL(str(dll))
    lib.cr35_now_ns.argtypes = []
    lib.cr35_now_ns.restype = U64
    lib.cr35_open.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_int]
    lib.cr35_open.restype = ct.c_void_p
    lib.cr35_close.argtypes = [ct.c_void_p]
    lib.cr35_close.restype = None
    for fn in (lib.cr35_read, lib.cr35_write):
        fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
        fn.restype = ct.c_int
    return lib


def values(data, count):
    data = tuple(float(x) for x in data)
    if len(data) != count or not all(map(math.isfinite, data)):
        raise ValueError(f'expected {count} finite values')
    return (ct.c_double * count)(*data)


class Channels:
    """Use distinct sessions per run. Only one writer may open each input channel."""
    def __init__(self, session, create=False, writers=('DSAC_ACTION', 'HUMAN_STATE'), dll=None):
        if not set(writers).issubset({'DSAC_ACTION', 'HUMAN_STATE'}):
            raise ValueError('invalid Python writer')
        self.lib = load_library(dll)
        self.now_ns = self.lib.cr35_now_ns
        self.handles = {}
        try:
            for index, name in enumerate(TYPES):
                handle = self.lib.cr35_open(session.encode('ascii'), index, create, name in writers)
                if not handle:
                    raise RuntimeError('channel unavailable or duplicate writer: ' + name)
                self.handles[name] = handle
        except BaseException:
            self.close()
            raise

    def close(self):
        for handle in self.handles.values():
            self.lib.cr35_close(handle)
        self.handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def read(self, name='ROBOT_STATE', max_age_ms=None):
        result = TYPES[name]()
        status = self.lib.cr35_read(self.handles[name], ct.byref(result), ct.sizeof(result))
        if status < 0:
            raise RuntimeError('channel read failed')
        if not status:
            return None
        if max_age_ms is not None:
            age = self.now_ns() - result.time_ns
            if not result.valid or not 0 <= age < max_age_ms * 1e6:
                return None
        return result

    def _send(self, name, seq, stamp, *args):
        if not 0 < seq < 2**64 or not 0 < stamp <= self.now_ns():
            raise ValueError('invalid sequence or timestamp')
        msg = TYPES[name](seq, stamp, *args)
        status = self.lib.cr35_write(self.handles[name], ct.byref(msg), ct.sizeof(msg))
        if status != 1:
            raise ValueError(f'{name} write rejected ({status})')

    def action(self, seq, normalized, issued_ns=None, valid=True):
        data = values(normalized, 6)
        if any(abs(x) > 1 for x in data):
            raise ValueError('action outside [-1,1]')
        self._send('DSAC_ACTION', seq, self.now_ns() if issued_ns is None else issued_ns, data, int(valid))

    def human(self, seq, capture_ns, xyz_m, velocity_m_s, valid=True):
        """Flattened 7 x XYZ in CR35 base coordinates. Use the original capture timestamp."""
        self._send('HUMAN_STATE', seq, capture_ns, values(xyz_m, 21),
                   values(velocity_m_s, 21), int(valid))
