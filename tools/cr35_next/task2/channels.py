"""Independent Python accessor for Task-2 approval protocol v2."""
import ctypes as ct
import math
from pathlib import Path
import numpy as np

INPUT_TTL_NS=1_000_000_000

class SafeFrame(ct.Structure):
    _fields_=[
      ('plan_seq',ct.c_uint64),('feedback_seq',ct.c_uint64),('action_seq',ct.c_uint64),('human_seq',ct.c_uint64),
      ('feedback_ns',ct.c_int64),('human_ns',ct.c_int64),('observed_ns',ct.c_int64),('issued_ns',ct.c_int64),('approved_ns',ct.c_int64),('expires_ns',ct.c_int64),
      ('verdict',ct.c_uint64),('phase',ct.c_uint64),('count',ct.c_uint64),('terminal_end',ct.c_uint64),('backup_phase',ct.c_uint64),('reason',ct.c_uint64),
      ('start',ct.c_double*18),('block',ct.c_double*2400),('backup_count',ct.c_uint64),('backup',ct.c_double*38400)]
assert ct.sizeof(SafeFrame)==326680
assert SafeFrame.start.offset==128 and SafeFrame.block.offset==272

class SafeChannel:
    def __init__(self,dll,session,create=False,writer=False):
        self.lib=ct.CDLL(str(Path(dll).resolve(strict=True)))
        self.lib.next_safe_open.argtypes=[ct.c_char_p,ct.c_int,ct.c_int];self.lib.next_safe_open.restype=ct.c_void_p
        self.lib.next_safe_close.argtypes=[ct.c_void_p]
        self.lib.next_safe_publish.argtypes=[ct.c_void_p,ct.POINTER(SafeFrame)];self.lib.next_safe_publish.restype=ct.c_int
        self.lib.next_safe_read.argtypes=[ct.c_void_p,ct.c_uint64,ct.POINTER(SafeFrame)];self.lib.next_safe_read.restype=ct.c_int
        self.handle=self.lib.next_safe_open(session.encode('ascii'),int(create),int(writer))
        if not self.handle:raise RuntimeError('safe channel open failed')
    def close(self):
        if self.handle:self.lib.next_safe_close(self.handle);self.handle=None
    def publish(self,frame):
        if not frame.plan_seq or frame.count!=100 or frame.verdict!=1 or frame.backup_count<1:
            raise ValueError('only nonempty approved blocks may publish')
        values=np.frombuffer(frame, dtype=np.float64, offset=128)
        if not np.isfinite(values).all():raise ValueError('nonfinite safe block')
        rc=self.lib.next_safe_publish(self.handle,ct.byref(frame))
        if rc!=1:raise RuntimeError(f'safe publish failed {rc}')
    def read_after(self,seq):
        frame=SafeFrame();rc=self.lib.next_safe_read(self.handle,seq,ct.byref(frame))
        if rc<0:raise RuntimeError(f'safe read failed {rc}')
        return frame if rc==1 else None

def make_plan(plan_seq,feedback_seq,action_seq,human_seq,feedback_ns,human_ns,observed_ns,issued_ns,
              approved_ns,reason,phase,start,block,terminal_end,backup_phase,backup):
    start=np.asarray(start,dtype=float).reshape(3,6)
    block=np.asarray(block,dtype=float).reshape(100,4,6)
    backup=np.asarray(backup,dtype=float).reshape(-1,4,6)
    if not 0<len(backup)<=1600 or not 0<=phase<=2 or not 0<=backup_phase<=2:
        raise ValueError('invalid approved horizon or phase')
    f=SafeFrame()
    f.plan_seq=plan_seq;f.feedback_seq=feedback_seq;f.action_seq=action_seq;f.human_seq=human_seq
    f.feedback_ns=feedback_ns;f.human_ns=human_ns;f.observed_ns=observed_ns;f.issued_ns=issued_ns
    f.approved_ns=approved_ns;f.expires_ns=min(observed_ns+INPUT_TTL_NS,human_ns+INPUT_TTL_NS,issued_ns+INPUT_TTL_NS)
    f.verdict=1;f.phase=phase;f.count=100;f.terminal_end=int(terminal_end);f.backup_phase=backup_phase;f.reason=reason
    f.start[:]=start.ravel();f.block[:]=block.ravel();f.backup_count=len(backup);f.backup[:len(backup.ravel())]=backup.ravel()
    return f
