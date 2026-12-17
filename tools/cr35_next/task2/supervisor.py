"""DSAC decisions -> planning and geometry approval -> 1 kHz simulation executor."""
import argparse
import atexit
import ctypes as ct
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
import traceback
import uuid
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'tools/cr35_next'),str(ROOT/'controller/terminal'),
              str(ROOT/'controller/terminal/jerk_sweep'),str(ROOT)]
from baseline import verify_archive
from run import RESULT,selected,get_planner,exp
from cohort import sha
from planner import Planner as PyPlanner
from cr35_ruckig_env import Task,default_cfg,save
from cr35_runtime.policy_inference import Policy
from cr35_runtime.shared_memory import Channels
from channels import SafeChannel,make_plan,SafeFrame
import ctypes as _ct

OUT=ROOT/'CR35_DSAC/runs/cr35_next/02'
RELEASE_DIR = Path(os.environ.get(
    'CR35_SIM_RELEASE_DIR', ROOT/'build/cr35_next/01_d7d8975bfe90/Release')).resolve()
SIM=RELEASE_DIR/'cr35_closed_loop_sim.exe'
NEXT_DLL=RELEASE_DIR/'cr35_next.dll'
SENSOR_SEED=767
_clock_lib=None
def mono_ns():
    global _clock_lib
    if _clock_lib is None:
        _clock_lib=ct.CDLL(str(ROOT/'build/controller/Release/cr35_ipc.dll'))
        _clock_lib.cr35_now_ns.argtypes=[]
        _clock_lib.cr35_now_ns.restype=ct.c_uint64
    return int(_clock_lib.cr35_now_ns())

def record(eventq,row):
    try:eventq.put_nowait(row)
    except queue.Full:
        try:eventq.get_nowait()
        except queue.Empty:pass
        try:eventq.put_nowait(row)
        except queue.Full:pass

class Emergency:
    """Ruckig 0.15.3 braking preview from an arbitrary block-boundary state."""
    def __init__(self,model):
        self.lib=_ct.CDLL(str(NEXT_DLL))
        vec=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.lib.next_create.argtypes=[vec,vec,vec,vec]
        self.lib.next_create.restype=_ct.c_void_p
        self.lib.next_destroy.argtypes=[_ct.c_void_p]
        if not hasattr(self.lib,'next_brake_from'):
            raise RuntimeError(f'loaded DLL does not export next_brake_from: {Path(NEXT_DLL).resolve()}')
        self.lib.next_brake_from.argtypes=[_ct.c_void_p,vec,vec,_ct.POINTER(_ct.c_int)]
        self.lib.next_brake_from.restype=_ct.c_int
        self.model=np.ascontiguousarray(model['chain'],dtype=float)
        self.bounds=np.ascontiguousarray(model['bounds'],dtype=float)
        self.goal=np.ascontiguousarray(model['goal'],dtype=float)
        self.handle=None
    def reset(self,q):
        self.close()
        state=np.ascontiguousarray(np.r_[q,np.zeros(12)],dtype=float)
        self.handle=self.lib.next_create(self.model,self.bounds,self.goal,state)
        if not self.handle:raise RuntimeError('emergency-preview model initialization failed')
    def preview(self,state):
        x=np.ascontiguousarray(np.asarray(state,dtype=float).ravel())
        out=np.empty((1600,24),dtype=float);count=_ct.c_int()
        rc=self.lib.next_brake_from(self.handle,x,out,_ct.byref(count))
        if rc or not 0<count.value<=1600:raise RuntimeError(f'emergency preview failed {rc}/{count.value}')
        return out[:count.value].reshape(-1,4,6).copy()
    def brake(self,state):
        return self.preview(state)
    def close(self):
        if self.handle:self.lib.next_destroy(self.handle);self.handle=None

class Task2Core:
    """Task-1 C++ planner with separate measurement and scheduled reference."""
    def __init__(self,model,initial):
        self.now_ns=mono_ns
        self.lib=ct.CDLL(str(NEXT_DLL))
        vec=lambda n:np.ctypeslib.ndpointer(dtype=np.float64,shape=(n,),flags='C_CONTIGUOUS')
        self.lib.next_create.argtypes=[vec(49),vec(12),vec(7),vec(18)]
        self.lib.next_create.restype=ct.c_void_p
        self.lib.next_destroy.argtypes=[ct.c_void_p]
        self.lib.next_preview_v2.argtypes=[ct.c_void_p,ct.c_uint64,ct.c_int64,ct.c_int64,ct.c_int64,ct.c_int64,
             vec(18),vec(12),vec(6),vec(2400),vec(38400),vec(38400),vec(26),ct.POINTER(ct.c_int)]
        self.lib.next_preview_v2.restype=ct.c_int
        self.lib.next_resolve_v2.argtypes=[ct.c_void_p,ct.c_uint64,ct.c_int,ct.c_int64,vec(18),vec(2400),ct.POINTER(ct.c_int)]
        self.lib.next_resolve_v2.restype=ct.c_int
        self.chain=np.ascontiguousarray(model['chain'],dtype=np.float64).reshape(-1)
        self.bounds=np.ascontiguousarray(model['bounds'],dtype=np.float64).reshape(-1)
        self.goal=np.ascontiguousarray(model['goal'],dtype=np.float64)
        self.handle=None
        self.reset(initial)
    def reset(self,q):
        self.close()
        x=np.ascontiguousarray(np.r_[q,np.zeros(12)],dtype=np.float64)
        self.handle=self.lib.next_create(self.chain,self.bounds,self.goal,x)
        if not self.handle:raise RuntimeError('task2 planner initialization failed')
    def preview(self,job,reference):
        ref=np.ascontiguousarray(np.asarray(reference,dtype=np.float64).reshape(-1))
        measured=np.ascontiguousarray(np.r_[job['state'][0],job['state'][1]],dtype=np.float64)
        action=np.ascontiguousarray(job['action'],dtype=np.float64)
        track=np.empty(2400,dtype=np.float64);final=np.empty(38400,dtype=np.float64)
        stop=np.empty(38400,dtype=np.float64);diag=np.empty(26,dtype=np.float64);info=(ct.c_int*5)()
        rc=self.lib.next_preview_v2(self.handle,job['action_seq'],job['observed_ns'],job['issued_ns'],
              self.now_ns(),job['feedback_ns'],ref,measured,action,track,final,stop,diag,info)
        if rc:raise RuntimeError(f'C++ preview rejected proposal ({rc})')
        nf,ns=int(info[0]),int(info[1])
        track=track.reshape(100,4,6)
        final=final.reshape(1600,4,6)[:nf].copy()
        stop=stop.reshape(1600,4,6)[:ns].copy()
        return track,final,stop,diag,info
    def resolve(self,job,reference,veto):
        ref=np.ascontiguousarray(np.asarray(reference,dtype=np.float64).reshape(-1))
        batch=np.empty(2400,dtype=np.float64);info=(ct.c_int*3)()
        rc=self.lib.next_resolve_v2(self.handle,job['action_seq'],int(veto),
              self.now_ns(),ref,batch,info)
        if rc:raise RuntimeError(f'C++ resolve rejected proposal ({rc})')
        count=int(info[0]);x=batch.reshape(100,4,6).copy()
        if count<100:
            last=x[count-1].copy();last[1:]=0.
            x[count:]=last
        return x,int(info[1]),bool(info[2])
    def close(self):
        if self.handle:self.lib.next_destroy(self.handle);self.handle=None

def planning_worker(session,jobq,eventq,ready,scenario,fault,skip_geometry=False,model_data=None):
    env=None;channel=None;brakes=None;core=None;inputs=None
    try:
        if skip_geometry:
            planner=None
            chain=np.asarray(model_data['chain'],dtype=float)
            bounds=np.asarray(model_data['bounds'],dtype=float)
            goal=np.asarray(model_data['goal'],dtype=float)
        else:
            import experiment as exp
            cfg=exp.default_cfg();cfg['sim_hz']=1000
            env=exp.Task(SENSOR_SEED,cfg)
            exp.env=env
            env.reset(options={'scenario':scenario})
            planner=get_planner('E')
        channel=SafeChannel(NEXT_DLL,session,create=True,writer=True)
        inputs = Channels(session, writers=(), dll=ROOT/'build/controller/Release/cr35_ipc.dll')
        ready.set()
        while True:
            job=jobq.get()
            if job is None:break
            started=time.perf_counter_ns()
            try:
                if fault=='geometry_delay' and job['decision']>0:time.sleep(.160)
                q=job['state']
                # Geometry objects are immutable for this scenario. Reuse the
                # loaded PyBullet world and update only the robot joints.
                if not skip_geometry:
                    env.joints=q[0].copy()
                    env.joint_velocities=q[1].copy()
                    env._set_robot_configuration(q[0])
                    planner.reset(env)
                    chain=planner.chain
                    bounds=np.array([env.lower_limits,env.upper_limits])
                    goal=np.r_[env.goal_position,env.goal_orientation]
                if core is None:
                    core=Task2Core(dict(chain=chain,bounds=bounds,goal=goal),q[0])
                if brakes is None:
                    brakes=Emergency(dict(chain=chain,bounds=bounds,goal=goal))
                    brakes.reset(q[0])
                reference=np.asarray(job['reference'],dtype=float).reshape(3,6)
                track,final,stop,diag,info=core.preview(job,reference)
                candidate_phase=1 if len(final)>0 else 0
                candidate=final if len(final)>0 else np.concatenate((track,stop))
                xyz=job['xyz'];vel=job['velocity'];age=max(0.,(job['now_ns']-job['human_ns'])*1.e-9)+job['handoff_delay_s']
                verdict='' if skip_geometry else exp.terminal_clear(candidate,xyz,vel,age,True)
                use_veto=False
                if verdict:
                    candidate=brakes.brake(reference)
                    verdict=exp.terminal_clear(candidate,xyz,vel,age,True)
                    candidate_phase=2
                    use_veto=True
                if not verdict and len(candidate)>0:
                    block,phase,terminal_end=core.resolve(job,reference,use_veto)
                    if skip_geometry:
                        # Research-only bypass. Keep DSAC, freshness, state,
                        # joint and Ruckig checks. Human/workstation clearance
                        # is intentionally not evaluated in this profile.
                        emergency=brakes.brake(block[-1,:3])
                        emergency_reason=''
                    elif phase==0 and not use_veto:
                        # This exact stop suffix was part of the already
                        # approved track+stop geometry sweep.
                        emergency=stop
                        emergency_reason=''
                    else:
                        emergency=brakes.brake(block[-1,:3])
                        # Check the exact executable prefix and backup in one
                        # time grid, including the prefix duration in human
                        # prediction for the braking samples.
                        emergency_reason=exp.terminal_clear(
                            np.concatenate((block, emergency)),xyz,vel,age,True)
                    frame=make_plan(job['action_seq'],job['feedback_seq'],job['action_seq'],job['human_seq'],
                      job['feedback_ns'],job['human_ns'],job['observed_ns'],job['issued_ns'],
                      mono_ns(),0,phase,reference,block,
                      terminal_end, 2,emergency)
                    if emergency_reason:
                        decision='no_safe_emergency'
                    else:
                        current_human = inputs.read('HUMAN_STATE', max_age_ms=1000)
                        current_action = inputs.read('DSAC_ACTION', max_age_ms=1000)
                        if mono_ns() >= frame.expires_ns:
                            decision = 'expired_before_publish'
                        elif (current_human is None or current_action is None or
                              (current_human.sequence, current_human.time_ns) !=
                              (frame.human_seq, frame.human_ns) or
                              (current_action.sequence, current_action.time_ns) !=
                              (frame.action_seq, frame.issued_ns)):
                            decision = 'superseded_before_publish'
                        else:
                            channel.publish(frame)
                            decision='brake_approved' if use_veto else 'approved'
                else:
                    decision='no_safe_candidate'
                if decision not in ('approved', 'brake_approved'):
                    core.reset(q[0])
                record(eventq,dict(kind='geometry_result',run=job['run'],decision=job['decision'],
                      feedback_seq=job['feedback_seq'],action_seq=job['action_seq'],human_seq=job['human_seq'],
                      start_ns=job['now_ns'],finish_ns=mono_ns(),elapsed_ms=(time.perf_counter_ns()-started)/1e6,
                      verdict=decision,reason=('geometry_bypassed' if skip_geometry else verdict),phase=candidate_phase,track_duration_ms=diag[2]*1000,
                      stop_duration_ms=diag[3],terminal_requested=bool(diag[6])))
            except Exception as ex:
                if core is not None:
                    core.close()
                    core = None
                record(eventq,dict(kind='geometry_error',run=job.get('run'),decision=job.get('decision'),
                    feedback_seq=job.get('feedback_seq'),action_seq=job.get('action_seq'),human_seq=job.get('human_seq'),
                    observed_ns=job.get('observed_ns'),issued_ns=job.get('issued_ns'),feedback_ns=job.get('feedback_ns'),
                    python_now_ns=mono_ns(),
                    finish_ns=mono_ns(),elapsed_ms=(time.perf_counter_ns()-started)/1e6,
                    verdict='rejected',reason=repr(ex),traceback=traceback.format_exc()))
    except Exception as ex:
        record(eventq,dict(kind='geometry_worker_error',reason=repr(ex),traceback=traceback.format_exc()))
    finally:
        if inputs:inputs.close()
        if channel:channel.close()
        if core:core.close()
        if brakes:brakes.close()
        if env:env.close()

def run_session(case,duration,fault,output,run_index,skip_geometry=False):
    scenario=case['scenario'];session='t2_'+uuid.uuid4().hex
    output.mkdir(parents=True,exist_ok=False)
    ctx=mp.get_context('spawn')
    jobq=ctx.Queue(maxsize=1);eventq=ctx.Queue(maxsize=4096);ready=ctx.Event()
    worker=None
    env=None;proc=None;sim_out=None;sim_err=None;safe_reader=None;channels=None
    rows=[];humanlog=[];actions=[];dropped=[];feedback_ages=[];accepted=0;decision=0
    postrun_discarded=[];worker_shutdown_timed_out=False
    start=0;previous_points=None;previous_capture=None;last_fb_seq=0;last_action_sent=0
    try:
        cfg=default_cfg();cfg['sim_hz']=1000
        env=Task(SENSOR_SEED,cfg)
        env.reset(options={'scenario':scenario})
        pose=Policy()
        for _ in range(10):pose(env._build_true_observation())
        m=get_planner('E');m.reset(env)
        model=np.r_[m.chain.ravel(),m.bounds[0],m.bounds[1],m.goal,env.joints].astype(float)
        model_data=dict(chain=m.chain.copy(),bounds=m.bounds.copy(),goal=m.goal.copy())
        channels=Channels(session,create=True,dll=ROOT/'build/controller/Release/cr35_ipc.dll')
        worker=ctx.Process(target=planning_worker,args=(session,jobq,eventq,ready,scenario,fault,skip_geometry,model_data))
        worker.start()
        ready_deadline=time.monotonic()+30
        while not ready.wait(.05):
            if not worker.is_alive():
                errors=[]
                while True:
                    try:errors.append(eventq.get_nowait())
                    except queue.Empty:break
                raise RuntimeError(f'geometry worker exited during initialization: {errors}')
            if time.monotonic()>ready_deadline:raise TimeoutError('geometry worker initialization')
        safe_reader=SafeChannel(NEXT_DLL,session,create=False,writer=False)
        logprefix=str(output/'controller')
        sim_out=(output/'simulator.stdout.log').open('w',encoding='utf8',buffering=1)
        sim_err=(output/'simulator.stderr.log').open('w',encoding='utf8',buffering=1)
        fault_after_s=(.12 if fault=='feedback_interruption' else
                       (.1 if fault!='normal' else 2.))
        proc=subprocess.Popen([str(SIM),session,str(duration),fault,logprefix,str(fault_after_s)],
            stdin=subprocess.PIPE,stdout=sim_out,stderr=sim_err,text=True,
            creationflags=subprocess.CREATE_NO_WINDOW)
        proc.stdin.write(' '.join(map(str,model.tolist()))+'\n');proc.stdin.flush();proc.stdin.close()
        ready_deadline=time.monotonic()+10.
        while time.monotonic()<ready_deadline and proc.poll() is None:
            sim_out.flush()
            if (output/'simulator.stdout.log').read_text(encoding='utf8').startswith('READY\n'):break
            time.sleep(.01)
        else:
            raise RuntimeError('simulator did not announce READY; see simulator.stdout.log')
        start=channels.now_ns()
        warm_deadline=time.monotonic()+2.
        while True:
            first_state=channels.read('ROBOT_STATE',max_age_ms=50)
            if first_state is not None:
                last_fb_seq=int(first_state.sequence)
                break
            if time.monotonic()>warm_deadline:raise TimeoutError('no initial simulated feedback')
            time.sleep(.001)
        start=channels.now_ns()
        # Phase the 10 Hz policy clock near the start of the controller's
        # 100 ms block, rather than 10 ms into it. This preserves the 100 ms
        # action interval while giving the next asynchronous preview nearly
        # one full block of lead time before the following handoff.
        period_ns=100_000_000;deadline=start+1_000_000
        for k in range(int(duration*10)+3):
            while True:
                try: rows.append(eventq.get_nowait())
                except queue.Empty: break
            if proc.poll() is not None:
                record(eventq,dict(kind='controller_exited_early',decision=k,
                                   return_code=proc.returncode,time_ns=channels.now_ns()))
                break
            target=deadline+k*period_ns
            while channels.now_ns()<target:time.sleep(.0001)
            # Read latest state without blocking the control process. A stale
            # sample means this planner cycle is discarded, never copied forward.
            state=channels.read('ROBOT_STATE',max_age_ms=50)
            now=channels.now_ns()
            if state is None or int(state.sequence)<=last_fb_seq:
                record(eventq,dict(kind='decision_miss',decision=k,time_ns=now,reason='missing_or_stale_feedback'))
                if channels.now_ns()-start>(duration+.2)*1e9:break
                continue
            last_fb_seq=int(state.sequence)
            feedback_ages.append((now-int(state.time_ns))/1e6)
            q=np.array(state.position);dq=np.array(state.velocity);ddq=np.array(state.acceleration)
            env.joints=q.copy();env.joint_velocities=dq.copy();env.step_count=k
            env._set_robot_configuration(q)
            elapsed=(now-start)*1e-9
            env._set_human_pose(env.human_phase+elapsed,env.human_base_position)
            points=env._human_keypoints()
            velocity=(points-previous_points)/max((now-previous_capture)*1e-9,1e-9) if previous_points is not None else np.zeros_like(points)
            previous_points=points.copy();previous_capture=now
            env.previous_human_keypoints=points.copy()
            env.human_keypoint_velocity=velocity.copy()
            fault_start=(.12 if fault=='feedback_interruption' else
                         (.1 if fault!='normal' else 2.))
            omit_human=fault=='human_timeout' and fault_start<=elapsed<fault_start+2.
            omit_action=fault=='action_loss' and fault_start<=elapsed<fault_start+2.
            if not omit_human:
                channels.human(k+1,now,points.ravel(),velocity.ravel())
                humanlog.append(dict(sequence=k+1,capture_ns=now,xyz=points.tolist(),velocity=velocity.tolist()))
            obs=env._build_true_observation(env._capsule_features(points))
            # Match the simulated phase to the next state only. A missing
            # decision never reuses an old action.
            action=pose(obs)
            issued=channels.now_ns()
            reference=np.array([q,dq,ddq],dtype=float)
            has_reference=True
            if int(state.action_sequence)>0 and int(state.phase)!=3:
                previous=safe_reader.read_after(0)
                if previous is None or int(previous.action_seq)!=int(state.action_sequence):
                    has_reference=False
                else:
                    previous_block=np.ctypeslib.as_array(previous.block).reshape(100,4,6)
                    reference=previous_block[-1,:3].copy()
            can_issue=(int(state.action_sequence)>=last_action_sent or int(state.phase) in (0,3))
            can_issue=can_issue and has_reference and int(state.phase)!=2
            sent_action=not omit_action and can_issue
            if sent_action:
                channels.action(k+1,action,issued)
                last_action_sent=k+1
                actions.append(dict(sequence=k+1,feedback_seq=last_fb_seq,feedback_ns=int(state.time_ns),
                   observed_ns=min(int(state.time_ns),now),issued_ns=issued,human_seq=(k+1 if not omit_human else k),
                   age_ms=(now-int(state.time_ns))/1e6,action=action.astype(float).tolist(),feedback=list(q),velocity=list(dq)))
            else:
                record(eventq,dict(kind='action_intentionally_dropped' if omit_action else 'decision_waiting_for_ack',
                                   decision=k,seq=k+1,time_ns=issued,active_action=int(state.action_sequence)))
            decision+=1
            if sent_action and not omit_human:
                job=dict(run=run_index,decision=k,action_seq=k+1,human_seq=k+1,feedback_seq=last_fb_seq,
                    feedback_ns=int(state.time_ns),human_ns=now,observed_ns=min(int(state.time_ns),now),
                    issued_ns=issued,now_ns=issued,state=np.array([q,dq,ddq]),reference=reference,
                    action=action.astype(float),
                    xyz=points.astype(float),velocity=velocity.astype(float),
                    handoff_delay_s=(.1 if int(state.phase) in (1,2) else 0.))
                try:jobq.put_nowait(job)
                except queue.Full:
                    try:old=jobq.get_nowait();dropped.append(old['decision'])
                    except queue.Empty:pass
                    try:jobq.put_nowait(job)
                    except queue.Full:dropped.append(k)
            env.previous_action=action.astype('f')
            if k%10==0:
                record(eventq,dict(kind='planner_feedback',decision=k,feedback_seq=last_fb_seq,
                    phase=int(state.phase),action_seq=int(state.action_sequence),age_ms=(now-int(state.time_ns))/1e6))
            if channels.now_ns()-start>(duration+.5)*1e9:break
        proc.wait(timeout=max(30.,duration+15.))
        sim_out.flush();sim_err.flush();sim_out.close();sim_err.close()
        stdout=(output/'simulator.stdout.log').read_text(encoding='utf8')
        stderr=(output/'simulator.stderr.log').read_text(encoding='utf8')
        if proc.returncode not in (0,2):
            raise RuntimeError(f'simulator exited {proc.returncode}: {stdout} {stderr}')
        if not (output/'controller_ticks.csv').exists():
            raise RuntimeError(f'simulator emitted no feedback file, exit={proc.returncode}: {stdout} {stderr}')
        actual_s=(channels.now_ns()-start)*1e-9
        for name,handle in [('ROBOT_STATE',None)]:pass
        # Complete the current offline preflight and drain its lifecycle event
        # before serializing results. A late answer may be recorded, but the
        # stopped consumer cannot activate it.
        while True:
            try:
                pending_job=jobq.get_nowait()
                if pending_job is not None:
                    postrun_discarded.append(pending_job.get('action_seq'))
            except queue.Empty:break
        try:jobq.put_nowait(None)
        except queue.Full:pass
        shutdown_deadline = time.monotonic() + 3
        while worker.is_alive() and time.monotonic() < shutdown_deadline:
            try: rows.append(eventq.get(timeout=.05))
            except queue.Empty: pass
            worker.join(0)
        if worker.is_alive():
            worker_shutdown_timed_out=True
            worker.terminate();worker.join()
        # Drain geometry events after the controller has exited.
        while True:
            try:rows.append(eventq.get_nowait())
            except queue.Empty:break
        feedback=[]
        with (output/'controller_ticks.csv').open(encoding='utf-8-sig') as f:
            feedback=list(csv.DictReader(f))
        aw=[int(float(x['wall_ns'])) for x in feedback]
        intervals=np.diff(aw)/1e6
        execution=np.asarray([int(float(x['exec_ns'])) for x in feedback])/1e6
        def percentiles(values):
            values=np.asarray(values,dtype=float)
            return ({k:float(np.percentile(values,p)) for k,p in zip(
                ('median','p95','p99','p999','max'),(50,95,99,99.9,100))} if len(values) else {})
        action_intervals=np.diff([int(a['issued_ns']) for a in actions])/1e6
        controller_events=[]
        with (output/'controller_events.csv').open(encoding='utf-8-sig') as f:
            controller_events=list(csv.DictReader(f))
        action_by_seq = {a['sequence']: a for a in actions}
        effective = [
            (int(event['wall_ns']) - action_by_seq[int(event['action_seq'])]['feedback_ns']) / 1e6
            for event in controller_events
            if int(event['event']) == 3 and int(event['action_seq']) in action_by_seq
        ]
        event_counts={str(i):sum(int(x['event'])==i for x in controller_events)
                      for i in range(1,17)}
        summary=dict(run=run_index,fault=fault,requested_s=duration,actual_s=actual_s,
             fault_after_s=fault_after_s,controller_exit=proc.returncode,
             postrun_geometry_jobs_discarded=postrun_discarded,
             geometry_worker_shutdown_timed_out=worker_shutdown_timed_out,
             controller_stdout=stdout.strip(),controller_stderr=stderr.strip(),
             actions_sent=len(actions),geometry_requests=decision,geometry_queue_replacements=len(dropped),
             replaced_decisions=dropped,feedback_ticks=len(feedback),
             feedback_hz=(1000/intervals.mean() if len(intervals) else None),
             feedback_interval_ms=({**percentiles(intervals),'min':float(np.min(intervals))} if len(intervals) else {}),
             controller_cycle_compute_ms=percentiles(execution),
             exceed={str(t):int(np.sum(intervals>t)) for t in (1,1.5,2,5)},
             dsac_feedback_age_ms=percentiles(feedback_ages),
             action_interval_ms=percentiles(action_intervals),
             feedback_to_effective_action_ms=percentiles(effective),
             controller_event_counts=event_counts,
             approved=sum(r.get('verdict') in ('approved','brake_approved') for r in rows),
             rejected=sum(r.get('verdict')=='no_safe_candidate' for r in rows),
             geometry_errors=sum(r.get('kind')=='geometry_error' for r in rows),
             decisions_over_100_ms=sum(r.get('elapsed_ms',0)>100 for r in rows if r.get('kind') in ('geometry_result','geometry_error')),
             geometry_wall_ms=({k:float(np.percentile([r['elapsed_ms'] for r in rows if r.get('kind')=='geometry_result'],p)) for k,p in zip(('median','p95','p99','max'),(50,95,99,100))} if any(r.get('kind')=='geometry_result' for r in rows) else {}),
             is_hard_realtime=False)
        with (output/'actions.jsonl').open('w',encoding='utf8') as f:
            for x in actions:f.write(json.dumps(x)+'\n')
        with (output/'humans.jsonl').open('w',encoding='utf8') as f:
            for x in humanlog:f.write(json.dumps(x)+'\n')
        with (output/'events.jsonl').open('w',encoding='utf8') as f:
            for x in rows:f.write(json.dumps(x)+'\n')
        save(output/'summary.json',summary)
        if proc.returncode not in (0,2):raise RuntimeError(f'simulator failed {summary}')
        return summary
    finally:
        if jobq:
            try:jobq.put_nowait(None)
            except queue.Full:pass
        if worker is not None and worker.is_alive():worker.join(3)
        if worker is not None and worker.is_alive():worker.terminate();worker.join()
        if proc and proc.poll() is None:proc.kill();proc.wait()
        if proc:
            for stream in (sim_out,sim_err):
                if stream and not stream.closed:stream.close()
        if env:env.close()
        if safe_reader:safe_reader.close()
        if channels:channels.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT/'closed_loop')
    p.add_argument('--seconds',type=float,default=60.)
    p.add_argument('--profile',choices=['normal','geometry_delay','action_loss','human_timeout','feedback_interruption'],default='normal')
    p.add_argument('--skip-geometry',action='store_true',help='offline research profile only; disables human/workstation geometry clearance')
    p.add_argument('--runs',type=int,default=1)
    p.add_argument('--scenario',type=int,default=701000000)
    args=p.parse_args()
    verify_archive();cases={r['scenario']['scenario_id']:r for r in selected()[0]}
    if args.scenario not in cases:raise ValueError('scenario must belong to frozen 20-case regression cohort')
    if args.profile=='feedback_interruption':
        args.seconds=max(args.seconds,.2)
    root=args.out.resolve();root.mkdir(exist_ok=False,parents=True)
    summaries=[]
    for i in range(args.runs):
        summaries.append(run_session(cases[args.scenario],args.seconds,args.profile,root/f'{args.profile}_{i+1}',i+1,args.skip_geometry))
    save(root/'runs.json',summaries)
    print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()

