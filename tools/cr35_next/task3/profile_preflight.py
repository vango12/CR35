"""Task-3 read-only replay of the frozen E traces with terminal preflight timing."""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
import pybullet as pb

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'controller/terminal/jerk_sweep'),str(ROOT/'controller/terminal'),str(ROOT)]
import run
import experiment as exp
from run import RESULT, selected, folder, get_planner, read, sha
from cr35_runtime.policy_inference import Policy
from cr35_env import JOINT_LIMIT_RAD, JOINT_MAX_SPEED_RAD_S

POINT_RADIUS_M=1.0e-6

def endpoint_origin_hits_m6(env,path):
    """Only query the Link7 frame origin against the M6 collision geometry.

    A 1 um sphere is used as the numerical point proxy required by PyBullet's
    closest-point API. This omits the tool volume, all other robot links,
    other fixtures and human capsules by design.
    """
    shape=pb.createCollisionShape(pb.GEOM_SPHERE,radius=POINT_RADIUS_M,physicsClientId=env.client)
    point=pb.createMultiBody(baseMass=0,baseCollisionShapeIndex=shape,basePosition=[0,0,0],physicsClientId=env.client)
    try:
      for sample in path:
        env._set_robot_configuration(sample[0])
        origin,_=env._robot_pose()
        pb.resetBasePositionAndOrientation(point,origin,[0,0,0,1],physicsClientId=env.client)
        if pb.getClosestPoints(point,env.scene_ids['m6'],POINT_RADIUS_M,physicsClientId=env.client):
          return True
      return False
    finally:pb.removeBody(point,physicsClientId=env.client)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    assert sha(run.dll('E'))==read(RESULT/'protocol.json')['binaries']['E']
    cfg=exp.default_cfg();cfg['sim_hz']=1000
    exp.env=exp.Task(767,cfg);exp.policy=Policy();exp.planner=get_planner('E')
    env=exp.env;clock=time.perf_counter_ns;rows=[];component=[]
    def measured(path,xyz,velocity,age,check_static):
      stage={'set_configuration_ns':0,'m6_point_query_ns':0}
      old_set=env._set_robot_configuration
      def timed_set(q):
       z=clock();v=old_set(q);stage['set_configuration_ns']+=clock()-z;return v
      env._set_robot_configuration=timed_set
      t0=clock();hit=False
      # The requested profile checks only the Link7 frame origin against M6.
      point_shape=pb.createCollisionShape(pb.GEOM_SPHERE,radius=POINT_RADIUS_M,physicsClientId=env.client)
      point=pb.createMultiBody(baseMass=0,baseCollisionShapeIndex=point_shape,basePosition=[0,0,0],physicsClientId=env.client)
      try:
       for sample in path:
        env._set_robot_configuration(sample[0]);origin,_=env._robot_pose()
        pb.resetBasePositionAndOrientation(point,origin,[0,0,0,1],physicsClientId=env.client)
        q0=clock();hits=pb.getClosestPoints(point,env.scene_ids['m6'],POINT_RADIUS_M,physicsClientId=env.client);stage['m6_point_query_ns']+=clock()-q0
        if hits:hit=True;break
       verdict='m6_origin_point' if hit else ''
      finally:
       pb.removeBody(point,physicsClientId=env.client)
       stage['total_ns']=clock()-t0;env._set_robot_configuration=old_set
      stage.update(path_points=len(path),check_static_requested=check_static,
                   check_rule='link7_origin_point_vs_m6_only',point_proxy_radius_m=POINT_RADIUS_M,
                   age_ms=age*1000,verdict=verdict)
      component.append(stage);return verdict
    exp.terminal_clear=measured
    try:
      for lag in (0,100,200):
       for rec in selected()[0]:
        sid=rec['scenario']['scenario_id'];dest=out/'replay';(dest/f'pass_goal_{lag}').mkdir(parents=True,exist_ok=True)
        result=exp.run_case(rec,3,lag//100,dest)
        source=folder(RESULT,'E',lag)/f'{sid}.json';base=read(source)
        rows.append(dict(scenario_id=sid,delay_ms=lag,outcome=result['outcome'],samples=result['samples'],
                         baseline_outcome=base['outcome'],baseline_samples=base['samples'],
                         match=(result['outcome']==base['outcome'] and result['samples']==base['samples'])))
      with (out/'profile.csv').open('w',newline='',encoding='utf-8-sig') as f:
       w=csv.DictWriter(f,fieldnames=list(component[0]));w.writeheader();w.writerows(component)
      with (out/'replay_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
       w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
      print(json.dumps({'episodes':len(rows),'preflight_calls':len(component),'baseline_matches':sum(x['match'] for x in rows),
          'over100':sum(x['total_ns']>100_000_000 for x in component),'outcome_mismatches':[x for x in rows if not x['match']],
          'output':str(out)},indent=2))
    finally:exp.terminal_clear=measured;env.close()
if __name__=='__main__':main()
