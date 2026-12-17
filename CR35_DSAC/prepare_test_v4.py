"""Prepare a new test set for the 2-second continuation-mask policy."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import hashlib,json,os
from pathlib import Path
import numpy as np
from expand_dynamic_splits import mutate,signature,within_region
from freeze_dynamic import read,save,digest
from timing_env import Timing,find_path
ROOT=Path(__file__).resolve().parent
RUN=ROOT/"runs"/"dynamic_timing_v4"
SOURCE=ROOT/"runs"/"dynamic_timing_v3"
COUNTS={True:35,False:15}
def build(job):
 hole,block=job
 seed=891000+100*hole+block
 rng=np.random.default_rng(seed)
 sources=[x for x in read(SOURCE/"train.json") if x["hole"]==hole]
 sim=Timing()
 out=[];counts=Counter()
 try:
  for i in range(3000):
   src=sources[int(rng.integers(len(sources)))]
   scenario=mutate({"scenario":src},rng,"test",seed*10000+i)
   scenario["hole"]=hole;scenario["scenario_id"]=9000000+seed*10000+i
   if not within_region(scenario):continue
   sim.reset(scenario)
   if sim.start_collision:continue
   nominal=[];event=""
   while not event and sim.t<160:
    event,_=sim.step(1);nominal.append(1)
   blocked=event!="success"
   if blocked != bool(block):continue
   sim.reset(scenario)
   path=find_path(sim)
   if path is None or len(path)>160:continue
   for gate in path:
    event,_=sim.step(gate)
    if event:break
   if event!="success":continue
   out.append(dict(scenario=scenario,nominal={"outcome":"collision" if blocked else "success",
                                              "steps":len(nominal)},
                   plan=list(path),offline_success=True))
   counts[blocked]+=1
   save(RUN/f"testpool_{seed}.json",out)
   if len(out)%5==0:print("TESTPOOL",seed,len(out),counts,flush=True)
   if counts[True]>=COUNTS[True] and counts[False]>=COUNTS[False]:return seed
  raise RuntimeError(f"Insufficient V4 test subset {hole}/{block}: {counts}")
 finally:sim.close()
def main():
 envmanifest=read(RUN/"protocol.json")
 with ProcessPoolExecutor(max_workers=4) as pool: seeds=list(pool.map(build,[(1,0),(1,1),(2,0),(2,1)]))
 test=[x for seed in seeds for x in read(RUN/f"testpool_{seed}.json")]
 old=[x for split in ("train","validation","test") for x in read(SOURCE/f"{split}.json")]
 keys={signature(x) for x in old}
 profiles={tuple(x["base_m"]) for x in old}
 for x in test:
  assert signature(x["scenario"]) not in keys and tuple(x["scenario"]["base_m"]) not in profiles
  keys.add(signature(x["scenario"]));profiles.add(tuple(x["scenario"]["base_m"]))
 assert len(test)==100 and sum(x["nominal"]["outcome"]=="collision" for x in test)==70
 save(RUN/"test.json",[x["scenario"] for x in test])
 save(RUN/"preflight_test.json",test)
 envmanifest["manifests"]["test"]={"count":100,"sha256":digest(RUN/"test.json")}
 envmanifest["screening_seeds"]={"test_v4":seeds}
 envmanifest["population"]="Per hole, 35 zero-residual collision scenarios and 15 zero-residual clear scenarios. All have independent time-expanded collision-free plans. Completely excluded V2/V3 train/validation/test profiles."
 envmanifest["prior_test_excluded"]=digest(SOURCE/"test.json")
 save(RUN/"protocol.json",envmanifest)
 print("V4 TEST FROZEN",Counter((x["scenario"]["hole"],x["nominal"]["outcome"]) for x in test),digest(RUN/"test.json"),flush=True)
if __name__=="__main__":main()
