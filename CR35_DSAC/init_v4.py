"""Initialize a fresh timing experiment with a longer simulator-only feasibility horizon."""
import hashlib,json,shutil
from pathlib import Path
import yaml
from freeze_dynamic import RUN as BASE,read,save,digest
from dynamic_train import RUN_ROOT as DUMMY
import os
ROOT=Path(__file__).resolve().parent
V3=ROOT/"runs"/"dynamic_timing_v3"
V4=ROOT/"runs"/"dynamic_timing_v4"
if V4.exists(): raise RuntimeError("dynamic_timing_v4 already exists")
V4.mkdir()
for name in ("environment.json","train.json","validation.json","test.json","preflight_train.json","preflight_validation.json","preflight_test.json","teacher.npz"):
 shutil.copy2(V3/name,V4/name)
protocol=read(V3/"protocol.json")
protocol.update(frozen_at="2026-12-14T08:20:00+00:00",horizon_steps=20,preview_ticks=12,
                population="Version 4 simulator experiment with 2 s known-motion continuation feasibility, 6-scene DSAC-v3 development test frozen before fit.",
                prior_test_excluded=digest(V3/"test.json"),
                seeds=[401,402,403],validation_interval=5000,max_steps=20000)
save(V4/"protocol.json",protocol)
cfg=read(V4/"environment.json")
cfg["baseline_progress_control"]=True
cfg["human_velocity_observation"]=True
(V4/"environment.json").write_text(json.dumps(cfg,indent=2))
print("Created V4",V4,protocol["horizon_steps"],digest(V4/"test.json"))
