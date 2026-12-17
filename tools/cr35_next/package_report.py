"""Finalize task-1 evidence after the final rebuilt core passes all replay checks."""
from pathlib import Path
import hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[2]
task=ROOT/sys.argv[1]
run=task/'RESULTS.md'
source=list((ROOT/'controller/next').rglob('*'))
source=[p for p in source if p.is_file()]
generated=[task/p for p in ['baseline.log','tconfig.log','tbuild.log','ctest_final.log','core_tests_final.log','baseline_final.log','batch_comparison.csv','compare_finalbuild.log','replay_finalbuild.log','archive.json']]
inputs=[ROOT/'CR35_DSAC/runs/frozen20/cohort.json',
        ROOT/'CR35_DSAC/runs/jerk_sweep20/protocol.json',
        ROOT/'CR35_DSAC/runs/jerk_sweep20/E/timing_summary.csv',
        ROOT/'CR35_DSAC/runs/jerk_sweep20/E/feedback/summary.json']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
doc=dict(task='01',status='running_replay' if not (task/'closed_loop_comparison.csv').exists() else 'verified',
 run_id=task.name,source_files={str(p.relative_to(ROOT)):sha(p) for p in source},
 logs={str(p.relative_to(ROOT)):sha(p) for p in generated if p.exists()},
 input_evidence={str(p.relative_to(ROOT)):sha(p) for p in inputs},
 archive=run.exists(),read_only_evidence=sha(task/'archive.json'))
(task/'artifacts.json').write_text(json.dumps(doc,indent=2),encoding='utf8')
print(task/'artifacts.json')
