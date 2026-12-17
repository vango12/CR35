"""Read-only integrity check for the frozen E comparison. Never recompile the archive."""
import csv
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
TERMINAL=ROOT/'controller/terminal'
sys.path.insert(0,str(TERMINAL/'jerk_sweep'))
from run import RESULT, protocol, read, sha, get_planner, selected, folder, DELAYS, dll
from cohort import BASELINE,SCENES,CONTRACT, ORIGINAL

def verify_archive():
    spec=read(RESULT/'protocol.json')
    data={}
    def check(p,expected):
        digest=sha(p) if p.is_file() else 'missing'
        data[str(p.relative_to(ROOT))]=dict(expected=expected,actual=digest,match=digest==expected)
    for path,key in [(BASELINE,'actor'),(SCENES,'validation'),(CONTRACT,'contract'),(ORIGINAL,'source_csv')]:
        check(path,spec[key])
    for f,h in spec['sources'].items():check(ROOT/f,h)
    for group,h in spec['binaries'].items():check(dll(group),h)
    with (RESULT/'episodes.csv').open(encoding='utf-8-sig') as stream:
        cases=[r for r in csv.DictReader(stream) if r['group']=='E']
    for r in cases:
        file=folder(RESULT,'E',int(r['delay_ms']))/(r['scenario_id']+'.npz')
        check(file,r['trace_sha256'])
    mismatches=[p for p,v in data.items() if not v['match']]
    if mismatches:raise RuntimeError(json.dumps({p:data[p] for p in mismatches},indent=2))
    if len(cases)!=60 or protocol()!=spec:raise RuntimeError("protocol or cohort drift")
    expected={(s['scenario_id'],lag) for s in spec['cases'] for lag in DELAYS}
    if expected!={(int(r['scenario_id']),int(r['delay_ms'])) for r in cases}:
        raise ValueError("missing scene or delay")
    lib=get_planner('E')
    if lib.lib.jerk_limit()!=100 or spec['beta']!=.5 or spec['limits']!=[1,2]:
        raise ValueError("wrong E runtime")
    return dict(checks=data,protocol_sha256=sha(RESULT/'protocol.json'),cases=len(cases),
                runtime_jerk=lib.lib.jerk_limit(),protocol=spec)

if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=True)
    try:
        data=verify_archive()
    except Exception as e:
        (out/'integrity_error.txt').write_text(str(e),encoding='utf8')
        raise
    (out/'archive.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print('PASS',len(data['checks']),'SHA256 checks, original protocol, 60 E cases, loaded jerk',data['runtime_jerk'])
