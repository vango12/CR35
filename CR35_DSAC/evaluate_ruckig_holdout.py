"""Independent replay of the frozen v5 research set. No optimization or model selection."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import time

from evaluate_ruckig import (BASELINE, CONTRACT, DLL, LIMITS, ROOT, OUT, V5, SENSOR, setup, evaluate,
                             verify, read, save, sha, write_csv)
from common import stats


def run(group, root, workers):
    verify()
    split = V5 / "data/test.json"
    cases = read(split)
    if len(cases) != 200 or any(r['scenario']['split'] != 'test' for r in cases):
        raise ValueError('unexpected research set')
    if sha(BASELINE) != read(V5/'holdout/binding.json')['models']['balanced_101']:
        raise ValueError('wrong reference model')
    model = BASELINE if group in ('A', 'B') else root/'tune/actor.pt'
    folder = root/'holdout'/group
    folder.mkdir(exist_ok=True, parents=True)
    spec = dict(group=group, model=sha(model), contract=sha(CONTRACT), dll=sha(DLL),
                test=sha(split), n=len(cases), limits=list(LIMITS),
                noise=SENSOR if group == 'D' else {}, seed=767, control_hz=10, reference_hz=1000,
                sources={p.name:sha(p) for p in [Path(__file__), ROOT/'evaluate_ruckig.py',
                        ROOT/'cr35_ruckig_env.py', ROOT.parent/'cr35_runtime/policy_inference.py',
                        ROOT/'cr35_env.py']})
    protocol = folder/'protocol.json'
    if protocol.exists() and read(protocol) != spec:
        raise ValueError('incompatible results directory')
    save(protocol, spec)
    start = time.perf_counter()
    pending = [r for r in cases if not (folder / f"{r['scenario']['scenario_id']}.json").exists()]
    if pending:
        with ProcessPoolExecutor(max_workers=workers, initializer=setup, initargs=(group,model)) as pool:
            futures = [pool.submit(evaluate, r, folder) for r in pending]
            for i, future in enumerate(as_completed(futures), len(cases)-len(pending)+1):
                future.result()
                if i % 10 == 0:
                    print(group, i, 'elapsed_s', round(time.perf_counter()-start), flush=True)
    rows = [read(folder / f"{r['scenario']['scenario_id']}.json") for r in cases]
    if group == 'A':
        import json
        original = (V5/'holdout/balanced_101/episodes.jsonl').read_text(encoding='utf8').splitlines()
        prior = {r['scenario_id']:r for r in map(json.loads, original)}
        for r in rows:
            for k in ('steps','success','timeout','collision','collision_type'):
                if prior[r['scenario_id']][k] != r[k]:
                    raise ValueError('research baseline mismatch')
    write_csv(folder/'episodes.csv', rows)
    summary = stats(rows)
    save(folder/'summary.json', summary)
    print(group, {k:summary['overall'][k] for k in ('n','successes','collisions','timeouts','errors')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('groups', nargs='+', choices=['A','B','C','D'])
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    for group in args.groups:
        run(group, args.output.resolve(), args.workers)
