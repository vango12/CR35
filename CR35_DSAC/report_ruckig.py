"""Reconcile per-scene ledgers, compare paired outcomes and plot offline reference data."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import json
import hashlib

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'runs/ruckig_comparison'
FORMAL = ROOT/'runs/joint_delta_avoidance_v1/formal'
GROUPS = ('A', 'B', 'C', 'D')
LABELS = dict(A='原策略＋线性插值', B='原策略＋Ruckig', C='微调策略＋Ruckig', D='微调＋延迟和噪声',
              A_dense='线性插值加密复核')


def read(file):
    return json.loads(file.read_text(encoding='utf-8-sig'))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def csv_write(file, rows):
    with file.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verdict(r):
    if r['success']:
        return 'success'
    return r['collision_type'] or ('timeout' if r['timeout'] else 'missed_bypass')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(folder, group, cases, model, dll, split):
    path = folder/group
    cfg = read(path/'protocol.json')
    check(cfg['model'] == model and cfg['dll'] == dll and cfg['n'] == len(cases), 'model/dll/count')
    check(cfg[split] == digest(FORMAL/f'v5/data/{split}.json'), 'dataset checksum')
    check(cfg['noise'] == (dict(delay_steps=1,noise_m=.005) if group=='D' else {}), 'sensors')
    data = [read(p) for p in sorted(path.glob('70*.json'))]
    check(len(data)==len(cases) and [r['scenario_id'] for r in data]==sorted(cases), 'pairing')
    for r in data:
        s = cases[r['scenario_id']]
        check(all(r[k]==s[k] for k in ('hole','kind','family','blocked','must_bypass')), 'case mismatch')
        check(not r['exception'] and 1<=r['steps']<=160 and 0<r['seconds']<=16, 'invalid trial')
        check(r['collision']==bool(r['collision_type']) and
              sum([r['collision'], r['success'], r['timeout']])<=1, 'inconsistent outcome')
        check(all(np.isfinite(v) for v in r.values() if isinstance(v,float)), 'nonfinite row')
        if r['success']:
            check(r['position_mm'] <= 3 and r['orientation_deg'] <= 2 and
                  (not s['must_bypass'] or r['spatial']), 'success criteria')
        if group not in ('A','A_dense'):
            check(r['samples']==r['sweep_checks']==round(r['seconds']*1000), 'missing 1 ms sample')
            peaks = [r[k] for k in ('peak_velocity_rad_s','peak_acceleration_rad_s2','peak_jerk_rad_s3')]
            check(np.all(np.array(peaks) <= np.asarray(cfg['limits'])+1e-8), 'reference limits')
    summary = read(path/'summary.json')['overall']
    for key, field in [('successes','success'),('collisions','collision'),('timeouts','timeout')]:
        check(summary[key]==sum(r[field] for r in data),'disagreement with summary')
    return data


def summary(group, data):
    n = len(data)
    counts = Counter(map(verdict, data))
    success = counts['success']
    human = counts['human'] + counts['tool_human']
    collisions = sum(r['collision'] for r in data)
    arrival = [r['seconds'] for r in data if r['success']]
    bypass = [r for r in data if r['must_bypass']]
    gaps = np.array([r['min_capsule_m'] for r in data])
    return dict(group=group, n=n, successes=success, success_pct=100*success/n,
                collisions=collisions, collision_pct=100*collisions/n, human_contacts=human,
                other_contacts=collisions-human, timeouts=counts['timeout'],
                missed_bypass=counts['missed_bypass'], bypass_cases=len(bypass),
                bypass_successes=sum(r['success'] for r in bypass), mean_min_gap_mm=1000*gaps.mean(),
                worst_gap_mm=1000*gaps.min(), mean_arrival_success_s=np.mean(arrival) if arrival else None,
                mean_goal_rmse_rad=np.mean([r['goal_rmse_rad'] for r in data]),
                mean_end_goal_rmse_rad=np.mean([r['end_goal_rmse_rad'] for r in data]),
                max_velocity_rad_s=max(r['peak_velocity_rad_s'] for r in data),
                max_acceleration_rad_s2=max(r['peak_acceleration_rad_s2'] for r in data),
                max_jerk_rad_s3=max(r['peak_jerk_rad_s3'] for r in data),
                collision_checks=sum(r['sweep_checks'] for r in data))


def compare(left, right, tables):
    pairs = list(zip(tables[left],tables[right]))
    both = [(a,b) for a,b in pairs if a['success'] and b['success']]
    gain = sum(int(b['success'] and not a['success']) for a,b in pairs)
    lost = sum(int(a['success'] and not b['success']) for a,b in pairs)
    rng = np.random.default_rng(20261215)
    # Resample matched scenarios within each hole and motion type.
    strata = {}
    for a,b in pairs:
        strata.setdefault((a['hole'],a['kind']),[]).append(int(b['success'])-int(a['success']))
    sims = np.zeros(10000)
    for key, values in sorted(strata.items()):
        sims += rng.choice(values,(10000,len(values)),replace=True).sum(axis=1)
    lo,hi = np.percentile(sims * 100 / len(pairs),[2.5,97.5])
    return dict(pair=right+'-'+left, n=len(pairs), gained=gain, lost=lost, both=len(both),
                diff_pp=(gain-lost)*100/len(pairs), low_pp=lo, high_pp=hi,
                earlier_s=np.mean([a['seconds'] for a,b in both]) if both else None,
                later_s=np.mean([b['seconds'] for a,b in both]) if both else None,
                gap_change_mm=1000*np.mean([b['min_capsule_m']-a['min_capsule_m'] for a,b in pairs]))


def analyze(root, split):
    folder = root if split=='validation' else root/'holdout'
    records = read(FORMAL/f'v5/data/{split}.json')
    cases = {r['scenario']['scenario_id']:r['scenario'] for r in records}
    check(len(cases) == (128 if split=='validation' else 200),'unexpected split size')
    train = read(root/'tune/actor.json')
    check(train['sha256']==digest(root/'tune/actor.pt'),'actor mismatch')
    baseline = digest(FORMAL/'long500k/run/actor_020000.pt')
    check(train['parent_sha256']==baseline,'wrong parent')
    dll = read(root/'tune/settings.json')['dll']
    tables = {}
    for group in GROUPS:
        tables[group] = audit(folder,group,cases,baseline if group in 'AB' else train['sha256'],dll,split)
    if split=='validation':
        dense = audit(folder,'A_dense',cases,baseline,dll,split)
        check(list(map(verdict,dense))==list(map(verdict,tables['A'])),'linear resampling changed outcomes')
    rows = []
    for paired in zip(*tables.values()):
        first = paired[0]
        row = {k:first[k] for k in ['scenario_id','hole','kind','family','blocked','must_bypass']}
        for g,r in zip(GROUPS,paired):
            row[g] = verdict(r)
            for key in ('seconds','min_capsule_m','goal_rmse_rad','position_mm','orientation_deg'):
                row[g+'_'+key] = r[key]
        rows.append(row)
    stats = [summary(g,tables[g]) for g in GROUPS]
    contrasts = [compare(a,b,tables) for a,b in [('A','B'),('B','C'),('C','D')]]
    csv_write(folder/'paired.csv',rows)
    csv_write(folder/'comparison.csv',stats)
    csv_write(folder/'contrasts.csv',contrasts)
    csv_write(folder/'failures.csv',[r for r in rows if any(r[g]!='success' for g in GROUPS)])
    return stats,contrasts


def report(root):
    train = read(root/'tune/actor.json')
    lines = ['# CR35-35/2.2C 联合仿真对照','',
             '采用同一批起点、工件位姿、目标孔和动态人体轨迹，逐场景配对。A、B 固定为原 50 万步任务的第 20,000 步 Actor。C 从该 Actor 开始在 Ruckig 环境微调，D 共用 C 权重。','',
             f"微调使用种子 101、{train['step']:,} 个训练交互步、{train['substeps']:,} 个 1 ms 子步、{train['updates']:,} 次双 Critic 更新和 {train['actor_updates']} 次 Actor 更新。Critic 重新初始化，使用冻结的原 Actor 作正则约束，训练只采样 v5 训练分区。末次模型直接评估。",'',
             'D 将人体观测延迟一帧（100 ms），按每个 XYZ 分量独立加入标准差 5 mm 的零均值高斯噪声。首帧重复使用至下一帧可得，速度按可用帧后向差分计算，胶囊间距和方向重新计算。碰撞和奖励使用同步真值。扰动量为实验设定。','']
    for split,title,prefix in [('validation','验证集',''),('test','独立研究集','holdout/')]:
        stats, contrasts = analyze(root,split)
        lines += ['## '+title,'','|组别|首次成功|碰撞|涉及人体|超时|必须绕行成功|成功平均用时 s|',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for r in stats:
            g = r['group']
            lines.append(f"|{g} {LABELS[g]}|{r['successes']}/{r['n']} ({r['success_pct']:.2f}%)|{r['collisions']} ({r['collision_pct']:.2f}%)|{r['human_contacts']}|{r['timeouts']}|{r['bypass_successes']}/{r['bypass_cases']}|{r['mean_arrival_success_s']:.2f}|")
        lines += ['', '|组别|平均最小间距 mm|最差间距 mm|目标 RMSE rad|步末目标 RMSE rad|峰值加速度 rad/s²|峰值 jerk rad/s³|',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for r in stats:
            lines.append(f"|{r['group']}|{r['mean_min_gap_mm']:.2f}|{r['worst_gap_mm']:.2f}|{r['mean_goal_rmse_rad']:.5f}|{r['mean_end_goal_rmse_rad']:.6f}|{r['max_acceleration_rad_s2']:.3f}|{r['max_jerk_rad_s3']:.1f}|")
        lines += ['','|后组减前组|转为成功|转为失败|成功率差及 95% 区间（百分点）|共同成功数|共同成功平均用时 s|',
                  '|---|---:|---:|---:|---:|---:|']
        for r in contrasts:
            lines.append(f"|{r['pair']}|{r['gained']}|{r['lost']}|{r['diff_pp']:+.2f} [{r['low_pp']:+.2f}, {r['high_pp']:+.2f}]|{r['both']}|{r['earlier_s']:.2f} → {r['later_s']:.2f}|")
        lines += ['',f"[全部指标]({prefix}comparison.csv) · [逐场景配对]({prefix}paired.csv) · [失败场景]({prefix}failures.csv) · [配对差异]({prefix}contrasts.csv)",'']
    ab = contrasts[0]
    if (root/'comparison.png').exists():
        lines[2:2] = ['![研究集各组成功、接触、超时与间距](comparison.png)','']
    lines[2:2] = [f"200 个研究场景中，原策略改用 Ruckig 后，首次成功率变化 {ab['diff_pp']:+.1f} 个百分点。两组共同成功的 {ab['both']} 个场景中，平均到达时间从 {ab['earlier_s']:.2f} s 变为 {ab['later_s']:.2f} s。每回合最小胶囊间距的均值变化 {ab['gap_change_mm']:+.1f} mm。",'',
                  '四组均出现人体接触。当前结果只用于仿真研究，实机跟踪、网络周期和停机距离仍待验证。','']
    lines += ['## 首次达标后的制动复查','',
              '在首次达标时立即请求 Ruckig 减速，人体继续按原轨迹运动，逐毫秒复查，直至六轴参考速度、加速度均归零或首次接触。制动时间单独计算。线性组缺少对应的制动控制状态，原评分单列。','',
              '|分区|组别|首次达标|制动中接触|停稳且仍满足容差|平均制动规划时长 ms|最长 ms|',
              '|---|---|---:|---:|---:|---:|---:|']
    contacts = []
    for name, folder, n in [('验证',root,128),('研究',root/'holdout',200)]:
        for group in 'BCD':
            braking = folder/'braking'
            s = read(braking/f'{group}_summary.json')
            rows = [read(p) for p in sorted(braking.glob(group+'_70*.json'))]
            original = [read(p) for p in sorted((folder/group).glob('70*.json'))]
            check({r['scenario_id'] for r in rows}=={r['scenario_id'] for r in original if r['success']},
                  'missing braking record')
            check(s['n']==len(rows) and s['stopped_inside']==sum(r['inside_tolerance'] for r in rows)
                  and s['contacts']==sum(bool(r['contact']) for r in rows), 'braking totals')
            check(s['max_replay_diff']<1e-10 and s['max_arrival_diff']<1e-8,'arrival mismatch')
            lines.append(f"|{name}|{group}|{s['n']}|{s['contacts']}|{s['stopped_inside']}/{n}|{s['mean_brake_ms']:.1f}|{s['max_brake_ms']}|")
            for r in rows:
                if r['contact']:
                    contacts.append(f"- {name}集 {group} 组 {r['scenario_id']} 在达标后 {r['checked_ms']} ms 发生 {r['contact']} 接触。")
    lines += ['', *contacts, '', '[验证集制动明细](braking/) · [研究集制动明细](holdout/braking/) · [接触逐毫秒复核](holdout/braking/B_contacts.csv)', '',
              '## 控制器复核','']
    if (root/'ipc.json').exists() and (root/'policy_ipc.json').exists():
        ipc, policy = read(root/'ipc.json'), read(root/'policy_ipc.json')
        lines += [f"三次 Windows 双进程回环平均频率为 {min(x['approx_hz'] for x in ipc):.2f}–{max(x['approx_hz'] for x in ipc):.2f} Hz，最长单次间隔 {max(x['max_interval_us'] for x in ipc)/1000:.3f} ms。另用原 DSAC 权重发送并确认 {policy['acknowledged']} 个动作，平均发令间隔 {policy['interval_ms'][1]:.2f} ms。回环模拟器以本机时钟调度，联合仿真用固定 1 ms 仿真步长。",'',
                  '[跨进程故障测试](ipc.json) · [策略回环记录](policy_ipc.json) · [微调模型与参数](tune/actor.json)','']
    if (root/'replay_check.json').exists():
        checked = read(root/'replay_check.json')
        lines += [f"重链接后的仿真库复放 {checked['traces']} 条轨迹，共 {checked['samples']:,} 个六轴采样点。位置、速度、加速度、jerk 与保存结果的最大绝对差为 {checked['max_abs_difference']:.3g}。同时核对 D 组延迟和噪声后的关键点及速度。[逐样本复查](replay_check.json)", '']
    lines += [
              '## 如何解读','',
              '- 每回合最多 160 个 100 ms 决策步。按原协议，首次达到 3 mm、2° 且全程无接触即完成位姿任务，必须绕行场景还要求七连杆空间偏离达标。到达时允许残余速度，未考核制动后的定位和接触。',
              '- A 保留原插值与碰撞采样，验证集另以 1 ms 检查全部线性路径，逐例成败及碰撞类别一致。A 的速度、加速度和 jerk 由线性轨迹在 1 ms 网格上差分估算，包含初始静止到运动的切换。终止分数步四舍五入到最近毫秒。线性折点的差分峰值随采样周期改变。',
              '- B/C/D 采用同一 C++ Ruckig 0.15.3 实现，逐轴速度、加速度和 jerk 上限分别为 1、2、10（弧度和秒），终点速度和加速度均为零。每 1 ms 使用 PyBullet 和 FCL 检查接触，命中即终止。速度、加速度、jerk 取生成器采样值。',
              '- 目标 RMSE 为每回合各轴各毫秒参考角与该决策周期完整目标的均方根偏差，再对回合取平均。另列每步末目标 RMSE。理想运动学仿真按参考直接更新关节，参考与执行角的偏差由设定固定为零，实机伺服误差待测。',
              '- 间距按每回合全程最小的七关键点人体胶囊有符号间距统计，负值表示胶囊相交。人体接触数包括本体和工具，取几何碰撞判定。腿部等几何可能在胶囊间距为正时接触。',
              '- 按孔位和人体类型分层，配对重采样 10,000 次，随机种子 20261215。区间只反映当前权重的场景差异。沿用已有研究分区，仅一个训练种子与一个噪声设定。','']
    (root/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    print('PASS paired validation and research ledgers')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUT)
    report(parser.parse_args().output)
