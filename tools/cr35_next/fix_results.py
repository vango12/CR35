"""Repair report-relative links for the task-1 results document."""
from pathlib import Path
p=Path(__file__).resolve().parents[2]/'CR35_DSAC/runs/cr35_next/01/d7d8975bfe90/RESULTS.md'
s=p.read_text(encoding='utf8')
replacements={
'[单元测试日志](ctest.log)':'[CTest日志](ctest_final.log)',
'[逐点闭环比较](closed_loop_comparison.csv)':'[逐点闭环比较](replay/closed_loop_comparison.csv)',
'../../../../controller/next':'../../../../../controller/next',
'../../../../tools/cr35_next':'../../../../../tools/cr35_next',
}
for old,new in replacements.items():
    if old not in s:raise ValueError(f'missing report target {old}')
    s=s.replace(old,new)
p.write_text(s,encoding='utf8')
print(p)
