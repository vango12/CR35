"""Plot paired outcomes and the full CR35 research set. Run with NumPy and Matplotlib."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from report_ruckig import OUT, GROUPS, LABELS, read


def plot(root):
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':font.get_name(), 'axes.unicode_minus':False, 'font.size':10})
    fig = plt.figure(figsize=(13.4,7.6),dpi=140,facecolor='white')
    navy, blue, teal, red, sand = '#152D42', '#315C9B', '#147D73', '#B43D38', '#DA983E'
    fig.text(.05,.925,'CR35-35/2.2C   |   执行方式对避障和到达时间的影响',fontsize=20,
             weight='bold', color=navy)
    fig.text(.05,.876,'200 个配对研究场景     ·     10 Hz 策略决策     ·     1 ms Ruckig 更新     ·     按首次达标统计',
             fontsize=11,color='#51677A')
    ax = fig.add_axes([.205,.505,.725,.285])
    table = list(csv.DictReader((root/'holdout/comparison.csv').open(encoding='utf-8-sig')))
    keys = ['successes','collisions','timeouts']
    bottoms = np.zeros(4)
    for label,key,color in zip(['成功','碰撞','超时'],keys,[teal,red,sand]):
        count = np.array([int(r[key]) for r in table])
        ax.barh(range(4),count,left=bottoms,height=.58,color=color,label=label)
        for i,v in enumerate(count):
            if key=='successes':
                ax.text(3,i,f'{v} / 200    {v/2:.1f}%',va='center',color='white',weight='bold')
            elif v>=8:
                ax.text(bottoms[i]+v/2,i,str(v),va='center',ha='center',color='white',weight='bold')
        bottoms += count
    ax.set_yticks(range(4),[g+'   '+LABELS[g] for g in GROUPS])
    ax.set_xlim(0,200)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.tick_params(length=0,pad=10,labelcolor=navy)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(frameon=False,ncol=3,loc='lower right',bbox_to_anchor=(1.015,.985))
    ax.text(192,0,f"{table[0]['collisions']} 次碰撞，{table[0]['timeouts']} 次超时",
            ha='right',va='center',fontsize=9,color='white')
    a = fig.add_axes([.066,.14,.39,.26])
    b = fig.add_axes([.555,.14,.38,.26])
    rows = list(csv.DictReader((root/'holdout/paired.csv').open(encoding='utf-8-sig')))
    both = [r for r in rows if r['A']==r['B']=='success']
    x,y = [np.array([float(r[g+'_seconds']) for r in both]) for g in 'AB']
    a.plot([0,17],[0,17],ls='--',lw=1,color='#92A0AE')
    a.scatter(x,y,s=15,alpha=.65,color=blue,edgecolors='none')
    a.set_xlim(0,16.5)
    a.set_ylim(0,16.5)
    a.set_xticks([0,4,8,12,16])
    a.set_yticks([0,4,8,12,16])
    a.set_xlabel('A 组到达时间 (s)')
    a.set_ylabel('B 组到达时间 (s)')
    a.set_title(f'共同成功 {len(both)} 例    平均 {x.mean():.2f} → {y.mean():.2f} s',
                loc='left',fontsize=12,pad=10,color=navy)
    for g,col in zip(GROUPS,[blue,teal,'#986141','#87548F']):
        data = np.sort([float(r[g+'_min_capsule_m'])*1000 for r in rows])
        b.step(data,np.arange(1,len(data)+1)/2,where='post',color=col,label=g,lw=1.6)
    b.axvline(0,color='#92A0AE',ls='--',lw=1.)
    b.set_xlabel('回合最小胶囊间距 (mm)')
    b.set_ylabel('累计场景占比 (%)')
    b.set_ylim(0,101)
    b.set_xlim(-90,810)
    b.set_title('最小间距分布    负值表示胶囊相交',loc='left',fontsize=12,pad=10,color=navy)
    b.legend(loc='lower right',frameon=False,ncol=2)
    for panel in (a,b):
        panel.set_axisbelow(True)
        panel.grid(color='#E3E9ED',lw=.7)
        panel.spines['top'].set_visible(False)
        panel.spines['right'].set_visible(False)
        panel.spines['left'].set_color('#BDCAD4')
        panel.spines['bottom'].set_color('#BDCAD4')
        panel.tick_params(colors='#51677A',length=2)
    brakes = [read(root/'holdout/braking'/f'{g}_summary.json') for g in 'BCD']
    fig.text(.05,.029,'加入制动段复查后，B / C / D 停稳达标分别为 '+
             ' / '.join(str(r['stopped_inside']) for r in brakes)+' 例。接触按几何碰撞判定，间距采用七关键点人体胶囊估计。',
             color='#51677A',fontsize=10)
    fig.savefig(root/'comparison.png')
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT)
    plot(parser.parse_args().output)
