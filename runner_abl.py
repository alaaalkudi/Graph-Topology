"""Resumable job runner: skips (dataset, model, seed, tag) already in results."""
import json, os, subprocess, sys, itertools
from concurrent.futures import ThreadPoolExecutor
os.chdir('/home/claude/work')
os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
jobs=[l.strip() for l in open(sys.argv[1]) if l.strip()]
tag=sys.argv[2]
def done():
    s=set()
    p=f'results/{tag}.jsonl'
    if os.path.exists(p):
        for l in open(p):
            r=json.loads(l); s.add(r.get('argstr',''))
    return s
def key(j):
    return j.strip()
def _old_key(j):
    a=j.split(); return (a[a.index('--dataset')+1],a[a.index('--model')+1],int(a[a.index('--seed')+1]))
def run(j):
    if key(j) in done(): return
    with open('logs/main.log','a') as fh:
        subprocess.run(f'python3 experiment.py {j} 2>&1 | grep -v -i warn', shell=True, stdout=fh, stderr=fh)
todo=[j for j in jobs if key(j) not in done()]
print(len(todo),'jobs to run', flush=True)
with ThreadPoolExecutor(2) as ex: list(ex.map(run, todo))
open('logs/main.log','a').write('ALL DONE\n')
