#!/usr/bin/env python3
"""Summarize release receipts; do not infer passing from a driver's exit code."""
import json
import re
from pathlib import Path
import statistics as st
import sys

ROOT=Path(sys.argv[1])
BOXES=tuple(sys.argv[2:]) or ('05',)
(ROOT/'gate-summary.json').unlink(missing_ok=True)
result={'boxes':{},'errors':[]}
def boxroot(box):
    path=ROOT/('s'+box)/'results'
    return path if path.exists() else ROOT/('Spark_'+box)
def read(path):
    return json.loads(path.read_text())
def tool_calls(calls):
    return [{k:v for k,v in c.items() if k!='id'} for c in calls]
def response(row):
    # The unchanged full harness retains SHA-256 over reasoning/content/tool args,
    # excluding random tool-call IDs; --keep-text is deliberately not enabled.
    digest=row.get('sha256')
    if not isinstance(digest,str) or not re.fullmatch(r'[0-9a-f]{64}',digest):
        raise ValueError('Missing or invalid full-response hash')
    return digest
def sanity_response(row):
    return (row.get('reasoning'),row.get('content'),tool_calls(row.get('tool_calls') or []),row.get('finish'))
for box in BOXES:
    report={}
    boots=sorted(set(p.read_text().strip() for p in boxroot(box).rglob('*boot*.txt')))
    report['boot_ids']=boots
    if len(boots)!=1:result['errors'].append([box,'boot mismatch',boots])
    for arm,label in (('base',f'base298-s{box}'),('rc',f'rc299-s{box}')):
        d=boxroot(box)/'gate'/label
        sb=read(d/(label+'-speedbench.json'))
        guard=read(d/(label+'-guard.json'))
        sanity=read(d/(label+'-sanity.json'))['results']
        needle=read(d/(label+'-sanity-needle240k.json'))['results']
        think=[json.loads(line) for line in (d/(label+'-think.jsonl')).read_text().splitlines() if line.strip()]
        agents=read(d/'ag64.json')
        kvstress=read(d/'kvstress.json')
        kvneedle=read(d/'kvstress-needle.json')['results']
        longctx=read(d/(label+'-longctx.json'))
        memory=[float(line.split()[1]) for line in (d/'memory.tsv').read_text().splitlines() if line.strip()]
        report[arm]={
            'speedbench':sb['summary'],
            'guard_pass':sum(bool(x['pass']) for x in guard['guard']['items']),
            'guard_total':len(guard['guard']['items']),
            'sanity_pass':sum(bool(x['pass']) for x in sanity),'sanity_total':len(sanity),
            'needle240k_pass':sum(bool(x['pass']) for x in needle),
            'think':think,'decode':read(d/(label+'-decode.json'))['table'],
            'longctx':longctx['table'],
            'agents':agents['phases'],
            'agent_mem_min_gib':agents['mem_available_min_gib'],
            'kvstress':kvstress,'kvstress_needle_pass':all(x['pass'] for x in kvneedle),
            'mem_min_gib':min(memory),
        }
        proof=read(d/'cold-stress-proof.json')
        report[arm]['cold_stress_proof']=proof
        failures=[]
        chunk=proof.get('first_chunk') or {}
        if not proof.get('cold') or chunk.get('cached')!=0 or chunk.get('new',0)+chunk.get('pending',0)!=proof['prompt_tokens']:failures.append('stress needle was not cold')
        if sb['summary']['failed']: failures.append('speedbench failures')
        measured=[r for r in sb['requests'] if r['kind']=='measure']
        if len(measured)!=73 or any(not r.get('ok') or not r.get('valid_decode') for r in measured) or sb['summary']['ALL']['n']!=73:failures.append('incomplete full speedbench')
        if report[arm]['guard_pass']!=30 or report[arm]['guard_total']!=30: failures.append('quality guard')
        if len(sanity)!=11 or not all(x['pass'] for x in sanity): failures.append('sanity')
        if not needle or not all(x['pass'] for x in needle): failures.append('240K needle')
        if any(x['failed'] for x in think): failures.append('thinking load')
        if any(cell['failed'] for row in report[arm]['decode'].values() for cell in row.values()): failures.append('decode table')
        if guard['guard'].get('truncated', 0): failures.append('quality guard truncation')
        if any(x['n_failed'] for x in longctx['table']): failures.append('longctx')
        if any(x['failed'] for x in agents['phases']) or len(agents['records'])!=48: failures.append('agents')
        if kvstress['failed'] or not all(x['pass'] for x in kvneedle): failures.append('kvstress')
        if min(memory)<3.5: failures.append('memory floor')
        if failures: result['errors'].append([box,arm,failures])
    a=boxroot(box)/'gate'/f'base298-s{box}'
    b=boxroot(box)/'gate'/f'rc299-s{box}'
    da=read(a/f'base298-s{box}-speedbench.json');db=read(b/f'rc299-s{box}-speedbench.json')
    expected_settings={'mode':'full','max_tokens':256,'temperature':0.0,'effort':'low','conc':1,'sentinels':4}
    for tag,doc in (('base',da),('rc',db)):
        if doc['prompt_set']['n_selected']!=73 or doc['prompt_set']['sha256']!='07dc37be5a53d2681d462412fc5f94c69540e7c20233eee84df8f6b7118b73e2' or any(doc['settings'].get(k)!=v for k,v in expected_settings.items()):result['errors'].append([box,tag,'unexpected full protocol'])
    ra={(r['key'],r['kind'],r.get('repeat'),r.get('variant')):r for r in da['requests']}
    rb={(r['key'],r['kind'],r.get('repeat'),r.get('variant')):r for r in db['requests']}
    diffs=[k for k in ra if k not in rb or response(ra[k])!=response(rb[k])]
    expected=da['prompt_set']['n_selected']+da['settings']['sentinels']
    if set(ra)!=set(rb) or len(ra)!=expected or len(ra)!=len(da['requests']) or len(rb)!=len(db['requests']):result['errors'].append([box,'speedbench identity request set mismatch'])
    sa=read(a/'identity-sanity.responses.json');sb=read(b/'identity-sanity.responses.json')
    sd=[i for i,(x,y) in enumerate(zip(sa,sb)) if sanity_response(x)!=sanity_response(y)]
    report['identity']={'speedbench_total':len(ra),'speedbench_differences':diffs,
                        'sanity_total':len(sa),'sanity_differences':sd}
    if len(sa)!=10 or len(sb)!=10:result['errors'].append([box,'expected ten captured sanity responses'])
    if diffs or sd:result['errors'].append([box,'greedy differences require schedule classification'])
    report['full_change_pct']=100*(report['rc']['speedbench']['ALL']['geomean_tok_s']/report['base']['speedbench']['ALL']['geomean_tok_s']-1)
    result['boxes'][box]=report
result['rc_means']={cat:st.mean(result['boxes'][box]['rc']['speedbench'][cat]['geomean_tok_s'] for box in BOXES) for cat in ('prose','code','structured','agentic','multilingual','longctx','ALL')}
result['mem_min_gib']=min(result['boxes'][box][arm]['mem_min_gib'] for box in BOXES for arm in ('base','rc'))
(ROOT/'gate-summary.json').write_text(json.dumps(result,indent=2)+'\n')
for box,r in result['boxes'].items():
    print('Spark_'+box, 'full', r['base']['speedbench']['ALL']['geomean_tok_s'],r['rc']['speedbench']['ALL']['geomean_tok_s'],f"{r['full_change_pct']:+.2f}%",'memory',r['base']['mem_min_gib'],r['rc']['mem_min_gib'],'identity',r['identity'])
print('ERRORS',result['errors'])
raise SystemExit(bool(result['errors']))
