#!/usr/bin/env python3
"""Validate raw receipts and compare A/B latency at the server-start level."""
import collections
import itertools
import json
from pathlib import Path
import random
import statistics as st
import sys

ROOT = Path(sys.argv[1])
report = {'boxes': {}, 'identity': {}, 'boot_ids': {}, 'configuration': {}, 'errors': []}
all_cold_salts=set()
for box in ('05', '06'):
    root = ROOT / ('s' + box) / 'results/matrix'
    if not root.exists(): root = ROOT / ('Spark_' + box) / 'matrix'
    boots=sorted(set(p.read_text().strip() for p in root.glob('*boot*.txt')))
    report['boot_ids'][box]=boots
    if len(boots)!=1:report['errors'].append([box,'boot mismatch',boots])
    expected_config={'context_length':270336,'mem_fraction_static':0.85,'swa_full_tokens_ratio':0.037,'max_total_tokens':1330432,'max_total_num_tokens':1330432,'page_size':128,'chunked_prefill_size':8192,'max_prefill_tokens':8192,'enable_cache_report':True,'speculative_algorithm':'DFLASH'}
    configs={}
    for arm in [f'{kind}{block}' for block in range(1,6) for kind in ('base','rc')]:
        path=root/arm/'server-info.json'
        if not path.exists():
            report['errors'].append([box,arm,'missing server configuration']);continue
        info=json.loads(path.read_text())
        values={k:info.get(k) for k in expected_config}
        pools=[(x.get('memory_usage',{}).get('token_capacity'),x.get('memory_usage',{}).get('token_capacity_swa')) for x in info.get('internal_states',[])]
        configs[arm]={'settings':values,'cache_pools':pools}
        if values!=expected_config or pools!=[(1330432,49152)]:report['errors'].append([box,arm,'unmatched replay configuration or cache pools'])
    report['configuration'][box]=configs
    data = {}
    for path in sorted(root.glob('*/**/receipts.jsonl')):
        arm, workload = path.parts[-3:-1]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        data[arm, workload] = rows
        if len(rows)!=len({r['label'] for r in rows}):report['errors'].append([box,arm,workload,'duplicate request labels'])
        cold_salts=set()
        by_pair={}
        for row in rows:
            pair='-'.join(row['label'].split('-')[:2])
            if row['label'].endswith('-cold'):
                if row['salt_sha256'] in cold_salts:report['errors'].append([box,arm,'reused cold salt'])
                if row['salt_sha256'] in all_cold_salts:report['errors'].append([box,arm,'cold salt reused across arms'])
                all_cold_salts.add(row['salt_sha256'])
                cold_salts.add(row['salt_sha256']);by_pair[pair]=row['salt_sha256']
            elif row['salt_sha256']!=by_pair.get(pair):report['errors'].append([box,arm,row['label'],'salt mismatch'])
        for row in rows:
            if (row['usage'].get('prompt_tokens_details') or {}).get('cached_tokens')!=row['cached']:
                report['errors'].append([box,arm,row['label'],'usage cache count mismatch'])
            if row['cached'] is None or row['cached'] + row['new'] != row['n']:
                report['errors'].append([box, arm, row['label'], 'cache accounting'])
            if row['usage']['prompt_tokens'] != row['n'] or row['usage']['completion_tokens'] != 8:
                report['errors'].append([box, arm, row['label'], 'usage'])
    groups = collections.defaultdict(list)
    identical = collections.Counter()
    for block in range(1, 6):
        for workload in ('replay', 'chain'):
            a = {r['label']: r for r in data.get((f'base{block}', workload), [])}
            b = {r['label']: r for r in data.get((f'rc{block}', workload), [])}
            if set(a) != set(b):
                report['errors'].append([box, block, workload, 'unpaired labels'])
            for label in sorted(set(a) & set(b)):
                x, y = a[label], b[label]
                if x['input_sha256'] != y['input_sha256']:
                    report['errors'].append([box, block, label, 'unpaired input'])
                kind = label.split('-', 2)[2]
                key = (workload, x['n'], kind)
                groups[key].append({'block': block, 'label': label, 'base_s': x['ttft_s'], 'rc_s': y['ttft_s'],
                                    'base_cached': x['cached'], 'base_new': x['new'],
                                    'rc_cached': y['cached'], 'rc_new': y['new']})
                category = 'cold' if kind == 'cold' else ('unchanged' if x['cached'] == y['cached'] and x['new'] == y['new'] else 'changed_schedule')
                identical[category + '_total'] += 1
                identical[category + '_same'] += x['output'] == y['output']
                if category in ('cold', 'unchanged') and x['output'] != y['output']:
                    report['errors'].append([box, block, workload, label, category + ' output mismatch'])
    cells = []
    for (workload, n, kind), values in sorted(groups.items()):
        base = st.median(v['base_s'] for v in values)
        rc = st.median(v['rc_s'] for v in values)
        blocks = sorted(set(v['block'] for v in values))
        differences = [st.mean(v['rc_s'] - v['base_s'] for v in values if v['block'] == block) for block in blocks]
        rng = random.Random(299)
        boot = sorted(st.mean(rng.choices(differences, k=len(differences))) for _ in range(10000))
        mean_diff = st.mean(differences)
        signs = [abs(st.mean(sign * d for sign, d in zip(signs, differences))) for signs in itertools.product((-1, 1), repeat=len(differences))]
        cells.append(dict(workload=workload, n=n, kind=kind, pairs=len(values), startup_pairs=len(blocks),
                          base_median_s=base, rc_median_s=rc, change_pct=100*(rc/base-1),
                          startup_mean_difference_s=mean_diff, startup_bootstrap_ci95_s=[boot[249], boot[9749]],
                          paired_sign_p=sum(d >= abs(mean_diff)-1e-12 for d in signs)/len(signs),
                          cache_counts=sorted(set((v['base_cached'],v['base_new'],v['rc_cached'],v['rc_new']) for v in values)),
                          samples=values))
    report['boxes'][box] = cells
    report['identity'][box] = dict(identical)
    expected = {30000,32767,32768,32769,262143,262144,262145}
    for n in expected:
        rows = [c for c in cells if c['workload'] == 'replay' and c['kind'] == 'replay' and c['n'] == n]
        if len(rows) != 1 or rows[0]['pairs'] < 5 or rows[0]['startup_pairs'] < 5:
            report['errors'].append([box,n,'insufficient replay pairs'])
    for n in (32768,262144):
        for extra in (128,256,384):
            rows = [c for c in cells if c['workload']=='chain' and c['kind']==f'append{extra}' and c['n']==n+extra]
            if len(rows)!=1 or rows[0]['pairs']<5 or rows[0]['startup_pairs']<5:
                report['errors'].append([box,n,extra,'insufficient chain pairs'])
(ROOT/'matrix-summary.json').write_text(json.dumps(report,indent=2)+'\n')
for box,cells in report['boxes'].items():
    print('Spark_'+box)
    for c in cells:
        if c['kind']=='cold': continue
        print(c['workload'], c['n'], c['kind'], c['pairs'], c['startup_pairs'],
              f"{c['base_median_s']:.4f} -> {c['rc_median_s']:.4f} ({c['change_pct']:+.1f}%)",
              [round(x,4) for x in c['startup_bootstrap_ci95_s']])
print('IDENTITY',report['identity'])
print('ERRORS',report['errors'])
raise SystemExit(bool(report['errors']))
