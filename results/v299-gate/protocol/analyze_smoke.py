import json
from pathlib import Path
import sys
root=Path(sys.argv[1]);report={'boxes':{},'errors':[]}
for box in (tuple(sys.argv[2:]) or ('05',)):
 path=root/('s'+box)/'results'
 if not path.exists():path=root/('Spark_'+box)
 images=[json.loads(line) for line in (path/'smoke'/('mm-s'+box)/'images.jsonl').read_text().splitlines()]
 sanity=json.loads((path/'smoke'/('dspark-s'+box)/'sanity.json').read_text())['results']
 memory=[float(line.split()[1]) for p in (path/'smoke').glob('*/memory.tsv') for line in p.read_text().splitlines() if line.strip()]
 containers=(path/'final-containers.txt').read_text().strip();lock=(path/'final-lock.txt').read_text().strip()
 configs={profile:json.loads((path/'smoke'/(profile+'-s'+box)/'server-info.json').read_text()) for profile in ('mm','dspark')}
 selected={profile:{k:d.get(k) for k in ('enable_multimodal','mem_fraction_static','speculative_algorithm','context_length')} for profile,d in configs.items()}
 if selected['mm']!={'enable_multimodal':True,'mem_fraction_static':0.85,'speculative_algorithm':'DFLASH','context_length':262144} or selected['dspark']!={'enable_multimodal':None,'mem_fraction_static':0.89,'speculative_algorithm':'DSPARK','context_length':262144}:report['errors'].append([box,'compatibility profile not enabled with its defaults'])
 oversize=(path/'smoke'/('mm-s'+box)/'oversize.log').read_text()
 oversize_pass='(the size refusal)' in oversize and 'server answers afterwards: True' in oversize
 report['boxes'][box]={'profile_settings':selected,'images_pass':sum(r['pass'] for r in images),'images_total':len(images),'oversize_refusal_and_recovery':oversize_pass,'dspark_pass':sum(r['pass'] for r in sanity),'dspark_total':len(sanity),'smoke_mem_min_gib':min(memory),'containers':containers,'lock':lock}
 if len(images)!=8 or not all(r['pass'] for r in images):report['errors'].append([box,'images'])
 if not oversize_pass:report['errors'].append([box,'oversize refusal/recovery'])
 if len(sanity)!=11 or not all(r['pass'] for r in sanity):report['errors'].append([box,'dspark'])
 if min(memory)<3.5:report['errors'].append([box,'memory floor'])
 if containers or lock!='free':report['errors'].append([box,'cleanup'])
(root/'smoke-summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
raise SystemExit(bool(report['errors']))
