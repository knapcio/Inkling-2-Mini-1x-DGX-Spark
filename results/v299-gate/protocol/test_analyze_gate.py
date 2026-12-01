"""Exercise identity qualification against retained complete gate receipts."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

source=Path(sys.argv[1]).resolve();analyzer=Path(__file__).with_name('analyze_gate.py');checks=[]
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 for box in ('05',):
  origin=source/('Spark_'+box)/'gate'
  if not origin.exists():origin=source/('s'+box)/'results/gate'
  dest=root/('Spark_'+box)/'gate'
  for p in origin.rglob('*'):
   if not p.is_file() or 'warmup' in p.parts or p.suffix not in ('.json','.jsonl','.tsv','.txt'):continue
   target=dest/p.relative_to(origin);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
 def run():
  result=subprocess.run([sys.executable,str(analyzer),str(root)],capture_output=True,text=True)
  return result,json.loads((root/'gate-summary.json').read_text()) if (root/'gate-summary.json').exists() else None
 result,report=run();assert result.returncode==0 and not report['errors'],result.stderr or report['errors']
 checks.append('original gate accepted')
 p=root/'Spark_05/gate/rc299-s05/rc299-s05-speedbench.json';saved=p.read_text();data=json.loads(saved)
 data['requests'][0]['sha256']='0'*64;p.write_text(json.dumps(data))
 result,report=run();assert result.returncode==1 and any(e[-1]=='greedy differences require schedule classification' for e in report['errors'])
 checks.append('changed full-response hash rejected')
 del data['requests'][0]['sha256'];p.write_text(json.dumps(data))
 result,report=run();assert result.returncode!=0 and 'Missing or invalid full-response hash' in result.stderr
 checks.append('missing full-response hash rejected')
 p.write_text(saved);result,report=run();assert result.returncode==0 and not report['errors']
 checks.append('restored gate accepted')
print(json.dumps({'checks':checks,'passed':len(checks)},indent=2))
