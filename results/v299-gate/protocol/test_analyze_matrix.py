"""Negative controls for cold/unchanged-output qualification failures.

Run against the published matrix: python3 test_analyze_matrix.py RECEIPT_ROOT.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

source=Path(sys.argv[1]).resolve()
analyzer=Path(__file__).with_name('analyze_matrix.py')
checks=[]
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 for box in ('05','06'):
  origin=source/('Spark_'+box)/'matrix'
  if not origin.exists():origin=source/('s'+box)/'results/matrix'
  if not origin.exists():origin=source/('s'+box)/'matrix'
  dest=root/('Spark_'+box)/'matrix'
  for p in list(origin.glob('*/**/receipts.jsonl'))+list(origin.glob('*boot*.txt'))+list(origin.glob('*/server-info.json')):
   target=dest/p.relative_to(origin);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
 def run():
  process=subprocess.run([sys.executable,str(analyzer),str(root)],stdout=subprocess.DEVNULL)
  report=json.loads((root/'matrix-summary.json').read_text())
  assert process.returncode==int(bool(report['errors']))
  return report
 original=run();assert not original['errors'],original['errors']
 checks.append('original receipts accepted')
 path=root/'Spark_05/matrix/base1/replay/receipts.jsonl'
 rows=[json.loads(line) for line in path.read_text().splitlines()]
 saved=path.read_text()
 for suffix in ('cold','replay'):
  mutated=json.loads(json.dumps(rows))
  row=next(r for r in mutated if r['n']==30000 and r['label'].endswith('-'+suffix))
  row['output']+=' negative-control';row['output_sha256']=hashlib.sha256(row['output'].encode()).hexdigest()
  path.write_text(''.join(json.dumps(r)+'\n' for r in mutated))
  report=run();category='cold' if suffix=='cold' else 'unchanged'
  assert any(e[-1]==category+' output mismatch' for e in report['errors']),report['errors']
  checks.append(category+' mismatch rejected')
  path.write_text(saved)
 assert not run()['errors']
 checks.append('restored receipts accepted')
print(json.dumps({'checks':checks,'passed':len(checks)},indent=2))
