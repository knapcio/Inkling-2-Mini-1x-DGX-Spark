"""Extract the stress needle's actual zero-cache first chunk from engine logs."""
import datetime as dt
import json
from pathlib import Path
import re
import sys
root=Path(sys.argv[1])
for directory in root.iterdir():
 if not (directory/'server.log').exists():continue
 think=json.loads((directory/'kvstress.json').read_text())
 needle=json.loads((directory/'kvstress-needle.json').read_text())['results'][0]
 n=needle['prompt_tokens'];start=dt.datetime.fromisoformat(think['started']).astimezone(dt.timezone.utc)+dt.timedelta(seconds=19)
 end=start+dt.timedelta(seconds=think['wall_s']+60)
 matches=[]
 for line in (directory/'server.log').read_text().splitlines():
  match=re.search(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d).*#new-token:\s*(\d+),\s*#cached-token:\s*(\d+).*#pending-token:\s*(\d+)',line)
  if not match:continue
  when=dt.datetime.strptime(match[1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=dt.timezone.utc)
  new,cached,pending=map(int,match.group(2,3,4))
  if start<=when<=end and new+cached+pending==n and pending>n//2:
   matches.append({'time_utc':when.isoformat(),'new':new,'cached':cached,'pending':pending,'line':line})
 proof={'prompt_tokens':n,'needle_seconds':needle['seconds'],'needle_pass':needle['pass'],'first_chunk':matches[0] if matches else None,'cold':bool(matches and matches[0]['cached']==0)}
 (directory/'cold-stress-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
 print(directory.name,json.dumps(proof))
