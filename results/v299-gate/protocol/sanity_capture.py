#!/usr/bin/env python3
"""Run unchanged recipe sanity checks and retain full greedy response bytes for A/B."""
import importlib.util
import json
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
# The first argument supplies the recipe sanity script explicitly.
path=Path(sys.argv[1]).resolve(); sys.argv.pop(1)
spec=importlib.util.spec_from_file_location('release_sanity',path)
sanity=importlib.util.module_from_spec(spec); spec.loader.exec_module(sanity)
original=sanity.chat
records=[]
def capture(*args,**kwargs):
    out=original(*args,**kwargs)
    records.append({k:out[k] for k in ('content','reasoning','tool_calls','finish')})
    return out
sanity.chat=capture
out=Path(sys.argv[sys.argv.index('--out')+1])
try:
    sanity.main()
finally:
    out.with_suffix('.responses.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
