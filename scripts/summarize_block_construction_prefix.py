#!/usr/bin/env python3
"""Read finalized scheduled-prefix receipts without replacing failed attempts."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.qualify_block_build import (summarize,reusable_receipt,LOADED_RUNTIME,
                                        LOADED_SOURCE_HASHES,split)

p=argparse.ArgumentParser();p.add_argument('cohort',type=Path);p.add_argument('--out',type=Path,required=True)
p.add_argument('--prefix',type=int,default=20);a=p.parse_args()
if not 1<=a.prefix<=600:p.error('prefix must be in1-600')
run=json.loads((a.cohort/'RUN.json').read_text())
if run['source_hashes'] != LOADED_SOURCE_HASHES or run['runtime'] != LOADED_RUNTIME:
    raise SystemExit('prefix reducer source/runtime differs from execution')
expected=[];rows=[];missing=[]
scheduled={tuple(v) for v in run['expected_cases']}
for mt in run['mission_types']:
 for name in run['splits']:
  if f"{mt}/{name}" in run.get('exclude_cells',[]):continue
  for c in split.allocation(mt)[split.SCHEDULES[name]][:a.prefix]:
   identity=(mt,name,c['seed']);expected.append(identity)
   if identity not in scheduled:raise SystemExit('prefix exceeds the scheduled execution roster')
   folder=a.cohort/mt/name/str(c['seed']);path=folder/'result.json'
   value=json.loads(path.read_text()) if path.exists() else None
   if not reusable_receipt(value,folder):missing.append(identity);continue
   if value['source_hashes'] != run['source_hashes'] or value['runtime'] != run['runtime']:
    raise SystemExit('case source/runtime differs from execution')
   rows.append(value)
if missing:
 print(json.dumps(dict(finalized=len(rows),expected=len(expected),missing=missing)))
 raise SystemExit(2)
a.out.mkdir(parents=True,exist_ok=False)
summarize(rows,a.out,run['command']+f' [scheduled prefix {a.prefix}]',expected)
