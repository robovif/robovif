"""Build a fixed pour test case without starting a simulator."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .generator import generate_test_case
from .split import STARTS,COUNTS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell',default='a1.b1.c4a.d2')
    parser.add_argument('--split',choices=tuple(COUNTS),default='train')
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if not 0<=args.index<COUNTS[args.split]:parser.error('index outside the fixed split')
    case=generate_test_case(STARTS[args.split]+args.index,args.cell,split=args.split)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as handle:handle.write(case.canonical_json()+'\n')
    summary=dict(case_uid=case.uid,k=case.k,split=args.split,index=args.index,out=str(args.out))
    if case.tasks[0].cell.c=='c4a_additive':
        from .multimodal import c4a_certificate
        summary['certificate']=c4a_certificate(case)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
