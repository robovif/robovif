#!/usr/bin/env python3
"""Combine disjoint case cohorts while preserving each execution runtime."""
import argparse
import hashlib
import json
from pathlib import Path


def physics_runtime(value):
    names=('mujoco','numpy','scipy','robosuite','mink','toppra','qpsolvers','quadprog')
    return dict(python=value['python'].split()[0],
        box_distance_fix=value.get('box_distance_fix'),
        versions={n:value[n] for n in names},
        robot_assets={p.split('models/assets/',1)[-1]:d for p,d in value['robot_assets'].items()})


def merge(paths):
    reports=[json.loads(p.read_text()) for p in paths]
    first=reports[0];cases=[];cohorts=[];identities=set();types=set()
    for path,report in zip(paths,reports):
        if report['source_hashes'] != first['source_hashes']:
            raise ValueError('cohort execution sources differ')
        if physics_runtime(report['runtime']) != physics_runtime(first['runtime']):
            raise ValueError('cohort physical runtimes/assets differ')
        present={c['mission_type'] for c in report['test_cases']}
        types.update(present)
        for c in report['test_cases']:
            identity=(c['mission_type'],c['split'],c['seed'])
            if identity in identities or c['runtime'] != report['runtime'] or c['source_hashes'] != report['source_hashes']:
                raise ValueError('duplicate case or inconsistent execution binding')
            identities.add(identity);cases.append(c)
        cohorts.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            mission_types=sorted(present),runtime=report['runtime'],command=report['command']))
    if types != {'bridge','castle'}:
        raise ValueError('need exactly bridge and castle')
    return dict(command='merge disjoint physical case cohorts',runtime=first['runtime'],
                source_hashes=first['source_hashes'],execution_cohorts=cohorts,test_cases=cases)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reports',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(merge(a.reports),indent=2)+'\n')
