"""Per-placement label visibility from the actual fixed-camera segmentation.

The denominator is a separate render of the same label at the same pose,
without occluders. All masks are resized from 640x512 to the policy's 224x224
view before measuring area. Isolation changes visual groups temporarily;
physics poses, collision masks and the public observation render are untouched.
"""
from __future__ import annotations
import copy
import numpy as np


def label_visibility(env,pid):
    import cv2
    import mujoco
    gid=env.model.geom(f'object_{pid}_1').id
    actual=env.render(segmentation=True)
    actual_mask=(actual[:,:,0]==gid)&(actual[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
    group=int(env.model.geom_group[gid])
    option=mujoco.MjvOption();option.geomgroup[:]=0;option.geomgroup[3]=1;option.sitegroup[:]=0
    try:
        env.model.geom_group[gid]=3
        env._renderer.enable_segmentation_rendering()
        env._renderer.update_scene(env.data,camera=env.camera_name,scene_option=option)
        isolated=env._renderer.render().copy()
    finally:
        env.model.geom_group[gid]=group
        env._renderer.disable_segmentation_rendering()
    reference_mask=(isolated[:,:,0]==gid)&(isolated[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
    area=lambda m:float(cv2.resize(m.astype(np.float32),(224,224),interpolation=cv2.INTER_AREA).sum())
    denominator=area(reference_mask);visible=area(actual_mask)
    return dict(label=pid,visible_area_224=visible,unoccluded_area_224=denominator,
                fraction=min(1.,visible/denominator) if denominator>0 else 0.)


class PlacementVisibilityAudit:
    def __init__(self):
        self.rows={}
        self.images={}

    def observe(self,env,frame):
        for event in env.events:
            if event['event']!='release' or env.step_count<=event['step']:
                continue
            key=(event['crate'],event['step'])
            previous=self.rows.get(key)
            if previous and previous.get('witness_step') is not None:
                continue
            value=label_visibility(env,event['crate'])
            row=dict(crate=event['crate'],release_step=event['step'],best_fraction=value['fraction'],
                     witness_step=None,measurement=value)
            if previous and previous['best_fraction']>value['fraction']:
                row=copy.deepcopy(previous)
            if value['fraction']>=.90 and value['unoccluded_area_224']>=8:
                row.update(witness_step=env.step_count,measurement=value)
                self.images[key]=frame.copy()
            self.rows[key]=row

    def result(self,env):
        releases=[e for e in env.events if e['event']=='release']
        tops=[stack[-1] for stack in env._visibility_parameters['stacks'] if stack]
        used={p for s in env._visibility_parameters['stacks'] for p in s}
        exposed=tops+sorted(set(env.objects)-used)
        final=[label_visibility(env,p) for p in exposed]
        witnessed=sum(row['witness_step'] is not None for row in self.rows.values())
        return dict(placements=len(releases),witnessed=witnessed,
                    passes=bool(witnessed==len(releases) and all(r['fraction']>=.90 and r['unoccluded_area_224']>=8 for r in final)),
                    criterion='later 224px frame >=90% of isolated top-label area; minimum 8 equivalent pixels',
                    rows=list(self.rows.values()),final_exposed_labels=final)
