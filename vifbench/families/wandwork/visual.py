"""Policy-size clip admission by actual/reference geometry visibility."""
import numpy as np
from PIL import Image

def gl_context_binding(renderer):
    """Read the context that actually rendered the policy images."""
    context=getattr(renderer,'_gl_context',None)
    if context is None:raise ValueError('rendering has no owned GL context')
    context.make_current()
    from OpenGL import GL
    def value(key):
        raw=GL.glGetString(key)
        if raw is None:raise ValueError('GL context query failed')
        return raw.decode('utf-8',errors='replace')
    return {'context_class':type(context).__module__+'.'+type(context).__name__,
        'vendor':value(GL.GL_VENDOR),'renderer':value(GL.GL_RENDERER),'version':value(GL.GL_VERSION)}

def _coverage(segmentation,ids):
    import mujoco
    mask=np.isin(segmentation[:,:,0],tuple(ids))&(segmentation[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
    return np.asarray(Image.fromarray(mask.astype(np.uint8)*255).resize((224,224),Image.Resampling.BOX),float)/255.

def _visibility_ratio(observed,reference):
    area=float(reference.sum())
    return float(np.minimum(observed,reference).sum()/max(1e-12,area)) if area>0 else 0.

def _holder_pose_state(tip,support,dock,expected_support,tolerance):
    """Use the same two physical points and tolerance as route seating."""
    tip_error=float(np.linalg.norm(np.asarray(tip)-dock))
    shaft_error=float(np.linalg.norm(np.asarray(support)-expected_support))
    return {'seated_wand_pose':bool(tip_error<=tolerance and shaft_error<=tolerance),
            'tip_error_m':tip_error,'shaft_error_m':shaft_error,'seat_tolerance_m':float(tolerance)}

def _holder_visibility_gate(body,body_pixels,assembly,assembly_pixels):
    """Keep the existing 90% arm-occlusion and 25px size requirements."""
    return bool(body>=.90 and body_pixels>=25 and assembly>=.90 and assembly_pixels>=25)


ROUTE_BOARD_BAR=.50
CIRCLING_BOARD_BAR=.35  # Circling and multimodal; the hand crosses the board for about a second


def board_visibility_admission(samples,expected_frames,minimum=ROUTE_BOARD_BAR):
    """Require coverage and at least this fraction of the board face in every frame.

    The threshold is an explicit engineering bar for the camera occlusion
    review; raw fractions remain available at both resolutions.
    """
    complete=bool(expected_frames>0 and [row['frame'] for row in samples]==list(range(expected_frames)))
    valid=complete and all(np.isfinite(row[str(size)]['visible_fraction'])
        and minimum<=row[str(size)]['visible_fraction']<=1.
        and np.isfinite(row[str(size)]['reference_pixels']) and row[str(size)]['reference_pixels']>=25
        for row in samples for size in (640,224))
    return {'passes':bool(valid),'complete_frame_coverage':complete,'required_minimum_visible_fraction':float(minimum),
            'minimum':{str(size):min(samples,key=lambda row:row[str(size)]['visible_fraction'])
                       for size in (640,224)} if samples else {}}


class ClipReadability:
    """Every operation has a later unoccluded result before the next one.

    Rune, stone and crystal references hide arm and wand. A route holder's
    reference keeps the physical wand only while its tip and shaft support
    satisfy that holder's existing seat tolerance. Holder body and insertion
    result assembly retain separate 90% gates; legacy empty-holder ratios are
    reported too. This is an engineering interpretation of visible insertion
    results, not a mask construction prescribed by the readability rule. Other occluders and
    RGB policy frames remain unchanged; effects are hidden in categorical passes.
    """
    def __init__(self,env,identities,*,require_crystal=True):
        import mujoco
        self.identities=tuple(identities);self.require_crystal=require_crystal
        self.best={};self.events={};self.frames=0;self.clear_tail=0;self.final={}
        self.reference_pixels={};self.witness_frames={}
        self.board_visibility=[]
        self.board_ids=[env.model.geom(name).id for name in ('board_slate','board_frame')]
        self.renderer=None;self.model=env.model;self.mj=mujoco
        self.glyph_ids={};self.stone_ids={}
        for identity in self.identities:
            glyph=[i for i in range(env.model.ngeom) if (env.model.geom(i).name or '').startswith((identity+'_glyph_',identity+'_serif_'))]
            self.glyph_ids[identity]=glyph
            self.stone_ids[identity]=glyph+[env.model.geom(identity+'_stone').id]
        self.hidden=[i for i in range(env.model.ngeom) if (env.model.geom(i).name or '').startswith(('robot0_','gripper0_','wand_'))]
        self.robot_hidden=[i for i in self.hidden if (env.model.geom(i).name or '').startswith(('robot0_','gripper0_'))]
        self.wand_ids=[i for i in self.hidden if (env.model.geom(i).name or '').startswith('wand_')]
        self.crystal_ids=[env.model.geom('crystal').id]
        self.holder_ids={};self.initial_holders={};self.holder_appearance={'available':False,'reason':'no clear RGB witness yet'}
        self._holder_references={};self._holder_poses={};self._holder_measurements={}
        self.board_bar=ROUTE_BOARD_BAR if env.scene.table.get('mission_type')=='route' else CIRCLING_BOARD_BAR
        self._circling_seat=None;self._seated_reference=None
        if env.scene.table.get('mission_type')!='route':
            # A wand seated in its single holder is part of the result here too.
            from .holders import dock_positions,holder_rotations,SUPPORT_OFFSET_M,SEAT_TOLERANCE
            dock=dock_positions('circling')[1];axis=holder_rotations('circling')[1][:,2]
            self._circling_seat=(dock,dock+axis*SUPPORT_OFFSET_M,SUPPORT_OFFSET_M,SEAT_TOLERANCE)
            self._holder_wand_body=env.model.body('wand').id;self._holder_wand_tip=env.model.site('wand_tip_site').id
        if env.scene.table.get('mission_type')=='route':
            from .holders import dock_positions,holder_rotations,SUPPORT_OFFSET_M,SEAT_TOLERANCE
            self.holder_ids={label:[i for i in range(env.model.ngeom) if (env.model.geom(i).name or '').startswith('holder_'+label+'_')]
                             for label in ('start','end')}
            self._holder_expected={label:(dock,dock+rotation[:,2]*SUPPORT_OFFSET_M)
                for label,dock,rotation in zip(('start','end'),dock_positions('route'),holder_rotations('route'))}
            self._holder_support_offset=SUPPORT_OFFSET_M;self._holder_seat_tolerance=SEAT_TOLERANCE
            self._holder_wand_body=env.model.body('wand').id;self._holder_wand_tip=env.model.site('wand_tip_site').id
        self.option=mujoco.MjvOption();self.option.geomgroup[0]=0;self.option.geomgroup[2]=0;self.option.geomgroup[5]=0
        self.option.sitegroup[:]=0

    def _segment(self,env,physics=None):
        model=env.model
        if model is not self.model:raise ValueError('clip model changed')
        if self.renderer is None:
            old=int(model.vis.quality.offsamples)
            try:
                model.vis.quality.offsamples=0
                self.renderer=self.mj.Renderer(model,height=512,width=640)
            finally:model.vis.quality.offsamples=old
            self.renderer.enable_segmentation_rendering()
        data=self.mj.MjData(model)
        state=env.integration_state() if physics is None else physics
        self.mj.mj_setState(model,data,state,self.mj.mjtState.mjSTATE_INTEGRATION);self.mj.mj_forward(model,data)
        self.renderer.update_scene(data,camera=env.camera_name,scene_option=self.option)
        actual=self.renderer.render().copy()
        groups=model.geom_group.copy()
        try:
            model.geom_group[self.hidden]=5
            self.renderer.update_scene(data,camera=env.camera_name,scene_option=self.option)
            reference=self.renderer.render().copy()
            self._holder_references={};self._holder_poses={};self._seated_reference=None
            if self._circling_seat is not None:
                dock,expected,offset,tolerance=self._circling_seat;body=self._holder_wand_body
                support=data.xpos[body]+data.xmat[body].reshape(3,3)[:,2]*offset
                if _holder_pose_state(data.site_xpos[self._holder_wand_tip],support,dock,expected,tolerance)['seated_wand_pose']:
                    model.geom_group[:]=groups
                    model.geom_group[self.robot_hidden]=5
                    self.renderer.update_scene(data,camera=env.camera_name,scene_option=self.option)
                    self._seated_reference=self.renderer.render().copy()
            if self.holder_ids:
                body=self._holder_wand_body
                tip=data.site_xpos[self._holder_wand_tip]
                support=data.xpos[body]+data.xmat[body].reshape(3,3)[:,2]*self._holder_support_offset
                self._holder_poses={label:_holder_pose_state(tip,support,dock,expected,self._holder_seat_tolerance)
                    for label,(dock,expected) in self._holder_expected.items()}
                occupied_reference=None
                if any(pose['seated_wand_pose'] for pose in self._holder_poses.values()):
                    model.geom_group[:]=groups
                    model.geom_group[self.robot_hidden]=5
                    self.renderer.update_scene(data,camera=env.camera_name,scene_option=self.option)
                    occupied_reference=self.renderer.render().copy()
                self._holder_references={label:(occupied_reference if pose['seated_wand_pose'] else reference)
                    for label,pose in self._holder_poses.items()}
        finally:model.geom_group[:]=groups
        return actual,reference

    def _measure_holders(self,actual,legacy_reference):
        result={}
        for label,ids in self.holder_ids.items():
            pose=self._holder_poses[label];reference=self._holder_references[label]
            observed=_coverage(actual,ids);legacy=_coverage(legacy_reference,ids);body=_coverage(reference,ids)
            assembly_ids=ids+self.wand_ids if pose['seated_wand_pose'] else ids
            assembly_observed=_coverage(actual,assembly_ids);assembly_reference=_coverage(reference,assembly_ids)
            result[label]={'visible_fraction':_visibility_ratio(observed,body),'reference_pixels_224':float(body.sum()),
                'assembly_visible_fraction':_visibility_ratio(assembly_observed,assembly_reference),
                'assembly_reference_pixels_224':float(assembly_reference.sum()),
                'legacy_empty_holder_visible_fraction':_visibility_ratio(observed,legacy),
                'legacy_empty_holder_reference_pixels_224':float(legacy.sum()),
                'intrinsic_seated_wand_visible_fraction':_visibility_ratio(body,legacy) if pose['seated_wand_pose'] else None,
                'reference_kind':'holder_with_seated_wand' if pose['seated_wand_pose'] else 'empty_holder',**pose}
        return result

    def observe(self,env,index,frame=None,*,physics=None,time=None,events=None):
        now=float(env.data.time) if time is None else float(time)
        event_list=env.trajectory.events if events is None else events
        event_kind='route_pass' if env.scene.table.get('mission_type')=='route' else 'rune'
        ordered=[e for e in event_list if e.get('kind')==event_kind and e['identity'] in self.identities and e['t']<=now+1e-9]
        for event in ordered:self.events[event['identity']]=event
        actual,reference=self._segment(env,physics)
        board={}
        for size in (640,224):
            if size==640:
                observed=np.isin(actual[:,:,0],self.board_ids)&(actual[:,:,1]==int(self.mj.mjtObj.mjOBJ_GEOM))
                unobscured=np.isin(reference[:,:,0],self.board_ids)&(reference[:,:,1]==int(self.mj.mjtObj.mjOBJ_GEOM))
            else:
                observed=_coverage(actual,self.board_ids);unobscured=_coverage(reference,self.board_ids)
            board[str(size)]={'visible_fraction':_visibility_ratio(observed,unobscured),
                              'reference_pixels':float(unobscured.sum())}
        self.board_visibility.append({'frame':int(index),'time':now,**board})
        visible={}
        groups={**{i:ids for i,ids in self.glyph_ids.items()},
                **{i+'_stone':ids for i,ids in self.stone_ids.items()},'crystal':self.crystal_ids,
                **{'holder_'+label:ids for label,ids in self.holder_ids.items()}}
        for name,ids in groups.items():
            ref=_coverage(reference,ids);obs=_coverage(actual,ids)
            area=float(ref.sum())
            visible[name]=float(np.minimum(obs,ref).sum()/max(1e-12,area)) if area>0 else 0.
            self.reference_pixels[name]=area
        self._holder_measurements=self._measure_holders(actual,reference)
        for label,row in self._holder_measurements.items():
            name='holder_'+label
            visible[name]=row['visible_fraction'];self.reference_pixels[name]=row['reference_pixels_224']
            visible[name+'_assembly']=row['assembly_visible_fraction']
            self.reference_pixels[name+'_assembly']=row['assembly_reference_pixels_224']
        if not self.frames:
            self.initial_holders={label:dict(row) for label,row in self._holder_measurements.items()}
        if self.holder_ids and frame is not None and all(visible['holder_'+label]>=.90 for label in self.holder_ids):
            self._measure_holder_appearance(actual,frame,index,now)
        # A wand seated in its holder is part of the result, not an occluder to wait out.
        seated=next((self._holder_references[label] for label,pose in self._holder_poses.items()
                     if pose['seated_wand_pose']),None) if self.holder_ids else self._seated_reference
        final=dict(visible)
        if seated is not None:
            for name,ids in groups.items():
                if not name.startswith('holder_'):
                    final[name]=_visibility_ratio(_coverage(actual,ids),_coverage(seated,ids))
        self.final=final;self.frames=index+1
        for j,event in enumerate(ordered):
            identity=event['identity']
            end=float(ordered[j+1]['t']) if j+1<len(ordered) else float('inf')
            if now>=end-1e-9:continue
            fraction=min(final[identity],final[identity+'_stone'])
            if fraction>self.best.get(identity,{}).get('visible_fraction',-1):
                self.best[identity]={'frame':int(index),'time':now,'visible_fraction':fraction,
                                     'glyph_reference_pixels_224':self.reference_pixels[identity]}
                if frame is not None:self.witness_frames[identity]=np.asarray(frame).copy()
        final_names=[*self.identities,*[i+'_stone' for i in self.identities]]+(['crystal'] if self.require_crystal else [])+[
            name for label in self.holder_ids for name in ('holder_'+label,'holder_'+label+'_assembly')]
        clear=all(final[name]>=.90 for name in final_names)
        self.clear_tail=self.clear_tail+1 if clear else 0

    def _measure_holder_appearance(self,segmentation,frame,index,time):
        # Appearance is reported separately; shape, material and visibility
        # carry admission. There is no colour-only comparison threshold.
        try:
            from skimage.color import rgb2lab,deltaE_ciede2000
        except Exception as error:
            self.holder_appearance={'available':False,'reason':'colour conversion unavailable: '+type(error).__name__};return
        low=np.asarray(Image.fromarray(np.asarray(frame)).resize((224,224),Image.Resampling.BOX))
        medians={};counts={}
        for label,ids in self.holder_ids.items():
            surface=[i for i in ids if not (self.model.geom(i).name or '').endswith('_bracket')]
            pixels=low[_coverage(segmentation,surface)>=.90]
            if len(pixels)<25:return
            medians[label]=np.median(pixels,axis=0).tolist();counts[label]=int(len(pixels))
        lab=rgb2lab(np.asarray([medians['start'],medians['end']])/255.)
        self.holder_appearance={'available':True,'frame':int(index),'time':float(time),'rgb_median_224':medians,
            'surface_pixels_224':counts,'delta_e_00':float(deltaE_ciede2000(lab[0],lab[1])),
            'scope':'Rendered surface-pixel medians in one clear 224px frame; includes lighting and shading, not a colour-only identity gate.'}

    def finish(self):
        board=board_visibility_admission(self.board_visibility,self.frames,self.board_bar)
        holders={label:dict(row) for label,row in self._holder_measurements.items()}
        holders_clear=all(_holder_visibility_gate(row['visible_fraction'],row['reference_pixels_224'],
                          row['assembly_visible_fraction'],row['assembly_reference_pixels_224']) for row in holders.values())
        passed=(board['passes'] and holders_clear and set(self.events)==set(self.identities) and self.clear_tail>=10 and
                all(self.best.get(i,{}).get('visible_fraction',0)>=.90 and
                    self.best.get(i,{}).get('glyph_reference_pixels_224',0)>=25 for i in self.identities))
        return {'passes':bool(passed),'frames':self.frames,'witnesses':self.best,'final':self.final,
                'board_visibility':{**board,'frames':self.board_visibility,
                    'scope':'Every rendered frame; visible slate/frame pixels divided by the same-state arm-and-wand-hidden reference. Stones, crystal and holders remain in both passes. At 224, area is BOX-filtered. This measures board-face occlusion separately from rune/result readability.'},
                'clear_tail_frames':self.clear_tail,'reference_pixels_224':self.reference_pixels,'holders':holders,'initial_holders':self.initial_holders,'holder_appearance':self.holder_appearance,
                'scope':'Geometry visibility at 224 pixels; not human or learned-policy recognition accuracy.',
                'holder_reference_scope':'Engineering interpretation of the insertion result: a physically seated wand is part of its holder assembly. The readability rule does not prescribe this reference construction. Rune/stone/crystal references remain arm+wand-hidden; holder body and assembly retain separate 90% gates.'}

    def close(self):
        if self.renderer is not None:self.renderer.close();self.renderer=None
