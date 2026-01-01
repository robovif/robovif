#!/usr/bin/env python3
"""Geometry and visual cable relaxation retained from the approved prototype.

Cables exert no force; all clamps are free articulated rigid bodies.
This module contains no robot controller or inverse kinematics.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.linalg import solve_banded
from scipy.spatial import cKDTree
from .fast_projection import project as compiled_project

Z = .8
R = .0022
N = 81
LENGTHS = np.array([.72,.82])
COLORS = dict(red='.49 .12 .095 1', black='.065 .075 .08 1',
              copper='.66 .43 .23 1', metal='.57 .59 .57 1',
              case='.20 .27 .25 1', lid='.31 .36 .32 1', cream='.85 .81 .68 1')


def f(x):
    return ' '.join(f'{v:.9g}' for v in np.asarray(x).ravel())


def geom(parent, name, kind, pos, size, color='metal', **kw):
    return ET.SubElement(parent, 'geom', name=name, type=kind, pos=f(pos),
                         size=f(size), rgba=COLORS.get(color,color), **kw)


def capsule_pose(a,b):
    v=b-a
    length=np.linalg.norm(v)
    axis=v/max(length,1e-12)
    q=np.r_[1+axis[2],-axis[1],axis[0],0.]
    if np.linalg.norm(q)<1e-8:q=np.array([0.,1,0,0])
    return (a+b)/2,q/np.linalg.norm(q),length/2


class Cables:
    def __init__(self,m,d,tails,solids):
        self.m,self.d=m,d
        self.ids=np.array([[m.geom(f'cable{k}_{j}').id for j in range(N-1)] for k in range(2)])
        m.geom_sameframe[self.ids.ravel()]=0
        self.solid_ids=[m.geom(n).id for n in solids]
        self.kind_ids={kind:np.array([g for g in self.solid_ids if m.geom_type[g]==kind
                and not m.geom(g).name.endswith('_strain')])
            for kind in (mujoco.mjtGeom.mjGEOM_BOX,mujoco.mjtGeom.mjGEOM_CYLINDER,mujoco.mjtGeom.mjGEOM_CAPSULE)}
        self.projection_geometry = None
        self.paths=[]
        self.lengths=LENGTHS.tolist()
        self.rest=np.array(self.lengths)/(N-1)
        for k in range(2):
            a,b=tails[2*k:2*k+2]
            # Seed as a long U on the tabletop; relaxation keeps this topology.
            theta=np.linspace(np.pi,0,101)
            side=1 if k==0 else -1
            arc=np.c_[.20*np.cos(theta),side*(.177+.003*np.sin(theta)),
                      np.full(len(theta),Z+R+k*.006)]
            controls=np.vstack([a,arc,b])
            ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(controls,axis=0),axis=1))]
            path=np.column_stack([np.interp(np.linspace(0,ds[-1],N),ds,controls[:,j]) for j in range(3)])
            self.paths.append(path)
        self.paths=np.array(self.paths)

    def snapshot_solids(self):
        # A step call changes visual cables only. Refresh these measured
        # solid poses once per call instead of rebuilding them 1,200 times.
        self.projection_geometry = {}
        for kind,ids in self.kind_ids.items():
            if not len(ids):
                continue
            self.projection_geometry[kind] = (
                self.d.geom_xpos[ids].copy(), self.d.geom_xmat[ids].reshape(-1,3,3).copy(),
                self.m.geom_size[ids].copy(),
                np.array([self.m.geom(g).name.startswith('rack') or self.m.geom(g).name.endswith('_pan') for g in ids]))
        groups = list(self.projection_geometry.items())
        if groups:
            self.fast_centers = np.concatenate([values[0] for _,values in groups])
            self.fast_matrices = np.concatenate([values[1] for _,values in groups])
            self.fast_sizes = np.concatenate([values[2] for _,values in groups])
            self.fast_kinds = np.concatenate([np.full(len(values[0]),int(kind),dtype=np.int64) for kind,values in groups])
            self.fast_racks = np.concatenate([values[3] for _,values in groups])
            radii = []
            for kind,values in groups:
                size = values[2]
                if kind == mujoco.mjtGeom.mjGEOM_BOX:
                    radius = np.linalg.norm(size+R+.0018,axis=1)
                elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    radius = np.linalg.norm(size[:,:2]+R+.0018,axis=1)
                else:
                    radius = size[:,0]+size[:,1]+R+.0010
                radii.extend((radius+1e-6)**2)
            self.fast_radius2 = np.asarray(radii)

    def project(self,p):
        if self.projection_geometry is None:
            self.snapshot_solids()
        if compiled_project is not None and self.projection_geometry:
            compiled_project(p.reshape(-1,3),self.fast_centers,self.fast_matrices,self.fast_sizes,
                             self.fast_kinds,self.fast_racks,self.fast_radius2)
            return
        # Project cable centre points onto the complement of each inflated
        # convex solid. A final swept-capsule check also catches between-node
        # intersections (points alone are not the publication check).
        p[:,:,2]=np.maximum(p[:,:,2],Z+R+.00015)
        # Rounded layout envelope keeps the laid slack on the tabletop without
        # the square corners produced by clipping against a rectangular area.
        delta=p[:,:,:2]
        corner=.020
        outside=np.maximum(np.abs(delta)-([.222,.185]-np.array([corner,corner])),0)
        norm=np.linalg.norm(outside,axis=2)
        excess=np.maximum(norm-corner,0)
        laid=p[:,:,2]<Z+.020
        envelope=p[:,:,:2]-np.sign(delta)*outside/np.maximum(norm,1e-12)[:,:,None]*excess[:,:,None]
        p[laid,:2]=envelope[laid]
        points=p.reshape(-1,3)
        for kind in (mujoco.mjtGeom.mjGEOM_BOX,mujoco.mjtGeom.mjGEOM_CYLINDER,mujoco.mjtGeom.mjGEOM_CAPSULE):
            ids=self.kind_ids[kind]
            if not len(ids):continue
            center,mat,size,rack=self.projection_geometry[kind]
            local=np.einsum('pgi,gij->pgj',points[:,None]-center[None],mat)
            q=local.copy()
            if kind==mujoco.mjtGeom.mjGEOM_BOX:
                half=size+R+.0018
                depth=half[None]-np.abs(local)
                inside=np.all(depth>0,axis=2)
                choice=depth.copy()
                # A supported fixture has no route below the table. Project
                # low cable points above it, avoiding a floor/projection
                # cycle when a segment straddles the fixture.
                low=points[:,2]<Z+.04
                axis=np.argmin(choice,axis=2)
                upward=low[:,None]&rack[None]&inside
                axis[upward]=2
                pi,gi=np.where(inside);ax=axis[pi,gi]
                q[pi,gi,ax]=np.where(local[pi,gi,ax]>=0,1,-1)*half[gi,ax]
                pi,gi=np.where(upward)
                q[pi,gi,2]=half[gi,2]
                priority=np.where(inside,np.min(depth,axis=2),-1.)
            elif kind==mujoco.mjtGeom.mjGEOM_CYLINDER:
                radial=np.linalg.norm(local[:,:,:2],axis=2)
                rr=size[:,0]+R+.0018;zz=size[:,1]+R+.0018
                dr=rr[None]-radial;dz=zz[None]-np.abs(local[:,:,2])
                inside=(dr>0)&(dz>0);side=inside&(dr<dz)
                pi,gi=np.where(side)
                q[pi,gi,:2]*=(rr[gi]/np.maximum(radial[pi,gi],1e-10))[:,None]
                pi,gi=np.where(inside&~side)
                q[pi,gi,2]=np.where(local[pi,gi,2]>=0,1,-1)*zz[gi]
                priority=np.where(inside,np.minimum(dr,dz),-1.)
            else:
                nearest=local.copy();nearest[:,:,:2]=0
                nearest[:,:,2]=np.clip(nearest[:,:,2],-size[None,:,1],size[None,:,1])
                delta=local-nearest;dist=np.linalg.norm(delta,axis=2)
                radius=size[:,0]+R+.0010
                inside=dist<radius[None]
                q=nearest+delta*(radius[None]/np.maximum(dist,1e-10))[:,:,None]
                priority=np.where(inside,radius[None]-dist,-1.)
            chosen=np.argmax(priority,axis=1);pi=np.flatnonzero(np.max(priority,axis=1)>0)
            gi=chosen[pi]
            points[pi]=np.einsum('pi,pji->pj',q[pi,gi],mat[gi])+center[gi]

    def step(self,tails,iterations=100):
        self.snapshot_solids()
        p=self.paths
        fixed=tails.reshape(2,2,3)
        weights=np.ones(N);weights[[0,-1]]=0
        for it in range(iterations):
            # Small downward relaxation, then a coupled link-length
            # projection. Endpoints are the moving strain reliefs throughout.
            p[:,1:-1,2]-=.00008
            p[:,1:-1]+=.12*(p[:,:-2]+p[:,2:]-2*p[:,1:-1])
            # Jumper leads have a finite bend radius. Avoid folded adjacent
            # links before enforcing their exact individual lengths.
            for span,factor in ((2,1.86),(3,2.55)):
                v=p[:,span:]-p[:,:-span];length=np.linalg.norm(v,axis=2)
                delta=v*(np.maximum(self.rest[:,None]*factor-length,0)/
                    np.maximum(length,1e-9))[:,:,None]*.25
                p[:,:-span]-=delta;p[:,span:]+=delta
            for k in range(2):
                v=np.diff(p[k],axis=0);length=np.linalg.norm(v,axis=1)
                direction=v/np.maximum(length,1e-9)[:,None]
                off=-weights[1:-1]*np.sum(direction[:-1]*direction[1:],axis=1)
                ab=np.zeros((3,N-1));ab[1]=weights[:-1]+weights[1:]+1e-5
                ab[0,1:]=off;ab[2,:-1]=off
                lam=solve_banded((1,1),ab,-(length-self.rest[k]))
                change=lam[:,None]*direction
                p[k,:-1]-=weights[:-1,None]*change
                p[k,1:]+=weights[1:,None]*change
            self.project_links()
            self.separate()
            self.project_links()
            p[:,0]=fixed[:,0];p[:,-1]=fixed[:,1]
        self.update_geometry()
        return np.sum(np.linalg.norm(np.diff(p,axis=1),axis=2),axis=1)

    def update_geometry(self):
        p=self.paths
        for k in range(2):
            for j,g in enumerate(self.ids[k]):
                pos,q,half=capsule_pose(p[k,j],p[k,j+1])
                self.m.geom_pos[g]=pos;self.m.geom_quat[g]=q
                self.m.geom_size[g,1]=half
        mujoco.mj_forward(self.m,self.d)

    def repair(self,probe):
        # Finish with the same signed surface query used for measurement.
        # This catches rare corners that lie between the projection samples.
        for group in ('cable_scene','cable_cable'):
            if probe[group]['gap_m']>=-1e-7:continue
            names=probe[group]['pair'];a,b=[self.m.geom(n).id for n in names]
            witness=np.zeros(6)
            distance=mujoco.mj_geomDistance(self.m,self.d,a,b,.06,witness)
            if distance>=0:continue
            # Use a numerical translation gradient here rather than assuming
            # a witness ordering for penetrating capsule/box contacts.
            saved=self.m.geom_pos[a].copy();gradient=np.zeros(3);eps=.00002
            for axis in range(3):
                self.m.geom_pos[a]=saved;self.m.geom_pos[a,axis]+=eps
                mujoco.mj_forward(self.m,self.d)
                plus=mujoco.mj_geomDistance(self.m,self.d,a,b,.06,None)
                self.m.geom_pos[a]=saved;self.m.geom_pos[a,axis]-=eps
                mujoco.mj_forward(self.m,self.d)
                minus=mujoco.mj_geomDistance(self.m,self.d,a,b,.06,None)
                gradient[axis]=(plus-minus)/(2*eps)
            self.m.geom_pos[a]=saved;mujoco.mj_forward(self.m,self.d)
            normal=gradient/max(np.linalg.norm(gradient),1e-12)
            amount=.0002-distance
            both=names[1].startswith('cable')
            for name,sign,point in [(names[0],1,witness[:3]),(names[1],-1,witness[3:])]:
                if not name.startswith('cable'):continue
                cable,j=map(int,name.removeprefix('cable').split('_'))
                p=self.paths[cable];v=p[j+1]-p[j]
                fraction=np.clip((point-p[j])@v/max(v@v,1e-12),0,1)
                wa=(1-fraction) if j>0 else 0.
                wb=fraction if j+1<N-1 else 0.
                denom=max(wa*wa+wb*wb,.10)
                push=normal*sign*amount/(2 if both else 1)/denom
                p[j]+=push*wa;p[j+1]+=push*wb
            self.update_geometry()

    def separate(self):
        # Exact closest points of line segments; node-only repulsion misses
        # crossings between nodes. Capsule radii are then applied explicitly.
        p=self.paths
        start=p[:,:-1].reshape(-1,3);end=p[:,1:].reshape(-1,3)
        midpoint=(start+end)/2
        reach=float(np.max(np.linalg.norm(end-start,axis=1)))+2*R+.003
        pairs=np.array(list(cKDTree(midpoint).query_pairs(reach)))
        if len(pairs)==0:return
        a,b=pairs.T;per=N-1
        good=(a//per!=b//per)|(np.abs(a-b)>2)
        a,b=a[good],b[good]
        if len(a)==0:return
        u=end[a]-start[a];v=end[b]-start[b];w=start[a]-start[b]
        dot=lambda x,y:np.sum(x*y,axis=1)
        aa,bb,cc,dd,ee=dot(u,u),dot(u,v),dot(v,v),dot(u,w),dot(v,w)
        den=aa*cc-bb*bb
        s=np.clip((bb*ee-cc*dd)/np.maximum(den,1e-16),0,1)
        for _ in range(3):
            t=np.clip((bb*s+ee)/np.maximum(cc,1e-16),0,1)
            s=np.clip((bb*t-dd)/np.maximum(aa,1e-16),0,1)
        diff=start[b]+t[:,None]*v-start[a]-s[:,None]*u
        dist=np.linalg.norm(diff,axis=1)
        hit=dist<2*R+.002
        a,b,s,t,diff,dist=a[hit],b[hit],s[hit],t[hit],diff[hit],dist[hit]
        if not len(a):return
        normal=diff/np.maximum(dist,1e-9)[:,None]
        flat=np.abs(diff[:,2])<.0005
        normal[flat]=[0,0,1]
        denom=(1-s)**2+s*s+(1-t)**2+t*t
        correction=normal*((2*R+.002-dist)/denom)[:,None]*.95
        changes=np.zeros_like(p);counts=np.zeros(p.shape[:2])
        for ids,sign,fraction in [(a,-1,s),(b,1,t)]:
            k=ids//per;j=ids%per
            np.add.at(changes,(k,j),sign*correction*(1-fraction)[:,None])
            np.add.at(changes,(k,j+1),sign*correction*fraction[:,None])
            np.add.at(counts,(k,j),1-fraction)
            np.add.at(counts,(k,j+1),fraction)
        p+=changes/np.maximum(1,counts)[:,:,None]

    def project_links(self):
        p=self.paths
        self.project(p)
        # A surface/corner can lie between chain nodes. Project quarter-link
        # samples too and transfer their corrections to the segment ends.
        for u in (.25,.5,.75):
            samples=p[:,:-1]*(1-u)+p[:,1:]*u
            before=samples.copy();self.project(samples)
            delta=(samples-before)/((1-u)**2+u*u)
            p[:,:-1]+=delta*(1-u)*.8
            p[:,1:]+=delta*u*.8
        self.project(p)


class Checker:
    def __init__(self,m,solids):
        self.m=m
        allsol=[m.geom(n).id for n in solids]
        fixed=[g for g in allsol if not m.geom(g).name.startswith('clamp')]
        clamps=[[g for g in allsol if m.geom(g).name.startswith(f'clamp{i}_')] for i in range(4)]
        arm=[g for g in range(m.ngeom) if m.geom(g).name.startswith(('robot0_','gripper0_'))
             and ('collision' in m.geom(g).name or m.geom(g).name.endswith('_col'))]
        table=[g for g in range(m.ngeom) if m.geom(g).name.startswith('table_collision')]
        cable=[[m.geom(f'cable{k}_{j}').id for j in range(N-1)] for k in range(2)]
        joins={(cable[k][0],m.geom(f'clamp{2*k}_strain').id) for k in range(2)}
        joins|={(cable[k][-1],m.geom(f'clamp{2*k+1}_strain').id) for k in range(2)}
        self.groups={
            'clamp_scene':[(a,b) for cs in clamps for a in cs for b in fixed],
            'clamp_clamp':[(a,b) for i in range(4) for j in range(i+1,4) for a in clamps[i] for b in clamps[j]],
            'robot_scene':[(a,b) for a in arm for b in allsol+table],
            'cable_scene':[(a,b) for cc in cable for a in cc for b in allsol+arm+table if (a,b) not in joins],
            'cable_cable':[(a,b) for a in cable[0] for b in cable[1]]+
                [(a,b) for cc in cable for i,a in enumerate(cc) for j,b in enumerate(cc) if j>i+2],
        }
        # Adjacent links share their intended mechanical joint. Other robot
        # collision meshes must clear one another.
        def relatives(b):
            out=[b]
            for _ in range(2):b=int(m.body_parentid[b]);out.append(b)
            return out
        self.groups['robot_self']=[(a,b) for i,a in enumerate(arm) for b in arm[i+1:]
            if int(m.geom_bodyid[a]) not in relatives(int(m.geom_bodyid[b]))
            and int(m.geom_bodyid[b]) not in relatives(int(m.geom_bodyid[a]))]
        self.groups={k:np.array(v,dtype=int).reshape(-1,2) for k,v in self.groups.items()}
        self.rows=[]
        self.minimum={}

    def frame(self,d,t,record=True):
        row={'t':float(t)}
        # Bounding spheres conservatively prune only pairs that cannot be the
        # smallest gap. Capsules use their live half length, not compile-time
        # rbound. Exact MuJoCo signed distances decide the remaining pairs.
        radius=self.m.geom_rbound.copy()
        cap=self.m.geom_type==mujoco.mjtGeom.mjGEOM_CAPSULE
        radius[cap]=np.sum(self.m.geom_size[cap,:2],axis=1)
        for name,pairs in self.groups.items():
            a,b=pairs.T
            lower=np.linalg.norm(d.geom_xpos[a]-d.geom_xpos[b],axis=1)-radius[a]-radius[b]
            best=.05;pair=None
            for idx in np.flatnonzero(lower<.05):
                x,y=map(int,pairs[idx])
                kinds=[int(self.m.geom_type[g]) for g in (x,y)]
                if sorted(kinds)==[int(mujoco.mjtGeom.mjGEOM_SPHERE),int(mujoco.mjtGeom.mjGEOM_CYLINDER)]:
                    sphere,cylinder=(x,y) if kinds[0]==int(mujoco.mjtGeom.mjGEOM_SPHERE) else (y,x)
                    local=(d.geom_xpos[sphere]-d.geom_xpos[cylinder])@d.geom_xmat[cylinder].reshape(3,3)
                    q=np.array([np.linalg.norm(local[:2])-self.m.geom_size[cylinder,0],
                                abs(local[2])-self.m.geom_size[cylinder,1]])
                    distance=float(min(max(q),0)+np.linalg.norm(np.maximum(q,0))-self.m.geom_size[sphere,0])
                else:distance=mujoco.mj_geomDistance(self.m,d,x,y,.06,None)
                if distance<best:best=float(distance);pair=[self.m.geom(x).name,self.m.geom(y).name]
            row[name]=dict(gap_m=best,pair=pair)
            if record and (name not in self.minimum or best<self.minimum[name]['gap_m']):
                self.minimum[name]=dict(gap_m=best,t=float(t),pair=pair)
        if record:self.rows.append(row)
        return row
