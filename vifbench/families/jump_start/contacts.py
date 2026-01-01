"""Native jaw seats, measured from contact and physical pose at every 2 ms."""
import numpy as np
from .layout import point

def tails(m,d):
    return np.array([d.geom_xpos[m.geom(f'clamp{i}_strain').id]+
        d.geom_xmat[m.geom(f'clamp{i}_strain').id].reshape(3,3)@np.array([0,0,-.0061]) for i in range(4)])


def observe(m,d,c):
    pairs=[];held=set();jaws={};maximum_depth=0.;worst=None
    for ct in d.contact:
        if ct.dist>0:continue
        a,b=[m.geom(int(g)).name for g in ct.geom]
        if float(-ct.dist)>maximum_depth:
            maximum_depth=float(-ct.dist);worst=[a,b]
        pairs.append((a,b))
        for clamp,other in ((a,b),(b,a)):
            if not clamp.startswith('clamp'):continue
            i=int(clamp[5])
            if 'gripper0_' in other:held.add(i)
            if ('_jaw' in clamp or '_tooth' in clamp) and other.endswith('_post'):
                side=-1 if '_-1_' in clamp else 1
                jaws.setdefault((i,other),set()).add(side)
    seats={}
    for (i,post),sides in jaws.items():
        if len(sides)<2:continue
        identity=int(post[3]);kind=post.split('_')[1]
        xyz=d.xpos[m.body(f'clamp{i}').id]
        mat=d.xmat[m.body(f'clamp{i}').id].reshape(3,3)
        delta=xyz-point(c,identity,kind)
        # Placement is a retained bilateral spring grip, not a prescribed
        # perfectly vertical clamp pose. Small natural lean is admissible.
        # Root bounds exclude a fallen clamp touching with a distant corner.
        angles=[-s*float(d.qpos[m.joint(f'jaw{i}_{s}').qposadr[0]]) for s in (-1,1)]
        if (np.linalg.norm(delta[:2])<=.012 and abs(delta[2])<=.008
                and mat[2,2]>=np.cos(np.deg2rad(30)) and all(.005<a<.20 for a in angles)):
            seats[i]=(identity,kind)
    return pairs,seats,held,maximum_depth,worst
