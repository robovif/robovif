"""Pot and cup geometry, adapted from the reviewed prototype.

The pot is a free rigid body. Its hidden collision-only inner reservoir and
spout channel contain free beads from reset; no release pose is authored.
"""
from __future__ import annotations
import math
import xml.etree.ElementTree as ET
import numpy as np
from vifbench.core.scene import Scene
from vifbench.envs.robot import build_robot_model_xml, _tool_down_matrix, _quat_from_matrix
FPS=20;Z=.76;FLOOR=Z+.012;CUP_H=.035;CUP_RADIUS=.035;RIM=FLOOR+CUP_H
POUR_TILT=math.radians(24);SPOUT_CLEAR=.070
RENDER_CONTRACT='pour_manner.native_tea.fill_band.v1'
MAX_EE_SPEED=.40
HOME_YAW=-math.pi
# A service pot with a short rising spout. Dimensions are metres; the spout
# centreline is 0.79 body radii from its lower-body root.
BODY_RADII=np.array([.055,.053,.050]);BODY_CENTER=np.array([0.,0.,.053])
SPOUT_ROOT=np.array([.044,0.,.043]);TIP=np.array([.067,0,.080])
MOUTH_NORMAL=np.array([.12,0.,math.sqrt(1-.12**2)])
GRIP=np.array([-.091,0,.045])
# A particle is out only once its centre clears the forward outer lip.
OUTLET_EXIT_X=.07575
# Carry and pour share the base height; changing the outlet cannot add a dip.
CARRY_Z=RIM+SPOUT_CLEAR-(math.cos(POUR_TILT)*TIP[2]-math.sin(POUR_TILT)*TIP[0])
# Shared cross-object palette: persistent, named identities; no position names.
NAMES=['red','blue','green','white','yellow','black','pink','brown']
# Rust, slate blue, sage, cream and mustard: retain the published identity names.
COLORS=[(.57,.35,.27,1),(.36,.47,.57,1),(.43,.54,.43,1),(.84,.80,.69,1),(.70,.57,.30,1),(.075,.065,.055,1),(.79,.40,.48,1),(.36,.19,.09,1)]
CREAM=(.94,.87,.71,1);POT=(.32,.52,.37,1);TEA=(.38,.13,.025,1)
SIDES={'base':np.array([-1.,0,0]),'far':np.array([1.,0,0]),'back':np.array([0,-1.,0]),'corner':np.array([math.sqrt(.5),-math.sqrt(.5),0.])}
# Origins are in table/world axes; the tray never rotates to face the camera.
def fmt(v):return ' '.join(f'{x:.9g}' for x in np.atleast_1d(v))
def rz(a):
 c,s=math.cos(a),math.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def ry(a):
 c,s=math.cos(a),math.sin(a);return np.array([[c,0,s],[0,1.,0],[-s,0,c]])
def geo(p,name,typ,size,pos=(0,0,0),color=CREAM,**kw):
 return ET.SubElement(p,'geom',name=name,type=typ,size=fmt(size),pos=fmt(pos),rgba=fmt(color),contype='0',conaffinity='0',group='1',**kw)
def cap(p,name,a,b,r,color):return ET.SubElement(p,'geom',name=name,type='capsule',size=str(r),fromto=fmt([*a,*b]),rgba=fmt(color),contype='0',conaffinity='0',group='1')
def rotation(yaw,tilt):return rz(yaw)@ry(tilt)
def minimum_jerk(t):return t*t*t*(10+t*(-15+6*t))

HOME=np.array([.045,.165,Z+.002])
GRASP_R=ry(-math.radians(40))@_tool_down_matrix(0)@rz(math.pi/2)

def hide_cozy_room_clutter(world):
 # Other tabletop families hide sampled clutter in apply_render_style. Pour
 # keeps its own colours, so apply only that visibility rule here. Otherwise
 # a sampled cabinet can intersect the window as well as duplicate wall art.
 if world.find(".//geom[@name='vif_style_frame']") is None:return
 for node in world.iter():
  name=node.get('name','')
  if node.tag not in ('body','geom') or not name.startswith('vif_backdrop_prop'):continue
  for geom in ([node] if node.tag=='geom' else node.iter('geom')):
   if geom.get('contype')!='0' or geom.get('conaffinity')!='0':
    raise ValueError('cozy room clutter must be noncolliding')
   geom.set('rgba','0 0 0 0');geom.attrib.pop('material',None)

def build_xml(scene):
 from vifbench.envs.native_panda import FingerTool, add_native_panda_actuators
 import vifbench.envs.robot as robot_module
 inventory=[NAMES.index(spec['id']) for spec,_ in scene.parts]
 xy=np.array([pose['xy'] for _,pose in scene.parts])
 n=len(inventory)
 # The asset builder must not interpret cup specs as its generic objects.
 empty=Scene(parts=[],seed=scene.seed,camera=scene.camera,table=scene.table)
 original_height=robot_module.TABLE_TOP_Z
 try:
  robot_module.TABLE_TOP_Z=Z
  xml=build_robot_model_xml(empty)
 finally:
  robot_module.TABLE_TOP_Z=original_height
 root=ET.fromstring(xml);world=root.find('worldbody')
 hide_cozy_room_clutter(world)
 for body in list(world.findall('body')):
  if body.get('mocap')=='true':world.remove(body)
 # Leave room for the fixed robot pedestal under this lowered table. The
 # shared left supports otherwise intersect its feet. Keep every yaw fixed.
 for g in world.iter('geom'):
  if g.get('name') in ['vif_backdrop_table_leg_2','vif_backdrop_table_leg_3','vif_backdrop_table_apron_west']:
   p=np.fromstring(g.get('pos'),sep=' ');p[0]+=.086;g.set('pos',fmt(p))
 # Modest table height is retained after reach testing. Tray is a single arc/cluster.
 geo(world,'tray_base','box',[.155,.133,.006],[-.085,-.035,Z+.006],(.48,.28,.13,1))
 for j,(p,s) in enumerate([([-.085,-.172,Z+.010],[.160,.004,.007]),([-.085,.102,Z+.010],[.160,.004,.007]),([-.244,-.035,Z+.010],[.004,.133,.007]),([.074,-.035,Z+.010],[.004,.133,.007])]):geo(world,f'tray_edge{j}','box',s,p,(.39,.22,.10,1))
 for g in world.findall('geom'):
  if g.get('name','').startswith('tray_'):
   tray_pos=np.fromstring(g.get('pos'),sep=' ');tray_pos[:2]+=scene.table.get('tray_shift',[0.,0.]);g.set('pos',fmt(tray_pos))
   g.set('contype','1');g.set('conaffinity','1');g.set('friction','.7 .005 .0001');g.set('solref','.006 1')
 for i,(c,identity) in enumerate(zip(xy,inventory)):
  b=ET.SubElement(world,'body',name=f'cup{i}',pos=fmt([*c,FLOOR]))
  floor_geom=geo(b,f'cup{i}_floor','cylinder',[CUP_RADIUS,.002],[0,0,.002],CREAM)
  floor_geom.set('margin','.003')
  for j,a in enumerate(np.linspace(0,2*math.pi,48,endpoint=False)):
   geo(b,f'cup{i}_wall{j}','box',[.0015,.0025,CUP_H/2],[CUP_RADIUS*math.cos(a),CUP_RADIUS*math.sin(a),CUP_H/2],COLORS[identity],quat=fmt(_quat_from_matrix(rz(a))))
  # Cream lip, visible coloured exterior. Handleless cups leave side access.
  for j,a in enumerate(np.linspace(0,2*math.pi,48,endpoint=False)):
   c0=[CUP_RADIUS*math.cos(a),CUP_RADIUS*math.sin(a),CUP_H];c1=[CUP_RADIUS*math.cos(a+math.pi/24),CUP_RADIUS*math.sin(a+math.pi/24),CUP_H]
   cap(b,f'cup{i}_rim{j}',c0,c1,.0015,CREAM)
  for g in b.findall('geom'):
   if any(k in g.get('name','') for k in ('wall','floor','rim')):
    g.set('contype','1');g.set('conaffinity','1');g.set('friction','.7 .01 .001');g.set('solref','.004 1')
 mat=geo(world,'pot_mat','cylinder',[.060,.001],[*HOME[:2],Z+.001],(.75,.68,.52,1))
 mat.set('contype','1');mat.set('conaffinity','3');mat.set('friction','.7 .005 .0001')
 mat.set('solref','.003 1')
 pot=ET.SubElement(world,'body',name='pot',pos=fmt(HOME),quat=fmt(_quat_from_matrix(rz(HOME_YAW))))
 ET.SubElement(pot,'freejoint',name='pot_joint')
 ET.SubElement(pot,'inertial',pos=fmt(BODY_CENTER),mass='.22',diaginertia='.0004 .0004 .0004')
 geo(pot,'pot_belly','ellipsoid',BODY_RADII,BODY_CENTER,POT)
 geo(pot,'pot_foot','cylinder',[.038,.003],[0,0,.003],POT)
 geo(pot,'pot_lid','ellipsoid',[.039,.037,.004],[0,0,.101],CREAM)
 geo(pot,'pot_knob','sphere',[.007],[0,0,.110],(.45,.25,.09,1))
 spout_mid=SPOUT_ROOT+.52*(TIP-SPOUT_ROOT)
 cap(pot,'spout0',SPOUT_ROOT,spout_mid,.009,POT)
 # A real open tube: individual convex wall sectors preserve its hollow in
 # both rendering and the conservative native mesh-distance audit.
 axis=(TIP-spout_mid)/np.linalg.norm(TIP-spout_mid);v=np.array([0.,1.,0.]);w=np.cross(axis,v)
 assets=root.find('asset')
 if assets is None:assets=ET.SubElement(root,'asset')
 for j in range(32):
  vertices=[]
  # A gently upward-cut terminal rim exposes the real recess from all
  # retained camera bearings, rather than hiding it behind a grazing lip.
  for ring,centre in enumerate([spout_mid,TIP]):
   ring_w=w if ring==0 else np.cross(MOUTH_NORMAL,v)
   for radius in [.0055,.008]:
    for a in [j*2*math.pi/32,(j+1)*2*math.pi/32]:vertices.append(centre+radius*(math.cos(a)*v+math.sin(a)*ring_w))
  mesh=f'spout_wall_mesh{j}'
  ET.SubElement(assets,'mesh',name=mesh,vertex=fmt(np.array(vertices).ravel()),face='0 1 3 0 3 2 4 6 7 4 7 5 0 4 5 0 5 1 2 3 7 2 7 6 0 2 6 0 6 4 1 5 7 1 7 3')
  geo(pot,'spout1' if j==0 else f'spout_wall{j}','mesh',[],mesh=mesh,color=POT)
 mouthR=np.column_stack([v,np.cross(MOUTH_NORMAL,v),MOUTH_NORMAL])
 geo(pot,'spout_mouth','cylinder',[.0055,.0003],TIP-MOUTH_NORMAL*.0015,TEA,quat=fmt(_quat_from_matrix(mouthR)))
 # A 12 mm bar parallel to the leaning fingers, rather than a vertical bar
 # intersecting their pads. The rear loop gives the inner finger clearance.
 axis=np.array([-math.sin(math.radians(40)),0,math.cos(math.radians(40))]);bottom=GRIP-axis*.026;top=GRIP+axis*.024
 # Two tangent-matched cubic curves form one rounded bar. Dense round-ended
 # sweep sections have no visible corners; the rear tangent matches fingers.
 curves=[np.array([[-.040,0,.019],[-.064,0,.003],GRIP-axis*.034,GRIP]),
         np.array([GRIP,GRIP+axis*.034,[-.074,0,.111],[-.039,0,.086]])]
 pieces=[]
 for curve in curves:
  points=[(1-t)**3*curve[0]+3*(1-t)**2*t*curve[1]+3*(1-t)*t*t*curve[2]+t**3*curve[3] for t in np.linspace(0,1,33)]
  pieces.extend(zip(points[:-1],points[1:]))
 # Keep handle1 as the segment at the pinch for existing grasp diagnostics.
 names=['handle0']+[f'handle_curve{j}' for j in range(1,31)]+['handle1','handle2']+[f'handle_curve{j}' for j in range(33,64)]
 for name,(a,b) in zip(names,pieces):cap(pot,name,a,b,.006,POT)
 ET.SubElement(pot,'site',name='spout_tip',pos=fmt(TIP),size='.001',rgba='0 0 0 0')
 ET.SubElement(pot,'site',name='handle_grasp',pos=fmt(GRIP),size='.001',rgba='0 0 0 0')
 # External shell collides with robot/cups/table; beads use the hollow inner
 # reservoir. A separate collision mask avoids a solid ellipsoid interior.
 for g in pot.findall('geom'):
  g.set('contype','2');g.set('conaffinity','1');g.set('solref','.003 1')
  g.set('solimp','.99 .999 .0001');g.set('friction','1.2 .006 .003');g.set('condim','6')
  if g.get('name')=='spout1' or g.get('name','').startswith('spout_wall'):
   g.set('conaffinity','5');g.set('friction','.001 .00001 .00001');g.set('condim','3')
 # A shallow rising reservoir floor becomes downhill during a pour.
 # Containment is physical throughout, with one continuous outlet channel.
 def inner(name,typ,size,pos,**kw):
  g=geo(pot,name,typ,size,pos,color=(0,0,0,0),**kw)
  g.set('group','4');g.set('contype','8');g.set('conaffinity','4')
  g.set('friction','.001 .00001 .00001');g.set('solref','.003 1');g.set('margin','.0006')
  return g
 # A true hollow shell keeps material inside the rendered belly during
 # coupled arm motion. The front port joins the inner funnel and spout.
 def shell_point(theta,phi,radii):
  return BODY_CENTER+radii*np.array([math.sin(theta)*math.cos(phi),
                                    math.sin(theta)*math.sin(phi),math.cos(theta)])
 for latitude in range(10):
  lo=max(1e-4,latitude*math.pi/10);hi=min(math.pi-1e-4,(latitude+1)*math.pi/10)
  for sector in range(24):
   a=sector*2*math.pi/24;b=(sector+1)*2*math.pi/24
   midpoint=shell_point((lo+hi)/2,(a+b)/2,BODY_RADII)
   if midpoint[0]>.035 and abs(midpoint[1])<.018 and .030<midpoint[2]<.080:continue
   vertices=np.array([shell_point(t,p,r) for r in (BODY_RADII-.002,BODY_RADII)
                      for t,p in ((lo,a),(lo,b),(hi,a),(hi,b))])
   name=f'reservoir_shell_{latitude}_{sector}'
   ET.SubElement(assets,'mesh',name=name+'_mesh',vertex=fmt(vertices.ravel()))
   inner(name,'mesh',[],[0,0,0],mesh=name+'_mesh')
 inner('reservoir_floor','box',[.043,.031,.0015],[0,0,.044],quat=fmt(_quat_from_matrix(ry(-.30))))
 inner('reservoir_back','box',[.0015,.034,.040],[-.043,0,.060])
 for sign in (-1,1):
  inner(f'reservoir_side{sign}','box',[.044,.0015,.040],[0,sign*.032,.060])
 # Funnel walls narrow smoothly toward the short spout.
 for sign in (-1,1):
  a=np.array([.018,sign*.032,.065]);b=np.array([.052,sign*.0055,.062])
  mid=(a+b)/2;mid[2]=.065
  delta=b[:2]-a[:2];length=np.linalg.norm(delta)
  R=rz(math.atan2(delta[1],delta[0]))
  inner(f'funnel{sign}','box',[length/2,.0015,.040],mid,quat=fmt(_quat_from_matrix(R)))
 for sign in (-1,1):
  # Start after the tapered funnel guides grains inside the narrow corridor;
  # an earlier square leading face traps them at the mouth's outer corners.
  inner(f'neck{sign}','box',[.005,.0015,.040],[.058,sign*.0055,.065])
 # Overlapping tapered prisms close the full-width floor under the funnel.
 # Thin strips left beside a narrow channel let beads bypass the outlet.
 def ramp(name,x0,x1,z0,z1,w0,w1):
  vertices=np.array([[x,y,z] for x,z,w in ((x0,z0,w0),(x1,z1,w1))
                     for y in (-w,w) for z in (.020 if name=='funnel_floor_a' else z-.003,z)])
  mesh=name+'_mesh'
  ET.SubElement(assets,'mesh',name=mesh,vertex=fmt(vertices.ravel()),
     face='0 1 3 0 3 2 4 6 7 4 7 5 0 4 5 0 5 1 2 3 7 2 7 6 0 2 6 0 6 4 1 5 7 1 7 3')
  inner(name,'mesh',[],[0,0,0],mesh=mesh)
 ramp('funnel_floor_a',.016,.044,.0505,.0592,.034,.021)
 ramp('funnel_floor_b',.042,.072,.042,.08067,.022,.0045)
 inner('reservoir_roof','box',[.045,.034,.001],[0,0,.090])
 # Spawn the complete supply inside the reservoir at reset. After reset no
 # bead, pot or arm qpos writes are allowed.
 grain_rng=np.random.default_rng(scene.seed^163171)
 for j in range(n*12):
  layer=j//36;rows=(min(36,n*12-layer*36)+5)//6
  local=np.array([-.028+(j%6)*.008, (((j%36)//6)-(rows-1)/2)*.008, .061+layer*.009])
  local+=grain_rng.uniform(-.0003,.0003,3)
  p=HOME+rz(HOME_YAW)@local
  b=ET.SubElement(world,'body',name=f'bead{j}',pos=fmt(p))
  ET.SubElement(b,'joint',type='free',name=f'bead_joint{j}',damping='.00008835')
  ET.SubElement(b,'inertial',pos='0 0 0',mass='.000001767',diaginertia='3.97575e-13 3.97575e-13 3.97575e-13')
  g=geo(b,f'bead{j}','sphere',[.00075],color=TEA)
  g.set('group','4');g.set('mass','.000001767');g.set('margin','.0012');g.set('contype','4');g.set('conaffinity','13')
  g.set('condim','3');g.set('friction','.001 .00001 .00001');g.set('solref','.003 1')
 for i in range(n):geo(world,f'tea_surface{i}','cylinder',[.001,.0001],[0,0,-10],TEA)
 geo(world,'tea_stream','capsule',[.001,.001],[0,0,-10],TEA)
 opt=root.find('option')
 opt.set('gravity','0 0 -9.81');opt.set('timestep','.002');opt.set('integrator','implicitfast');opt.set('iterations','60')
 # Native controller base-velocity site (the robosuite prefixed site remains).
 for parent in world.iter():
  for site in list(parent.findall('site')):
   if site.get('name')=='robot0_right_center':
    ET.SubElement(parent,'site',**{**site.attrib,'name':'right_center'})
 for g in world.iter('geom'):
  if 'finger' in g.get('name','') and 'pad_collision' in g.get('name',''):
   g.set('friction','1.2 .006 .003');g.set('condim','6')
   g.set('solref','.003 1');g.set('solimp','.99 .999 .0001')
 # Replace the pre-existing robosuite motors with the shared native plant's
 # bounded public actuators (same physical Panda and hand).
 act=root.find('actuator')
 if act is not None:root.remove(act)
 equality=root.find('equality')
 if equality is not None:root.remove(equality)
 tool=FingerTool(joint_names=('gripper0_right_finger_joint1','gripper0_right_finger_joint2'),
                 contact_prefixes=('gripper0_right_finger1','gripper0_right_finger2'),
                 open_positions=(.025,-.025),force_limit_N=35.)
 add_native_panda_actuators(root,tool,joint_names=tuple(f'robot0_joint{i}' for i in range(1,8)))
 return ET.tostring(root,encoding='unicode'),tool
