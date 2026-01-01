"""330 mm page and shallow upright marker cups with exposed grip bands."""
import copy
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from vifbench.core.scene import Scene
from vifbench.envs.tabletop import build_mj_scene
from vifbench.envs.robot import build_robot_model_xml
from .catalog import PAGE_SIZE,SHADES,rgb,ASSETS

PARK_R=np.eye(3)
DRAW_R=np.eye(3)
FLIP=np.diag([1.,-1.,-1.])
ROLL=Rotation.from_euler('z',np.pi/2).as_matrix()
GRIP=.125
TIP_RADIUS=.010
INITIAL_Q=(0.,-.5,-.7,-2.,0.,1.5,.7)
JOINTS=tuple(f'robot0_joint{i}' for i in range(1,8))


def fmt(value): return ' '.join(f'{v:.9g}' for v in np.asarray(value).ravel())
def qfmt(rotation):
    q=Rotation.from_matrix(rotation).as_quat()
    return fmt([q[3],*q[:3]])
def solid(parent,name,kind,**kw):
    return ET.SubElement(parent,'geom',name=name,type=kind,contype='1',conaffinity='1',
                         friction='1.2 .005 .0001',solref='.008 1',group='1',**kw)

def slots(scene):
    shift=np.r_[scene.table['holder_xy'],0.]
    return [np.array([x,-.235,.025])+shift for x in np.linspace(-.1875,.2675,8)]

def marker(world,i,shade,position):
    body=ET.SubElement(world,'body',name=f'marker_{i}',pos=fmt(position),quat=qfmt(PARK_R))
    # Light passive drag damps the free marker's tiny contact-induced spin.
    ET.SubElement(body,'joint',name=f'marker_free_{i}',type='free',damping='.0001')
    col=fmt([*(rgb(shade)/255),1])
    solid(body,f'barrel_{i}','cylinder',size='.016 .0575',pos='0 0 .0805',rgba=col,mass='.041')
    solid(body,f'grip_flat_{i}','box',size='.013 .0165 .012',pos='0 0 .125',rgba=col,mass='.004')
    solid(body,f'cap_{i}','cylinder',size='.0165 .006',pos='0 0 .144',rgba=col,mass='.005')
    ET.SubElement(body,'geom',name=f'grip_band_{i}',type='cylinder',group='1',size='.0161 .002',pos='0 0 .125',rgba='.91 .88 .80 1',contype='0',conaffinity='0')
    solid(body,f'nose_{i}','cylinder',size='.010 .0055',pos='0 0 .0175',rgba='.88 .86 .79 1',mass='.003')
    tip=ET.SubElement(body,'body',name=f'tip_body_{i}',pos='0 0 0')
    nib=solid(tip,f'nib_{i}','capsule',size='.010',fromto='0 0 .010 0 0 .012',rgba=col,mass='.002')
    nib.set('solref','.004 1')
    # A tiny flat centre supports the upright marker in the generously sized
    # cup. The rounded nib itself still makes real paper contact for filling.
    heel=solid(tip,f'nib_base_{i}','cylinder',size='.002 .0005',pos='0 0 .0005',rgba=col,mass='.0002')
    heel.set('solref','.004 1')


def build_xml(scene,tool):
    from vifbench.envs.native_panda import add_native_panda_actuators
    # Scene-neutral room builder: semantic region entries are not rigid objects.
    empty=Scene(seed=scene.seed,camera=scene.camera,table={**scene.table,'family':'coloring'},parts=[])
    root=ET.fromstring(build_mj_scene(empty))
    asset=root.find('asset');world=root.find('worldbody');compiler=root.find('compiler')
    cache=Path(compiler.get('texturedir','.'))
    for texture in asset.findall('texture'):
        name=texture.get('file')
        if name and not Path(name).is_absolute(): texture.set('file',str((cache/name).resolve()))
    compiler.set('texturedir','.');compiler.set('angle','radian')
    texture_path=ASSETS / (scene.table["picture"]+"_blank.png")
    ET.SubElement(asset,'texture',name='coloring_art',type='2d',file=str(texture_path))
    ET.SubElement(asset,'material',name='coloring_paper',texture='coloring_art',texrepeat='1 1',texuniform='false',reflectance='0',specular='0',shininess='0',rgba='1 1 1 1')
    cx,cy=scene.table['page_xy']
    vertices=[];uv=[]
    for z in (.009,.010):
        for u,v in ((0,0),(1,0),(1,1),(0,1)):
            vertices.append([cx+(.5-u)*PAGE_SIZE,cy+(v-.5)*PAGE_SIZE,z]);uv.append([u,v])
    faces=[[4,6,5],[4,7,6],[0,1,2],[0,2,3],[0,4,5],[0,5,1],[1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]]
    ET.SubElement(asset,'mesh',name='paper_mesh',vertex=fmt(vertices),face=' '.join(map(str,np.asarray(faces).ravel())),texcoord=fmt(uv))
    ET.SubElement(world,'geom',name='paper',type='mesh',mesh='paper_mesh',material='coloring_paper',group='1',contype='0',conaffinity='0')
    solid(world,'board','box',size='.290 .300 .0045',pos='.040 -.060 .0045',rgba='.78 .60 .40 1')
    page=solid(world,'paper_contact','box',size=fmt([PAGE_SIZE/2,PAGE_SIZE/2,.0005]),pos=fmt([cx,cy,.0095]),rgba='0 0 0 0')
    page.set('solref','.004 1')
    for i,dx in enumerate((-.130,.130)):
        solid(world,f'paper_clip_{i}','box',size='.009 .007 .002',pos=fmt([cx+dx,cy-.166,.012]),rgba='.55 .58 .55 1')
    contact=root.find('contact')
    if contact is None: contact=ET.SubElement(root,'contact')
    for i,position in enumerate(slots(scene)):
        holder=ET.SubElement(world,'body',name=f'holder_{i}',pos=fmt(position),quat=qfmt(PARK_R))
        # A50mm-deep open cup leaves12mm radial clearance around the barrel.
        # Its64mm outer width fits the65mm spacing without overlapping cups.
        for z in (.025,):
            solid(holder,f'holder_back_{i}_{z}','box',size='.002 .032 .025',pos=fmt([.030,0,z]),rgba='.84 .78 .65 1')
            solid(holder,f'holder_front_{i}_{z}','box',size='.002 .032 .025',pos=fmt([-.030,0,z]),rgba='.84 .78 .65 1')
            for side in (-1,1):
                solid(holder,f'holder_cheek_{i}_{z}_{side}','box',size='.028 .002 .025',pos=fmt([0,side*.030,z]),rgba='.84 .78 .65 1')
        stop=solid(holder,f'stop_{i}','box',size='.032 .032 .008',pos='0 0 -.008',rgba='.84 .78 .65 1')
        stop.set('solref','.004 1')
        for wall in holder.findall('geom'):wall.set('solref','.004 1')
        marker(world,i,scene.table['slot_shades'][i],position)
        ET.SubElement(contact,'exclude',body1=f'marker_{i}',body2=f'tip_body_{i}')
    # Stock Panda collision and visual meshes; all motors are force limited.
    robot=ET.fromstring(build_robot_model_xml(Scene(seed=scene.seed,table={'size':[.30,.24,.008],'start_marker_visible':False})))
    existing={(a.tag,a.get('name')) for a in asset}
    for item in robot.find('asset'):
        if (item.tag,item.get('name')) not in existing: asset.append(copy.deepcopy(item))
    body=copy.deepcopy(robot.find(".//body[@name='robot0_base']"))
    position=np.fromstring(body.get('pos'),sep=' ');position[2]-=.8;body.set('pos',fmt(position));world.append(body)
    for g in body.iter('geom'):
        if g.get('group','0')=='0':g.set('rgba','0 0 0 0')
        if 'pad_collision' in g.get('name',''):
            g.set('condim','6');g.set('friction','2 .01 .003');g.set('solref','.004 1');g.set('solimp','.98 .999 .0001')
    for site in body.iter('site'):site.set('rgba','0 0 0 0')
    for parent in body.iter():
        for site in list(parent.findall('site')):
            if site.get('name')=='robot0_right_center':
                alias=copy.deepcopy(site);alias.set('name','right_center');parent.append(alias)
    source_contact=robot.find('contact')
    if source_contact is not None:
        contact.extend(copy.deepcopy(item) for item in source_contact if any('robot0_' in s or 'gripper0_' in s for s in item.attrib.values()))
    for tag in ('actuator','equality','tendon','sensor'):
        for element in root.findall(tag):root.remove(element)
    option=root.find('option')
    if option is None:option=ET.SubElement(root,'option')
    option.set('timestep','.002');option.set('integrator','implicitfast');option.set('cone','elliptic');option.set('noslip_iterations','10');option.set('iterations','100');option.set('tolerance','1e-10')
    add_native_panda_actuators(root,tool,joint_names=JOINTS)
    return ET.tostring(root,encoding='unicode')
