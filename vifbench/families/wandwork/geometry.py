"""Slate lectern, matte pebbles with bevelled rune inlays, and a free wand."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from vifbench.core.scene import Scene
from vifbench.envs.robot import build_robot_model_xml
from vifbench.envs.native_panda import add_native_panda_actuators
from .path import board_rotation,board_origin,to_world,wand_rotation,HOLDER,BOARD_ANGLE
from .glyphs import GLYPHS,GLYPH_SCALE_M

JOINTS=tuple(f'robot0_joint{i}' for i in range(1,8))
INITIAL_Q=(0.,-.5,-.7,-2.,0.,1.5,.7)
GRIP=.180
FLIP=np.diag([1.,-1.,-1.])
PARK_POSITION=np.array([-.34,.34,1.10])
ROLL=Rotation.from_euler('z',-90.,degrees=True).as_matrix()
ROUTE_GRIP_ROLL=Rotation.from_euler('z',-90.,degrees=True).as_matrix()
from .holders import holder_rotations
WAND_R=holder_rotations('circling')[0]
GRASP_R=WAND_R@ROLL@FLIP
PARK_R=GRASP_R.copy()
DOCK=to_world([*HOLDER,.022])
STAR_COUNT=192

def grip_roll(mission_type):
    """Keep the route wrist beside the upper stone in the fixed camera."""
    return ROUTE_GRIP_ROLL if mission_type=='route' else ROLL

def fmt(a):return ' '.join(f'{x:.9g}' for x in np.asarray(a).ravel())
def quat(r):
    q=Rotation.from_matrix(r).as_quat()
    return fmt([q[3],*q[:3]])

def geom(parent,name,kind,**kwargs):
    options=dict(group='1',contype='1',conaffinity='1',friction='1.2 .005 .0001',solref='.004 1')
    options.update(kwargs)
    return ET.SubElement(parent,'geom',name=name,type=kind,**options)

def visual(parent,name,kind,**kwargs):
    g=geom(parent,name,kind,**kwargs);g.set('contype','0');g.set('conaffinity','0')
    return g

def mesh(asset,name,vertices,faces=None):
    options={'name':name,'vertex':fmt(vertices)}
    if faces is not None:options['face']=' '.join(str(int(i)) for i in np.asarray(faces).ravel())
    return ET.SubElement(asset,'mesh',**options)

def pebble(asset):
    vertices=[];n=48
    for radius,z in ((.94,.002),(1.,.006),(.94,.011),(.79,.016)):
        for j,a in enumerate(np.linspace(0,2*np.pi,n,endpoint=False)):
            rough=1+.025*np.sin(3*a+.5)+.016*np.sin(7*a)
            vertices.append([.032*radius*rough*np.cos(a),.029*radius*rough*np.sin(a),z])
    vertices.extend([[0,0,.016],[0,0,.002]])
    faces=[]
    for ring in range(3):
        for j in range(n):
            k=(j+1)%n;a=ring*n+j;b=ring*n+k
            faces.extend([[a,b,b+n],[a,b+n,a+n]])
    for j in range(n):
        faces.extend([[3*n+j,3*n+(j+1)%n,4*n],[j,4*n+1,(j+1)%n]])
    mesh(asset,'wandwork_pebble',vertices,faces)

def stroke_mesh(asset,body,name,a,b,width,z,material):
    a=np.asarray(a,float)*GLYPH_SCALE_M;b=np.asarray(b,float)*GLYPH_SCALE_M
    d=b-a;length=float(np.linalg.norm(d));normal=np.array([-d[1],d[0]])/length
    # The dark shoulder is broader than its inset centre. Faceted diamond
    # terminals and small transverse feet repeat across the whole alphabet.
    points=np.array([a-normal*width,a+normal*width,b+normal*width,b-normal*width])
    vertices=np.c_[points,np.full(4,z)]
    vertices=np.vstack([vertices,vertices-[0,0,.00025]])
    faces=[[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],[1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]]
    mesh(asset,name,vertices,faces)
    visual(body,name,'mesh',mesh=name,material=material)

def rune(asset,stage,identity,position):
    body=ET.SubElement(stage,'body',name=f'stone_{identity}',pos=fmt([*position,.002]))
    geom(body,f'{identity}_stone','mesh',mesh='wandwork_pebble',material='wandwork_stone')
    ET.SubElement(asset,'material',name=f'{identity}_inlay',rgba='.10 .125 .115 1',
                  emission='0',specular='.02',shininess='.05')
    for j,stroke in enumerate(GLYPHS[identity]['strokes']):
        for k,(a,b) in enumerate(zip(stroke,stroke[1:])):
            name=f'{identity}_glyph_{j}_{k}'
            stroke_mesh(asset,body,name+'_cut',a,b,.00255,.01620,'wandwork_cut')
            stroke_mesh(asset,body,name,a,b,.00165,.01630,f'{identity}_inlay')
        # Consistent tiny chisel feet. They remain subordinate to the main
        # silhouette rather than becoming identity marks of their own.
        for k,p in enumerate((stroke[0],stroke[-1])):
            p=np.asarray(p);a=p+[-.10,-.035];b=p+[.10,.035]
            stroke_mesh(asset,body,f'{identity}_serif_{j}_{k}',a,b,.00125,.01632,f'{identity}_inlay')

def build_xml(scene,tool):
    empty=Scene(seed=scene.seed,parts=[],table=scene.table,camera=scene.camera)
    root=ET.fromstring(build_robot_model_xml(empty,camera_name='scene_camera',camera_dict=scene.camera))
    root.find('compiler').set('inertiagrouprange','0 1')
    world=root.find('worldbody');asset=root.find('asset')
    # The generic scene builder includes cursor-only mocap decorations. Native
    # execution owns its physical wand and has no mocap bodies or attachments.
    for parent in root.iter():
        for child in list(parent.findall('body')):
            if child.get('mocap')=='true':parent.remove(child)
    from .room import separate_visible_art
    separate_visible_art(root)
    ET.SubElement(asset,'texture',name='wandwork_grain',type='cube',builtin='flat',
                  rgb1='.46 .47 .43',mark='random',markrgb='.37 .38 .35',random='.07',width='256',height='256')
    ET.SubElement(asset,'material',name='wandwork_stone',texture='wandwork_grain',texuniform='true',
                  specular='.025',shininess='.04',reflectance='0',rgba='.77 .77 .74 1')
    ET.SubElement(asset,'material',name='wandwork_cut',rgba='.24 .26 .23 1',specular='0',shininess='0')
    ET.SubElement(asset,'material',name='wandwork_star',rgba='.95 .79 .40 0',emission='.8',specular='0')
    ET.SubElement(asset,'material',name='wandwork_crystal',rgba='.27 .40 .41 1',emission='0',specular='.45',shininess='.6')
    pebble(asset)
    stage=ET.SubElement(world,'body',name='wandwork_board',pos=fmt(board_origin()),quat=quat(board_rotation()))
    geom(stage,'board_frame','box',size='.250 .182 .009',pos='0 0 -.009',rgba='.29 .22 .15 1')
    geom(stage,'board_slate','box',size='.241 .174 .002',pos='0 0 .002',rgba='.18 .225 .22 1')
    geom(world,'board_foot','box',size='.255 .145 .009',pos='.010 .080 .809',rgba='.31 .23 .16 1')
    for side in (-1,1):
        a=np.array([.010-side*.196,-.04,.825]);b=to_world([side*.196,.105,-.024])
        geom(world,f'board_support_{side}','capsule',size='.007',fromto=fmt([a,b]),rgba='.31 .23 .16 1')
    for spec,pose in scene.parts:rune(asset,stage,spec['id'],pose['xy'])
    vertices=[]
    for z,r in ((.013,.016),(.025,.021),(.042,0)):
        vertices.extend([[r*np.cos(a),r*np.sin(a),z] for a in np.linspace(0,2*np.pi,6,endpoint=False)])
    mesh(asset,'wandwork_crystal_mesh',vertices)
    # On circling the crystal is only an indicator, at the top edge between
    # two top slots and on the side away from the arm.
    route_goal=scene.table.get('mission_type')=='route'
    goal_stage=ET.SubElement(stage,'body',name='route_goal' if route_goal else 'circling_goal',
                             pos='-.195 -.045 0' if route_goal else '-.0825 .158 0')
    geom(goal_stage,'crystal_base','cylinder',size='.024 .004',pos='0 0 .008',rgba='.43 .34 .20 1')
    geom(goal_stage,'crystal','mesh',mesh='wandwork_crystal_mesh',material='wandwork_crystal')
    # Route fixtures occupy opposite ends of the board. Their shapes differ.
    from .holders import holder_points,dock_positions,holder_rotations,GUIDE_HEIGHT_M,GUIDE_BORE_RADIUS_M,MOUTH_HEIGHT_M
    route_mode=scene.table.get('mission_type')=='route'
    source,destination=holder_points('route' if route_mode else 'circling')
    start_dock,end_dock=dock_positions('route' if route_mode else 'circling')
    start_rotation,end_rotation=holder_rotations('route' if route_mode else 'circling')
    points=[('start',source,start_dock,start_rotation,False),('end',destination,end_dock,end_rotation,True)] if route_mode else [('',source,start_dock,start_rotation,False)]
    ET.SubElement(asset,'material',name='wandwork_holder_brass',rgba='.49 .39 .24 1',specular='.45',shininess='.45')
    ET.SubElement(asset,'material',name='wandwork_holder_ceramic',rgba='.28 .31 .30 1',specular='.03',shininess='.08')
    for label,point,dock,rotation,ceramic in points:
        suffix=(label+'_') if label else ''
        socket=ET.SubElement(world,'body',name='wand_socket'+('_'+label if label else ''),pos=fmt(dock),quat=quat(rotation))
        rgba='.28 .31 .30 1' if ceramic else '.49 .39 .24 1'
        # Round brushed brass versus square matte ceramic is legible without
        # colour. The raised side bracket physically supports each fixture.
        geom(stage,'holder_'+suffix+'bracket','box',size='.014 .026 .006',pos=fmt([point[0]+.012*np.sign(point[0]),point[1],.002]),rgba='.30 .25 .19 1')
        geom(socket,'holder_'+suffix+'stem','box' if ceramic else 'cylinder',
             size='.009 .009 .008' if ceramic else '.009 .008',pos='0 0 -.014',rgba=rgba)
        geom(socket,'holder_'+suffix+'floor','box' if ceramic else 'cylinder',
             size='.018 .018 .001' if ceramic else '.018 .001',pos='0 0 -.008',rgba=rgba,condim='4',
             material='wandwork_holder_ceramic' if ceramic else 'wandwork_holder_brass')
        if ceramic:
            for j,angle in enumerate((0,np.pi/2,np.pi,3*np.pi/2)):
                visual(socket,'holder_'+suffix+f'ceramic_rim_{j}','box',size='.002 .0235 .022',
                       pos=fmt([.0215*np.cos(angle),.0215*np.sin(angle),.017]),
                       quat=quat(Rotation.from_euler('z',angle).as_matrix()),rgba=rgba,material='wandwork_holder_ceramic')
        # A physical flared mouth guides the tip into the seat. The lower
        # opening retains clearance for the 5 mm tip; the wide upper opening
        # accepts tracking error without a long contact-limited insertion.
        for j,angle in enumerate(np.linspace(0,2*np.pi,8,endpoint=False)):
            angles=angle+np.array([-1.,1.])*np.pi/8
            vertices=[]
            profile=((-.005,.006),(GUIDE_HEIGHT_M,GUIDE_BORE_RADIUS_M),(MOUTH_HEIGHT_M,.017))
            for z,inner in profile:
                for radius in (inner,inner+.003):
                    # Route radii specify the distance to each flat bore
                    # face, rather than the circumradius of its octagon.
                    radius/=np.cos(np.pi/8)
                    vertices.extend([[radius*np.cos(a),radius*np.sin(a),z] for a in angles])
            name='holder_'+suffix+f'wall_{j}'
            mesh(asset,name+'_mesh',vertices)
            # Torsional friction stops the seated wand creeping round its own axis,
            # which restarted the rest clock over a second after release.
            geom(socket,name,'mesh',mesh=name+'_mesh',rgba=rgba,condim='4')
        # Both mission types use the low chamfered bore. The former tall
        # circling shaft ring intersected valid casts. The lower, narrower
        # bore supports the shaft in real contact after release.
    initial_dock=start_dock.copy();initial_rotation=start_rotation.copy()
    wand=ET.SubElement(world,'body',name='wand',pos=fmt(initial_dock),quat=quat(initial_rotation))
    ET.SubElement(wand,'joint',name='wand_free',type='free',damping='.00005')
    geom(wand,'wand_tip','sphere',size='.005',rgba='.82 .77 .57 1',mass='.0015')
    geom(wand,'wand_shaft','capsule',size='.005',fromto='0 0 .008 0 0 .185',rgba='.24 .16 .105 1',mass='.025')
    geom(wand,'wand_grip','box',size='.010 .012 .014',pos=fmt([0,0,GRIP]),rgba='.16 .125 .09 1',mass='.012',
         friction='1.2 .005 .0001',condim='3',solimp='.995 .9999 .0001')
    for j,z in enumerate((.162,.192)):
        visual(wand,f'wand_band_{j}','cylinder',size='.0075 .0015',pos=fmt([0,0,z]),rgba='.55 .43 .23 1')
    ET.SubElement(wand,'site',name='wand_tip_site',pos='0 0 0',size='.001',rgba='0 0 0 0')
    # All star vertices lie on the board's surface. Their poses are populated
    # from the projected physics trajectory in rendering scratch data only.
    vertices=[[0,0,0]]+[[r*np.cos(a),r*np.sin(a),0] for a,r in zip(np.arange(8)*np.pi/4,[.0042,.0012]*4)]
    vertices.extend(np.asarray(vertices)-[0,0,.0001])
    faces=[]
    for j in range(8):
        k=(j+1)%8
        faces.extend([[0,j+1,k+1],[9,k+10,j+10],[j+1,j+10,k+10],[j+1,k+10,k+1]])
    mesh(asset,'wandwork_star_mesh',vertices,faces)
    for j in range(STAR_COUNT):
        visual(stage,f'star_{j}','mesh',mesh='wandwork_star_mesh',pos='0 0 .0043',material='wandwork_star',rgba='.95 .79 .40 0',group='2')
    for g in root.iter('geom'):
        if 'pad_collision' in g.get('name',''):
            g.set('condim','6');g.set('friction','2 .01 .003');g.set('solref','.004 1');g.set('solimp','.995 .9999 .0001')
        if g.get('group','0')=='0':g.set('rgba','0 0 0 0')
    for site in root.iter('site'):site.set('rgba','0 0 0 0')
    for parent in root.iter():
        for site in list(parent.findall('site')):
            if site.get('name')=='robot0_right_center':
                import copy
                alias=copy.deepcopy(site);alias.set('name','right_center');parent.append(alias)
    for tag in ('actuator','equality','tendon','sensor'):
        for node in root.findall(tag):root.remove(node)
    option=root.find('option')
    option.set('timestep','.002');option.set('integrator','implicitfast');option.set('cone','elliptic')
    option.set('noslip_iterations','10');option.set('iterations','100');option.set('tolerance','1e-10')
    add_native_panda_actuators(root,tool,joint_names=JOINTS)
    return ET.tostring(root,encoding='unicode')
