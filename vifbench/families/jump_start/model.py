"""Approved spring-jaw clamp hardware, driven only by the shared native plant."""
import xml.etree.ElementTree as ET
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from vifbench.envs.robot import build_robot_model_xml
from vifbench.envs.native_panda import FingerTool, add_native_panda_actuators
from . import cables as old
from .layout import Z, BODY_COLOURS
JOINT_NAMES=tuple(f'robot0_joint{i}' for i in range(1,8))
# Handle contact wins over the finger pad's softer default, so the firm squeeze stays
# within the 1 mm cap. Torsional friction: with one contact per finger, the clamp
# otherwise swings about the line between them, up to 9.5 degrees while carried.
RUBBER=dict(priority='2',solref='.004 1',condim='4')


def tool():
    return FingerTool(joint_names=tuple(f'gripper0_right_finger_joint{i}' for i in (1,2)),
        contact_prefixes=('gripper0_right_finger1_','gripper0_right_finger2_'),
        # FingerTool's default servo. Its closed goal lies past the jaw stop,
        # because a position servo only presses as hard as something resists it:
        # the spring alone resists with 1 to 2 N, against the clamp's 2 N weight.
        open_positions=(.04,-.04), closed_positions=(.012,-.012))


def clamp_visual_details(root,solids):
    """Backing and spring wire on the same rigid bodies as the contact pads.

    These small details have no collision or inertial contribution. The pads,
    jaw spines, pivots and handles remain the physical contact geometry.
    """
    solids[:]=[s for s in solids if '_coil' not in s]
    for i in range(4):
        clamp=root.find(f".//body[@name='clamp{i}']")
        for child in list(clamp):
            if child.tag=='geom' and child.get('name','').startswith(f'clamp{i}_coil'):
                clamp.remove(child)
        theta=np.linspace(0,4*np.pi,49)
        wire=np.c_[.006*np.cos(theta),np.linspace(-.008,.008,len(theta)),.042+.006*np.sin(theta)]
        for j,(a,b) in enumerate(zip(wire[:-1],wire[1:])):
            name=f'clamp{i}_coil{j}'
            old.geom(clamp,name,'capsule',[0,0,0],[.00065,.001],'metal',fromto=old.f([*a,*b]),
                     contype='0',conaffinity='0',group='1');solids.append(name)
        for s in (-1,1):
            lever=root.find(f".//body[@name='lever{i}_{s}']")
            for k in range(3):
                for yy in (-.004,.004):
                    name=f'clamp{i}_{s}_tooth{k}_{yy}_backing'
                    if lever.find(f"geom[@name='{name}']") is not None:continue
                    zz=-.037+k*.005;xx=s*(.00725+.045*(zz+.032))
                    old.geom(lever,name,'capsule',[0,0,0],[.0008,.001],'copper',
                        fromto=old.f([xx,yy,zz,s*.013,yy,zz]),contype='0',conaffinity='0',group='1')
                    solids.append(name)


def drop_wall_art(root):
    """Omit wall art: the fallback frame overlaps the room's little painting, and a library
    canvas hangs across the top edge of this camera, where it reads as a smeared band."""
    asset=root.find('asset')
    prefixes={node.get('name').rsplit('_mesh_',1)[0] for node in asset.findall('mesh')
              if '/backdrop_props/wall_art/' in node.get('file','')}
    for parent in root.iter():
        for child in list(parent):
            name=child.get('name','') or ''
            if child.tag=='geom' and 'wall_art' in name and 'prop_' in name:
                parent.remove(child)
            elif child.tag in ('geom','mesh','texture','material') and name.startswith(tuple(prefixes) or ('\0',)):
                parent.remove(child)


def close_west_wall(root):
    """The shared room has no west wall, and this camera sees sky past the south wall's end.
    Mirror the east wall and its trim; visual only, and local to this family."""
    world=root.find('worldbody')
    for geom in list(world.findall('geom')):
        name=geom.get('name','') or ''
        if name.endswith('_room_east_wall') or name.endswith(('_baseboard_east','_wainscot_east')):
            pos=np.fromstring(geom.get('pos'),sep=' ')*[-1,1,1]
            ET.SubElement(world,'geom',{**geom.attrib,'name':name.replace('east','west'),'pos':old.f(pos)})


def scene_xml(scene):
    c=scene.table["jump_start"]
    root=ET.fromstring(build_robot_model_xml(replace(scene, parts=[]),camera_dict=scene.camera,
        robot_model_hook=lambda robot:robot.set_base_xpos(np.array([-.46,0,0]))))
    for parent in root.iter():
        for child in list(parent):
            if child.tag == 'body' and child.get('mocap') == 'true':
                parent.remove(child)
    root.find('option').set('timestep','.002')
    # Suppress regularized friction creep while retaining compliant normal
    # contact and the unchanged penetration guard. No NoSlip postprocessor.
    root.find('option').set('impratio','100000')
    root.find('option').set('iterations','200')
    root.find('option').set('tolerance','1e-12')
    # At the default 1e-6, the native convex test reports up to 33 mm when the saddle's
    # flat face sits within microns of the post top (283 of 40,000 such poses; 0 at 1e-9).
    root.find('option').set('ccd_tolerance','1e-9')
    root.find('visual/global').set('offwidth','2560')
    root.find('visual/global').set('offheight','2048')
    # Retain the approved view direction and widen framing for the raised wrist.
    cam=root.find(".//camera[@name='scene_camera']")
    cam.set('fovy','57')
    quat=np.fromstring(cam.get('quat'),sep=' ')
    axes=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
    cam.set('pos',old.f(np.fromstring(cam.get('pos'),sep=' ')+.095*axes[:,1]+.08*axes[:,2]))
    world=root.find('worldbody');solids=[]
    drop_wall_art(root)
    close_west_wall(root)
    def add(parent,name,kind,pos,size,col='metal',**kw):
        attrs=dict(contype='1',conaffinity='1',group='1',friction='1.5 .01 .001',
                   solref='.006 1',solimp='.95 .99 .001')
        attrs.update(kw)
        g=old.geom(parent,name,kind,pos,size,col,**attrs);solids.append(name)
        return g
    for identity,x in enumerate(c['slots']):
        car=ET.SubElement(world,'body',name=f'car{identity}',pos=old.f([x,0,Z]))
        col=BODY_COLOURS[c['colours'][identity]]
        # A small engine-bay teaching model with a visible coloured front
        # body, grille, wheels and raised hood. All batteries are identical.
        add(car,f'car{identity}_pan','box',[0,-.030,.005],[.057,.100,.005],col)
        for s in (-1,1):
            add(car,f'car{identity}_fender{s}','box',[s*.052,-.035,.019],[.005,.087,.014],col)
            add(car,f'car{identity}_wheel{s}','cylinder',[s*.058,-.075,.018],[.018,.006],'black',quat=old.f([.7071,0,.7071,0]))
            add(car,f'car{identity}_headlamp{s}','box',[s*.038,.067,.017],[.009,.002,.006],'cream')
        add(car,f'car{identity}_grille','box',[0,.068,.013],[.021,.002,.006],'black')
        # Hood is behind the posts, leaving all vertical approaches clear.
        add(car,f'car{identity}_hood','box',[0,-.118,.040],[.052,.003,.025],col,
            quat=old.f([.9914,.1305,0,0]))
        add(car,f'car{identity}_battery','box',[0,-.037,.027],[.033,.055,.021],'case')
        add(car,f'car{identity}_lid','box',[0,-.037,.051],[.035,.057,.003],'lid')
        for kind,yy in [('plus',.003),('minus',-.077)]:
            # Priority gives this contact the lower friction, so the jaws centre the
            # clamp and its weight rests on the saddle rather than on jaw friction.
            # Overdamped so a released clamp lands on the post top without bouncing off.
            add(car,f'car{identity}_{kind}_post','cylinder',[0,yy,.069],[.008,.015],'metal',
                friction='.2 .01 .001',priority='1',solref='.006 2')
            add(car,f'car{identity}_{kind}_mark_h','box',[.022,yy,.0545],[.006,.001,.0004],'cream')
            if kind=='plus':
                add(car,f'car{identity}_{kind}_mark_v','box',[.022,yy,.0545],[.001,.006,.0004],'cream')
    for i,p in enumerate(np.asarray(c['park'])):
        add(world,f'rack{i}_floor','box',[p[0],p[1],Z+.004],[.027,.016,.004],'lid')
        add(world,f'rack{i}_peg','cylinder',[p[0],p[1],Z+.022],[.0065,.014],'lid')
        for s in (-1,1):
            add(world,f'rack{i}_wall{s}','box',[p[0],p[1]+s*.015,Z+.014],[.027,.001,.008],'lid')
        clamp=ET.SubElement(world,'body',name=f'clamp{i}',pos=old.f(p))
        yaw=c['clamp_yaw'][i]+(np.pi if i>=2 else 0.)
        clamp.set('quat',old.f([np.cos(yaw/2),0,0,np.sin(yaw/2)]))
        ET.SubElement(clamp,'freejoint',name=f'free{i}')
        ET.SubElement(clamp,'inertial',pos='0 0 .042',mass='.020',diaginertia='.000004 .000004 .000004')
        add(clamp,f'clamp{i}_pivot','cylinder',[0,0,.042],[.005,.012],'metal',
            quat=old.f([.7071,.7071,0,0]),mass='.018')
        # Bridge resting flat on the post top. It carries the clamp's weight, so the
        # released clamp cannot pivot about the line through its two jaw contacts.
        add(clamp,f'clamp{i}_saddle','box',[0,0,.0303],[.008,.010,.0015],'metal',mass='.002')
        # Visible spring coil around the pin; it is cosmetic. The hinges
        # have real spring torque, with a small preload beyond jaw contact.
        for j in range(9):
            theta=2*np.pi*j/8
            add(clamp,f'clamp{i}_coil{j}','sphere',[.006*np.cos(theta),-.008+j*.002,.042+.006*np.sin(theta)],
                [.0012],'metal',contype='0',conaffinity='0',mass='.0001')
        for s in (-1,1):
            lever=ET.SubElement(clamp,'body',name=f'lever{i}_{s}',pos='0 0 .042')
            ET.SubElement(lever,'inertial',pos=old.f([s*.015,0,.008]),mass='.035',diaginertia='.00003 .00003 .000006')
            ET.SubElement(lever,'joint',name=f'jaw{i}_{s}',axis='0 1 0',limited='true',
                range=old.f(sorted([-s*.32,s*.06])),stiffness='.38',springref=str(s*.045),damping='.10',armature='.00002',
                solreflimit='.004 1')
            add(lever,f'clamp{i}_{s}_jaw','box',[s*.013,0,-.032],[.003,.010,.010],'copper',mass='.012')
            # Concave rows of teeth meet the cylinder at +/-y. A flat jaw
            # touched only the centreline and let the released clamp roll
            # around that line. These separated contacts resist that motion.
            for k in range(3):
                for yy in (-.004,.004):
                    zz=-.037+k*.005
                    # Taper cancels the lever's small seated angle, so
                    # several vertical rows share the load on a straight
                    # post instead of balancing on the top row alone.
                    xx=s*(.00725+.045*(zz+.032))
                    add(lever,f'clamp{i}_{s}_tooth{k}_{yy}','sphere',[xx,yy,zz],
                        [.0015],'copper',mass='.0003')
            add(lever,f'clamp{i}_{s}_handle','box',[s*.020,0,.033],[.006,.010,.022],
                'red' if i<2 else 'black',mass='.018',**RUBBER)
            # Raised rubber grip ribs form a nearly flat squeeze surface
            # around the working angle, instead of a single sloping corner.
            for zz in (.035,.045):
                xx=s*(.026+.20*(zz-.035))
                add(lever,f'clamp{i}_{s}_handle_rib{zz}','capsule',[0,0,0],[.0015,.01],
                    'red' if i<2 else 'black',fromto=old.f([xx,-.006,zz,xx,.006,zz]),mass='.0005',**RUBBER)
            for part,start,end in [('lower',[s*.011,0,-.022],[s*.014,0,-.008]),
                ('pivot',[s*.014,0,-.008],[s*.003,0,0]),
                ('upper',[s*.003,0,0],[s*.020,0,.020])]:
                add(lever,f'clamp{i}_{s}_{part}_web','capsule',[0,0,0],[.003,.01],
                    'copper',fromto=old.f([*start,*end]),mass='.003')
        add(clamp.find(f"body[@name='lever{i}_-1']"),f'clamp{i}_strain','capsule',[-.020,.016,.019],
            [old.R+.0007,.006],'red' if i<2 else 'black',quat=old.f([.7071,.7071,0,0]),mass='.001')
    # Avoid intended construction contacts between the two levers and pivot.
    contact=root.find('contact')
    if contact is None:contact=ET.SubElement(root,'contact')
    for i in range(4):
        ET.SubElement(contact,'exclude',body1=f'lever{i}_-1',body2=f'lever{i}_1')
    for k in range(2):
        for j in range(old.N-1):
            old.geom(world,f'cable{k}_{j}','capsule',[0,0,Z+.01],[old.R,.004],
                'red' if k==0 else 'black',group='1',contype='0',conaffinity='0')
    for site in root.iter('site'):site.set('rgba','0 0 0 0')
    act=root.find('actuator')
    if act is not None:root.remove(act)
    equality=root.find('equality')
    if equality is not None:root.remove(equality)
    for item in root.iter('body'):item.attrib.pop('gravcomp',None)
    add_native_panda_actuators(root, tool(), joint_names=JOINT_NAMES)
    clamp_visual_details(root,solids)
    return ET.tostring(root,encoding='unicode'),solids
