"""Ordinary best-effort colour words plus a separate precise shade version."""
from .catalog import touch_point,SHADES

NAMES={'wall':'house walls','roof':'roof','door':'door','window':'round window','tree':'tree','sun':'sun',
       'curtain_left':'left curtain','curtain_right':'right curtain','cushion':'cushion','body':"cat’s body",'head':"cat’s head",'moon':'moon',
       'hull':'boat’s hull','sail_left':'left sail','sail_right':'right sail','cloud':'cloud','water':'water',
       'pot':'teapot body','lid':'teapot lid','spout':'spout','cup':'cup','leaf':'leaf','knob':'lid knob',
       'pot_left':'left flowerpot','pot_right':'right flowerpot','flower_left':'left flower','flower_right':'right flower',
       'leaf_left':'left leaf','leaf_right':'right leaf','panel_left':'left balloon panel','panel_center':'middle balloon panel',
       'panel_right':'right balloon panel','basket':'basket','cloud_left':'left cloud','cloud_right':'right cloud',
       'tower_top':'upper tower','tower_bottom':'lower tower','lamp':'lighthouse light room','island':'island'}
COLOR_WORDS={
 'blues':('dark blue','blue','light blue','pale blue','dark teal blue','teal blue','light teal blue','pale teal blue'),
 'greens':('dark green','green','light green','pale green','dark muted green','muted green','light muted green','pale muted green'),
 'reds_pinks':('dark red','red','pink','pale pink','dark dusty red','dusty red','dusty pink','pale dusty pink'),
 'yellows_oranges':('dark orange','orange','light orange','pale orange','dark yellow','ochre yellow','yellow','pale yellow'),
 'purples':('dark purple','purple','light purple','pale purple','dark mauve','mauve','light mauve','pale mauve'),
 'browns_greys':('dark brown','brown','light brown','pale beige','dark grey','grey','light grey','pale grey')}

def colour_words(shade):
    family,index=shade.rsplit('_',1)
    return COLOR_WORDS[family][int(index)]

def ordinary_text(assignments):
    return 'Colour '+', '.join(f'the {NAMES[r]} {colour_words(s)}' for r,s in sorted(assignments.items()))+'. Leave the other regions blank and put down all the markers off the page.'

def technical_text(scene,assignments):
    values=[]
    for region,shade in sorted(assignments.items()):
        xyz=touch_point(scene,region)
        values.append(f'the {NAMES[region]}: {colour_words(shade)} (sRGB {SHADES[shade]}; touch near world x={xyz[0]:.4f}, y={xyz[1]:.4f} m)')
    return '; '.join(values)+'. All other regions blank; all markers released off the page.'
