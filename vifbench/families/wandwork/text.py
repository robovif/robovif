"""Shape descriptions for ordinary language; a separate coordinate channel."""
from .glyphs import GLYPHS
ACTION_WORDS={'A':'approach {} without making a loop',
              'C':'loop around {} once counterclockwise','W':'loop around {} once clockwise',
              'C2':'loop around {} twice counterclockwise','W2':'loop around {} twice clockwise'}

def ordinary_text(route,mission_type='circling'):
    if mission_type=='route':
        choices=', '.join(('pass above ' if a=='U' else 'pass below ')+
                         'the stone whose rune has '+GLYPHS[i]['words'] for i,a in route)
        return ('Take the wand from the round brass holder at the right end to the square ceramic goal at the far left end. '+
                choices+'. Follow those sides through the stones without touching or looping around any stone. '+
                'The exact path shape does not matter. Seat and release the wand in the goal.')
    actions=[ACTION_WORDS[a].format('the stone whose rune has '+GLYPHS[i]['words']) for i,a in route]
    return ('Pick up the wand. In this order, '+', then '.join(actions)+
            '. Finish each named stone before the next. Leave every other stone outside its loops, avoid touching any stone, and return and release the wand in its holder. The path shape and distance from the stones may vary.')

def technical_text(scene,route,mission_type='circling'):
    centers={s['id']:p['xy'] for s,p in scene.parts}
    if mission_type=='route':
        from .route_topo import word
        return (ordinary_text(route,mission_type)+' Board +v is up, +u is right. '+
                'Cuts are vertical rays from every stone toward +v. Reduce adjacent inverse crossings. '+
                f'The required ordered cut word is {word(route,centers)}. '+
                'The whole source-to-goal path counts; a full turn around any stone fails even if later reversed. '+
                'Hover height and path shape do not change the planar topology. '+
                'The closed 34 mm stone collars cannot be touched. Release and rest for half a second.')
    from .circling_eval import expected_sequence
    from .loop_lights import DISK_RADIUS_M
    actions=[ACTION_WORDS[a].format(f'the stone at (u={centers[i][0]:.4f} m, v={centers[i][1]:.4f} m)') for i,a in route]
    return ('Board coordinates: (u,v)=(0,0) is the board centre; +u right and +v up. '+
            ', then '.join(actions)+'. '+
            f'The required turns, in time order, are {expected_sequence(route)}. '+
            'A turn is one full revolution, counterclockwise being positive, of the path around a stone while within '+
            f'{DISK_RADIUS_M*1000:.0f} mm of it; a loop drawn further out does not count. A full turn around an unnamed stone fails. '+
            'Connectors may cross anything and may pass a stone on either side. '+
            'The closed 34 mm stone collars cannot be touched. '+
            'Dock, release, and rest for half a second.')

def multimodal_text(route):
    return ('Loop around these stones in the demonstrated way, in this order: '+
            ', then '.join('the stone whose rune has '+GLYPHS[i]['words'] for i,_ in route)+
            '. Finish each stone before the next. Leave all other stones outside its loops, avoid touching any stone, and return and release the wand in its holder.')
