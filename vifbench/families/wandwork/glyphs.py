"""Eight carved sigils, drawn in a common upright, bevelled stroke language.

Private IDs are bookkeeping. No ID, conventional letter, numeral or identity
colour is rendered. All glyphs use the same proportions and finish. These are
invented sigils rather than transcriptions of a historical writing system.
"""

GLYPH_SCALE_M = .019
GLYPH_RADIUS_M = .0023
GLYPHS = {
    'r0': dict(words='a lozenge on a long stem with two spreading roots', strokes=[
        [(0,.88),(.54,.35),(0,-.18),(-.54,.35),(0,.88)],
        [(0,-.18),(0,-.63)], [(-.54,-.88),(0,-.63),(.54,-.88)]]),
    'r1': dict(words='two stacked upward chevrons above a small diamond', strokes=[
        [(-.77,.38),(0,.90),(.77,.38)], [(-.77,-.05),(0,.47),(.77,-.05)],
        [(0,-.23),(.35,-.55),(0,-.88),(-.35,-.55),(0,-.23)]]),
    'r2': dict(words='an open crown with a central downward spear', strokes=[
        [(-.78,.84),(-.58,.03),(0,.42),(.58,.03),(.78,.84)],
        [(0,.42),(0,-.90)], [(-.33,-.53),(0,-.90),(.33,-.53)]]),
    'r3': dict(words='a central diamond between two outward facing hooks', strokes=[
        [(0,.47),(.45,0),(0,-.47),(-.45,0),(0,.47)],
        [(-.30,.84),(-.82,.61),(-.82,-.61),(-.30,-.84)],
        [(.30,.84),(.82,.61),(.82,-.61),(.30,-.84)]]),
    'r4': dict(words='a forked staff above a wide angular bowl', strokes=[
        [(-.62,.90),(0,.40),(.62,.90)], [(0,.40),(0,-.62)],
        [(-.80,-.35),(-.45,-.86),(.45,-.86),(.80,-.35)],
        [(-.26,-.10),(.26,-.10)]]),
    'r5': dict(words='a wide angular eye above a forked pedestal', strokes=[
        [(-.85,.32),(0,.87),(.85,.32),(0,-.22),(-.85,.32)],
        [(0,.65),(0,.04)], [(0,-.22),(0,-.60)],
        [(-.58,-.89),(0,-.60),(.58,-.89)]]),
    'r6': dict(words='a double lozenge with short outward rays', strokes=[
        [(-.76,0),(0,.89),(.76,0),(0,-.89),(-.76,0)],
        [(-.36,0),(0,.43),(.36,0),(0,-.43),(-.36,0)],
        [(-.76,0),(-1,0)], [(.76,0),(1,0)]]),
    'r7': dict(words='three descending spearheads joined by a low arch', strokes=[
        [(-.64,.78),(-.64,-.23)], [(-.91,.10),(-.64,-.23),(-.37,.10)],
        [(0,.92),(0,-.49)], [(-.27,-.16),(0,-.49),(.27,-.16)],
        [(.64,.78),(.64,-.23)], [(.37,.10),(.64,-.23),(.91,.10)],
        [(-.64,-.58),(0,-.89),(.64,-.58)]]),
}
