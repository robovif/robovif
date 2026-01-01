"""Contact-triggered magic-book state. This module never receives a mission."""
from dataclasses import dataclass
import numpy as np
from .catalog import FILL_SECONDS, artwork, regions, rgb

PAPER_RGB = np.array([253,250,241],dtype=np.uint8)
OUTLINE_RGB = np.array([39,44,49],dtype=np.uint8)

@dataclass(frozen=True)
class Fill:
    shade: str
    previous: str | None
    started: float
    origin: tuple[int,int]

class ColoringState:
    def __init__(self, picture):
        self.picture=picture
        self.fills={}
        self.events=[]
        self._active_contacts=set()

    def observe_contacts(self, contacts, time):
        """Latch new marker/region contacts, including moves across an outline.

        An older pen that stays on the page must not undo a later pen's tap
        merely because the newer pen is lifted away.
        """
        active=set()
        # Simultaneous native-step onsets tie by stable marker ID; sorted
        # pixels also keep duplicate-contact animation origins reproducible.
        for marker,region,shade,pixel in sorted(contacts,key=lambda c:(str(c[0]),c[1] or '',tuple(c[3]))):
            if region is None:continue
            key=(marker,region)
            if key not in self._active_contacts and key not in active:
                self.touch(region,shade,time,pixel)
            active.add(key)
        self._active_contacts=active

    def touch(self, region, shade, time, pixel):
        if region is None:
            return
        if region not in regions(self.picture):
            raise ValueError('unknown region')
        rgb(shade)  # validate identity
        previous=self.fills.get(region)
        # Sustained contact must not restart the animation.
        if previous is not None and previous.shade == shade:
            return
        self.fills[region]=Fill(shade,None if previous is None else previous.shade,float(time),tuple(map(int,pixel)))
        self.events.append(dict(kind='region_fill',region=region,shade=shade,time=float(time),pixel=list(pixel)))

    def snapshot(self):
        return {r:None if r not in self.fills else self.fills[r].shade for r in regions(self.picture)}

    def visual_snapshot(self):
        return dict(self.fills)

    def texture(self, time, fills=None):
        fills=self.fills if fills is None else fills
        labels,lines=artwork(self.picture)
        result=np.empty((*labels.shape,3),dtype=np.uint8);result[:]=PAPER_RGB
        yy,xx=np.ogrid[:labels.shape[0],:labels.shape[1]]
        for name,fill in fills.items():
            mask=labels==regions(self.picture).index(name)+1
            if fill.previous is not None:
                result[mask]=rgb(fill.previous)
            progress=np.clip((time-fill.started)/FILL_SECONDS,0.,1.)
            if progress < 1:
                x,y=fill.origin
                radius=np.sqrt((xx-x)**2+(yy-y)**2)
                maximum=float(radius[mask].max())
                mask=mask & (radius<=maximum*progress)
            result[mask]=rgb(fill.shade)
        result[lines>0]=OUTLINE_RGB
        return result
