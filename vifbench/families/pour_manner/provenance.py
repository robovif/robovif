"""Snapshot external model assets before MuJoCo consumes their bytes."""
from __future__ import annotations
import hashlib,os,tempfile,fcntl
from contextlib import contextmanager
from pathlib import Path
import xml.etree.ElementTree as ET


def freeze_assets(xml):
    root=ET.fromstring(xml)
    compiler=root.find('compiler')
    depot=Path(os.environ.get('VIF_POUR_ASSET_DEPOT',str(Path(tempfile.gettempdir())/'vif-pour-assets')))
    depot.mkdir(parents=True,exist_ok=True)
    bindings={}
    for element in root.iter():
        filename=element.get('file')
        if not filename:continue
        original=Path(filename)
        if not original.is_absolute():
            prefix=(compiler.get('texturedir','') if element.tag=='texture' else compiler.get('meshdir','')) if compiler is not None else ''
            original=Path(prefix)/original
        payload=original.read_bytes();digest=hashlib.sha256(payload).hexdigest()
        target=depot/(digest+original.suffix)
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=depot,prefix='.part-',delete=False) as handle:
                handle.write(payload);temporary=Path(handle.name)
            os.replace(temporary,target)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('content-addressed pouring asset changed')
        element.set('file',str(target))
        bindings[str(target)]=dict(sha256=digest,size=len(payload),original=str(original.resolve()))
    return ET.tostring(root,encoding='unicode'),bindings


def verify_assets(bindings):
    return all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==row['sha256']
               for path,row in bindings.items())


@contextmanager
def model_asset_lock(scene_uid):
    directory=Path(tempfile.gettempdir())/'vif-pour-model-locks'
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/(str(scene_uid)+'.lock')).open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)
