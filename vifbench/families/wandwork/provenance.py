"""External physical-model asset bindings, without importing a simulator."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

def asset_bindings(xml):
    root=ET.fromstring(xml);compiler=root.find('compiler')
    result={}
    for node in root.find('asset'):
        filename=node.get('file')
        if not filename:continue
        path=Path(filename)
        if not path.is_absolute():
            attribute='meshdir' if node.tag=='mesh' else 'texturedir'
            path=Path(compiler.get(attribute,'.'))/path
        path=path.resolve()
        result[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    return result
