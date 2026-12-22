"""Runtime and physical-asset identities for measured oracle receipts."""
import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path
import sys


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def panda_runtime():
    package=Path(importlib.util.find_spec('robosuite').origin).parent
    assets=package/'models/assets'
    paths=list((assets/'robots/panda').rglob('*'))+list((assets/'grippers/meshes/panda_gripper').rglob('*'))
    paths+=list((assets/'bases/meshes/rethink_mount').rglob('*'))+list(assets.rglob('*.xml'))
    return dict(python=list(sys.version_info[:2]),
                versions={p:_package_version(p) for p in
                          ('mujoco','robosuite','numpy','scipy','mink','toppra','qpsolvers','quadprog')},
                controller_code={str(p.relative_to(package)):hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(set((package/'controllers').rglob('*.py')) |
                                                 {package/'utils/control_utils.py',package/'utils/transform_utils.py'}) if p.is_file()},
                robot_assets={str(p.relative_to(assets)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(set(paths)) if p.is_file()})
