# Model-scoped MuJoCo box-distance correction

`engine/` contains the Apache-2.0 MuJoCo 3.3.2 box collider and its two internal
declaration headers from commit `1dc5bcb04a51dd1140a2b742353b3446698997f2`.
The only engine-source change is the upstream face-distance correction:

```diff
-    con[i].dist = points[i][2];
+    con[i].dist = 2 * points[i][2];
```

The corrected expression is from MuJoCo 3.4.0 commit
`e55fff5dea6f1d5dd7963ca52eecc41d05ad0922`. The separated positive-gap path and
edge-contact path already report full distances and are unchanged.

Sources: [3.3.2 collider](https://github.com/google-deepmind/mujoco/blob/1dc5bcb04a51dd1140a2b742353b3446698997f2/src/engine/engine_collision_box.c),
[3.4.0 correction](https://github.com/google-deepmind/mujoco/blob/e55fff5dea6f1d5dd7963ca52eecc41d05ad0922/src/engine/engine_collision_box.c),
[upstream release note](https://mujoco.readthedocs.io/en/3.4.0/changelog.html#bug-fixes).

`dispatcher.c` registers live construction models by native address. Only those
models use the corrected collider; every other model calls the exact original
engine function. Model leases retain the model until unregistering it, including
on ordinary garbage collection. The small shared library builds with one C11
GCC process into the user cache, under an interprocess lock. Its receipt
binds the source, engine, headers, compiler, command and binary. No binary is
stored in git and no installed MuJoCo file is changed.

Initialize the provider before starting parallel native simulation threads;
changing MuJoCo's process-wide collision-function table is a startup operation.
Registration after installation uses atomic model slots. A conflicting custom
box collider is rejected. The provider requires Linux and pinned MuJoCo 3.3.2;
GCC with C11 support, its toolchain and the wheel's included public headers are needed
when loading the provider. Compilation occurs once per bound identity.
Qualification must bind the compiled library and rerun from reset; results
from the older native collider cannot be relabeled.
