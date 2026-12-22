// Model-scoped dispatch of the upstream MuJoCo box-distance correction.
// Other models call the exact original engine collider.
#include <stdatomic.h>
#include <stdint.h>
#include <mujoco/mujoco.h>

extern int vif_mjc_BoxBox(const mjModel*, const mjData*, mjContact*, int, int, mjtNum);

enum { MAX_MODELS = 256 };
static _Atomic(uintptr_t) models[MAX_MODELS];
static _Atomic(unsigned int) high_water;
static mjfCollision original;
static atomic_flag registry_lock = ATOMIC_FLAG_INIT;

static void lock_registry(void) {
  while (atomic_flag_test_and_set_explicit(&registry_lock, memory_order_acquire)) {}
}
static void unlock_registry(void) {
  atomic_flag_clear_explicit(&registry_lock, memory_order_release);
}

static int dispatch(const mjModel* m, const mjData* d, mjContact* contacts,
                    int g1, int g2, mjtNum margin) {
  unsigned int count = atomic_load_explicit(&high_water, memory_order_acquire);
  for (unsigned int i = 0; i < count; ++i) {
    if (atomic_load_explicit(&models[i], memory_order_acquire) == (uintptr_t)m) {
      return vif_mjc_BoxBox(m, d, contacts, g1, g2, margin);
    }
  }
  return original(m, d, contacts, g1, g2, margin);
}

int vif_box_install(mjfCollision expected) {
  mjfCollision current = mjCOLLISIONFUNC[mjGEOM_BOX][mjGEOM_BOX];
  if (current == dispatch) return 0;
  if (!expected || current != expected || original) return -1;
  original = current;
  mjCOLLISIONFUNC[mjGEOM_BOX][mjGEOM_BOX] = dispatch;
  return 0;
}

int vif_box_registered(const mjModel* m) {
  if (mjCOLLISIONFUNC[mjGEOM_BOX][mjGEOM_BOX] != dispatch) return 0;
  unsigned int count = atomic_load_explicit(&high_water, memory_order_acquire);
  for (unsigned int i = 0; i < count; ++i) {
    if (atomic_load_explicit(&models[i], memory_order_acquire) == (uintptr_t)m) return 1;
  }
  return 0;
}

int vif_box_installed(void) {
  return original && mjCOLLISIONFUNC[mjGEOM_BOX][mjGEOM_BOX] == dispatch;
}

uintptr_t vif_box_table_address(void) {
  return (uintptr_t)&mjCOLLISIONFUNC[0][0];
}

int vif_box_register(const mjModel* m) {
  if (!m || !original || mjCOLLISIONFUNC[mjGEOM_BOX][mjGEOM_BOX] != dispatch) return -1;
  lock_registry();
  if (vif_box_registered(m)) { unlock_registry(); return -2; }
  for (unsigned int i = 0; i < MAX_MODELS; ++i) {
    uintptr_t empty = 0;
    if (atomic_compare_exchange_strong_explicit(&models[i], &empty, (uintptr_t)m,
                                               memory_order_release, memory_order_relaxed)) {
      unsigned int old = atomic_load_explicit(&high_water, memory_order_relaxed);
      while (old < i + 1 && !atomic_compare_exchange_weak_explicit(
          &high_water, &old, i + 1, memory_order_release, memory_order_relaxed)) {}
      unlock_registry();
      return 0;
    }
  }
  unlock_registry();
  return -3;
}

int vif_box_unregister(const mjModel* m) {
  lock_registry();
  unsigned int count = atomic_load_explicit(&high_water, memory_order_acquire);
  for (unsigned int i = 0; i < count; ++i) {
    uintptr_t expected = (uintptr_t)m;
    if (atomic_compare_exchange_strong_explicit(&models[i], &expected, 0,
                                               memory_order_release, memory_order_relaxed)) {
      unlock_registry();
      return 0;
    }
  }
  unlock_registry();
  return -1;
}
