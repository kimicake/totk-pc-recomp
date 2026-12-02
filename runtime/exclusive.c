// The reservation version records successful exclusive stores, including stores that restore the loaded value.
// Compare-and-swap on guest memory also catches ordinary writes that changed the value. Ordinary writes that
// restore the value are outside the version tracking.
#include "cpu.h"

// A slot covers a 16-byte granule, so overlapping exclusive accesses of different sizes share a version.
// Hash collisions can make a store fail spuriously. Each slot's low bit marks a store in progress.
enum { SLOT_BITS = 12, SLOT_COUNT = 1 << SLOT_BITS };
static uint64_t slots[SLOT_COUNT];

static uint64_t *slot_for(uint64_t addr) {
    uint64_t granule = addr >> 4;
    return &slots[(granule ^ (granule >> SLOT_BITS) ^ (granule >> (2 * SLOT_BITS))) & (SLOT_COUNT - 1)];
}

static void reserve(Cpu *c, uint64_t addr) {
    c->excl_addr = addr;
    // Sample the version before reading memory. A concurrent store then either holds this slot or advances it.
    c->excl_version = __atomic_load_n(slot_for(addr), __ATOMIC_ACQUIRE);
}

// Keep the claim and release in runtime code, outside the lifted address range that kernel.c can preempt.
static uint64_t *claim(Cpu *c, uint64_t addr) {
    if (c->excl_addr != addr) return NULL;
    c->excl_addr = ~0ull;
    uint64_t version = c->excl_version;
    if (version & 1) return NULL;
    uint64_t *slot = slot_for(addr);
    if (!__atomic_compare_exchange_n(slot, &version, version + 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return NULL;
    return slot;
}

static uint32_t finish(Cpu *c, uint64_t *slot, int stored) {
    __atomic_store_n(slot, c->excl_version + (stored ? 2 : 0), __ATOMIC_RELEASE);
    return !stored;
}

#define EXCL(N, T)                                                                              \
    uint64_t ldx##N(Cpu *c, uint64_t addr) {                                                     \
        reserve(c, addr);                                                                       \
        T value = __atomic_load_n((T *)(uintptr_t)addr, __ATOMIC_ACQUIRE);                        \
        c->excl_val = value;                                                                    \
        return value;                                                                           \
    }                                                                                           \
    uint32_t stx##N(Cpu *c, uint64_t addr, uint64_t value) {                                      \
        uint64_t *slot = claim(c, addr);                                                         \
        if (!slot) return 1;                                                                    \
        T expected = (T)c->excl_val;                                                            \
        int stored = __atomic_compare_exchange_n((T *)(uintptr_t)addr, &expected, (T)value, 0,    \
                                                  __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);           \
        return finish(c, slot, stored);                                                          \
    }
EXCL(8, uint8_t)
EXCL(16, uint16_t)
EXCL(32, uint32_t)
EXCL(64, uint64_t)

__uint128_t ldxp128(Cpu *c, uint64_t addr) {
    reserve(c, addr);
    __uint128_t value = __atomic_load_n((__uint128_t *)(uintptr_t)addr, __ATOMIC_ACQUIRE);
    c->excl_val = (uint64_t)value;
    c->excl_val_hi = (uint64_t)(value >> 64);
    return value;
}

uint32_t stxp128(Cpu *c, uint64_t addr, uint64_t lo, uint64_t hi) {
    uint64_t *slot = claim(c, addr);
    if (!slot) return 1;
    __uint128_t expected = ((__uint128_t)c->excl_val_hi << 64) | c->excl_val;
    __uint128_t value = ((__uint128_t)hi << 64) | lo;
    int stored = __atomic_compare_exchange_n((__uint128_t *)(uintptr_t)addr, &expected, value, 0,
                                              __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return finish(c, slot, stored);
}
