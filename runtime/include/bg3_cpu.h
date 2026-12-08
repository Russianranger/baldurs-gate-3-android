#ifndef BG3_CPU_H
#define BG3_CPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SE_OK 0
#define SE_MEMORY 1
#define SE_STEPS 2
#define SE_TARGET 3
#define SE_ALIGNMENT 4
#define SE_TRAP 5
#define SE_TAIL_PENDING 257

#define SE_RETURN_PREDICTION_CAP64 256

typedef struct SeCpu SeCpu;

typedef int32_t (*SeDispatchFn64)(SeCpu *c, uint64_t target);
typedef int32_t (*SeNtFn64)(SeCpu *c);
typedef int32_t (*SeCpuidFn64)(void *ctx, uint32_t leaf, uint32_t subleaf, uint32_t out[4]);
typedef int32_t (*SeXgetbvFn64)(void *ctx, uint32_t xcr, uint64_t *out);
typedef int32_t (*SeSafepointFn64)(SeCpu *c);
typedef int32_t (*SeReturnContinuation64)(SeCpu *c);
typedef int32_t (*SeSyscallFn64)(SeCpu *c);

typedef struct SeRegion {
    uint64_t base;
    uint64_t size;
    uint8_t *data;
    int32_t writable;
    int32_t _pad;
} SeRegion;

typedef struct SeReturnPrediction64 {
    uint64_t guest_return;
    uint64_t guest_rsp_after;
    SeReturnContinuation64 host_continuation;
} SeReturnPrediction64;

/* Exact layout matching jit/src/cpu.rs (6720 bytes). */
struct SeCpu {
    uint64_t r[16]; /* 0:RAX 1:RCX 2:RDX 3:RBX 4:RSP 5:RBP 6:RSI 7:RDI 8..15:R8..R15 */
    uint64_t rip;
    uint64_t flags;
    uint64_t defined_flags;
    uint8_t xmm[16][16];
    SeRegion *regions;
    size_t region_count;
    uint64_t steps;
    uint64_t step_limit;
    int32_t error;
    int32_t _pad0;
    SeDispatchFn64 dispatch;
    uint32_t call_depth;
    uint32_t call_limit;
    uint64_t gs_base;
    void *platform_context;
    SeCpuidFn64 cpuid;
    SeXgetbvFn64 xgetbv;
    uint32_t last_error;
    uint32_t mxcsr;
    void *execution_context;
    SeSafepointFn64 safepoint;
    SeReturnPrediction64 return_predictions[SE_RETURN_PREDICTION_CAP64];
    uint32_t return_prediction_depth;
    uint32_t return_prediction_overflow;
    uint64_t return_prediction_hits;
    uint64_t return_prediction_misses;
    void *region_gate;
    size_t *region_count_shared;
    uint64_t fs_base;
    SeSyscallFn64 syscall_fn;
};

_Static_assert(sizeof(SeCpu) == 6720, "SeCpu size must match jit/src/cpu.rs");
_Static_assert(offsetof(SeCpu, gs_base) == 464, "gs_base offset");
_Static_assert(offsetof(SeCpu, fs_base) == 6704, "fs_base offset");
_Static_assert(offsetof(SeCpu, syscall_fn) == 6712, "syscall_fn offset");

/* Register indices in SeCpu.r[] (x86-64 hardware order). */
#define R_RAX 0
#define R_RCX 1
#define R_RDX 2
#define R_RBX 3
#define R_RSP 4
#define R_RBP 5
#define R_RSI 6
#define R_RDI 7
#define R_R8  8
#define R_R9  9
#define R_R10 10
#define R_R11 11
#define R_R12 12
#define R_R13 13
#define R_R14 14
#define R_R15 15

/* SysV AMD64 argument accessors (at entry to host shim, [rsp] is return address). */
#define SYSV_ARG0(c) ((c)->r[R_RDI])
#define SYSV_ARG1(c) ((c)->r[R_RSI])
#define SYSV_ARG2(c) ((c)->r[R_RDX])
#define SYSV_ARG3(c) ((c)->r[R_RCX])
#define SYSV_ARG4(c) ((c)->r[R_R8])
#define SYSV_ARG5(c) ((c)->r[R_R9])
static inline uint64_t sysv_stack_arg(const SeCpu *c, int idx) {
    /* idx=0 -> 7th integer arg at [rsp + 8] */
    const uint64_t *sp = (const uint64_t *)(uintptr_t)c->r[R_RSP];
    return sp[1 + idx];
}

static inline double sysv_farg_d(const SeCpu *c, int idx) {
    double v;
    __builtin_memcpy(&v, c->xmm[idx], sizeof(v));
    return v;
}
static inline float sysv_farg_f(const SeCpu *c, int idx) {
    float v;
    __builtin_memcpy(&v, c->xmm[idx], sizeof(v));
    return v;
}
static inline void sysv_fret_d(SeCpu *c, double v) {
    __builtin_memset(c->xmm[0], 0, 16);
    __builtin_memcpy(c->xmm[0], &v, sizeof(v));
}
static inline void sysv_fret_f(SeCpu *c, float v) {
    __builtin_memset(c->xmm[0], 0, 16);
    __builtin_memcpy(c->xmm[0], &v, sizeof(v));
}

/* Standard SysV return from host trampoline: pop return address into RIP and advance RSP. */
static inline int32_t sysv_ret(SeCpu *c, uint64_t rax_val) {
    c->r[R_RAX] = rax_val;
    uint64_t rsp = c->r[R_RSP];
    uint64_t ret_va;
    __builtin_memcpy(&ret_va, (const void *)(uintptr_t)rsp, 8);
    c->r[R_RSP] = rsp + 8;
    c->rip = ret_va;
    return SE_OK;
}
static inline int32_t sysv_ret_void(SeCpu *c) {
    uint64_t rsp = c->r[R_RSP];
    uint64_t ret_va;
    __builtin_memcpy(&ret_va, (const void *)(uintptr_t)rsp, 8);
    c->r[R_RSP] = rsp + 8;
    c->rip = ret_va;
    return SE_OK;
}

/* JIT C ABI (from libbg3jit.a). */
void    w64_jit_set_aot_bundle(const uint8_t *ptr, size_t len);
int32_t w64_jit_init(uint64_t image_base, const uint8_t *image_bytes, size_t image_size, const char *cache_dir);
int32_t w64_jit_add_image(uint64_t image_base, const uint8_t *image_bytes, size_t image_size);
int32_t w64_jit_open_cache(const char *cache_dir);
int32_t w64_jit_call(SeCpu *c, uint64_t target);
int32_t w64_jit_call_raw(SeCpu *c, uint64_t target);
void w64_jit_register_direct(uint64_t target, const void *host_fn);
void w64_jit_register_fast_sysv(uint64_t target, const void *native_fn);
void w64_jit_stats(uint64_t *compiled_out, uint64_t *cached_out);
void bg3_sync_trampolines_to_jit(void);
uint64_t w64_jit_lookup_host_pc(size_t host_pc, size_t *off_out);

/* Host-side BG3 ELF runtime & SysV dispatch API. */
#define BG3_TRAMP_BASE  0x0000000010000000ULL
#define BG3_TRAMP_STRIDE 16ULL
#define BG3_RET_SENTINEL 0x000000000F000000ULL

typedef int32_t (*Bg3HostHandler)(SeCpu *c);

typedef struct Bg3ThreadState {
    SeCpu cpu;
    int guest_errno;
    int tid;
    void *stack_mem;
    size_t stack_size;
    void *tls_mem;
    size_t tls_size;
    uint64_t fs_base;
} Bg3ThreadState;

/* Thread-local current thread state. */
Bg3ThreadState *bg3_current_thread(void);
Bg3ThreadState *bg3_thread_create_state(size_t stack_size);
void bg3_thread_destroy_state(Bg3ThreadState *ts);

/* Host trampoline registry. */
uint64_t bg3_register_trampoline(const char *name, Bg3HostHandler fn);
uint64_t bg3_register_fast_trampoline(const char *name, Bg3HostHandler fn, const void *fast_sysv_fn);
uint64_t bg3_register_trampoline_ctx(const char *name, int32_t (*fn)(SeCpu *, void *), void *ctx);
uint64_t bg3_lookup_or_register_import(const char *sym_name);
uint64_t bg3_find_registered_import(const char *sym_name);
uint64_t bg3_resolve_data_import(const char *sym_name);
const char *bg3_tramp_name(uint64_t target);
int32_t bg3_dispatch(SeCpu *c, uint64_t target);
int32_t bg3_syscall_dispatch(SeCpu *c);
void bg3_smart_yield(void);

/* Call a guest x86-64 function from host C code and return RAX. */
uint64_t bg3_call_guest(SeCpu *c, uint64_t guest_fn,
                        uint64_t a0, uint64_t a1, uint64_t a2,
                        uint64_t a3, uint64_t a4, uint64_t a5);

/* ELF loader & image registry. */
typedef struct Bg3ElfImage {
    char name[128];
    char path[512];
    uint64_t base;
    size_t map_size;
    uint64_t entry;
    uint64_t phdr_va;
    uint16_t phnum;
    uint16_t phentsize;
    uint64_t init_array_va;
    size_t init_array_sz;
    uint64_t init_va;
    uint64_t tls_vaddr;
    size_t tls_filesz;
    size_t tls_memsz;
    size_t tls_align;
    /* Dynamic symbol table for cross-module lookup and dladdr */
    const void *dynsym;
    const char *dynstr;
    size_t dynsym_count;
} Bg3ElfImage;

int bg3_elf_load_all(const char *bin_dir, const char *cache_dir);
int bg3_elf_run_main(const char *game_dir, const char *user_dir, int argc, char **argv);
const Bg3ElfImage *bg3_elf_get_image(int index);
int bg3_elf_get_image_count(void);
uint64_t bg3_elf_find_export(const char *sym_name);
uint64_t bg3_elf_find_export_in(const Bg3ElfImage *img, const char *sym_name);
void bg3_tls_get_template(uint64_t *src_va, size_t *filesz, size_t *memsz, size_t *align);

/* Global paths & runtime configuration. */
extern char g_bg3_game_dir[512];
extern char g_bg3_user_dir[512];
extern char g_bg3_bin_dir[512];
extern int g_bg3_max_width;
extern int g_bg3_max_height;
extern volatile int g_bg3_should_quit;

/* Adaptive RAM budget & memory reclaim helpers (8 GB Android device support). */
uint64_t bg3_phys_ram_mb(void);
int bg3_is_low_ram(void);
void bg3_elf_evict_text(void);
void bg3_reclaim_memory(int aggressive);

/* Subsystem registration (called once before ELF relocation). */
void bg3_register_libc_shims(void);
void bg3_register_pthread_shims(void);
void bg3_pin_render_thread(void);
void bg3_register_sdl2_shims(void);
void bg3_register_vk_shims(void);
void bg3_register_alsa_shims(void);
void bg3_register_stubs_shims(void);

/* dlopen/dlsym hooks for dynamic libraries. */
void *bg3_vk_dlopen(void);
uint64_t bg3_vk_dlsym(const char *name);
void *bg3_alsa_dlopen(void);
uint64_t bg3_alsa_dlsym(const char *name);
void *bg3_pulse_dlopen(void);
uint64_t bg3_pulse_dlsym(const char *name);

/* Android platform hooks (no-op on headless Linux host). */
void *bg3_android_get_window(void);
void bg3_android_get_surface_size(int *w, int *h);
void bg3_android_audio_init(int sample_rate, int channels);
void bg3_android_audio_write(const float *interleaved, int frames);
uint32_t bg3_android_audio_writable_frames(void);
uint32_t bg3_android_audio_underruns(void);
void bg3_android_audio_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* BG3_CPU_H */
