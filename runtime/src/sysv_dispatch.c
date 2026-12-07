#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/random.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BG3SYS", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "BG3SYS", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "BG3SYS", __VA_ARGS__)
#else
#define LOGI(...) do { fprintf(stderr, "[sysv] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define LOGW(...) do { fprintf(stderr, "[sysv][WARN] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define LOGE(...) do { fprintf(stderr, "[sysv][ERR] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#endif

static __thread Bg3ThreadState *tls_current = NULL;

Bg3ThreadState *bg3_current_thread(void) {
    return tls_current;
}

static int32_t bg3_cpuid_handler(void *ctx, uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
    (void)ctx;
    out[0] = out[1] = out[2] = out[3] = 0;
    switch (leaf) {
        case 0:
            out[0] = 0x0d; /* max basic leaf */
            /* "GenuineIntel" */
            out[1] = 0x756e6547;
            out[3] = 0x49656e69;
            out[2] = 0x6c65746e;
            break;
        case 1:
            out[0] = 0x000306c3; /* Haswell-class family/model */
            out[1] = (8u << 16) | (8u << 8); /* 8 logical cores, 64B CLFLUSH */
            /* ECX: SSE3(0), PCLMUL? no, SSSE3(9), CMPXCHG16B(13), SSE4.1(19), SSE4.2(20), MOVBE(22), POPCNT(23)
             * Deliberately clear AVX(28), FMA(12), OSXSAVE(27), F16C(29) so BG3 picks clean SSE4.1/4.2! */
            out[2] = (1u << 0) | (1u << 9) | (1u << 13) | (1u << 19) | (1u << 20) | (1u << 22) | (1u << 23);
            /* EDX: FPU(0), TSC(4), CX8(8), CMOV(15), CLFSH(19), MMX(23), FXSR(24), SSE(25), SSE2(26), HTT(28) */
            out[3] = (1u << 0) | (1u << 4) | (1u << 8) | (1u << 15) | (1u << 19) |
                     (1u << 23) | (1u << 24) | (1u << 25) | (1u << 26) | (1u << 28);
            break;
        case 7:
            if (subleaf == 0) {
                /* Report zero AVX2/BMI1/BMI2/AVX512 so runtime dispatch stays on SSE4.1/4.2. */
                out[0] = 0;
                out[1] = 0;
                out[2] = 0;
                out[3] = 0;
            }
            break;
        case 0x80000000u:
            out[0] = 0x80000008u;
            break;
        case 0x80000001u:
            /* ECX: LAHF/SAHF(0), LZCNT(5) */
            out[2] = (1u << 0) | (1u << 5);
            /* EDX: SYSCALL(11), NX(20), RDTSCP(27), LM(29) */
            out[3] = (1u << 11) | (1u << 20) | (1u << 27) | (1u << 29);
            break;
        case 0x80000002u: memcpy(out, "Qualcomm Oryon (", 16); break;
        case 0x80000003u: memcpy(out, "BG3-JIT x86-64) ", 16); break;
        case 0x80000004u: memcpy(out, "                ", 16); break;
        case 0x80000008u:
            out[0] = 0x00003028; /* 48-bit virt, 40-bit phys */
            break;
        default:
            break;
    }
    return 1;
}

static int32_t bg3_xgetbv_handler(void *ctx, uint32_t xcr, uint64_t *out) {
    (void)ctx;
    (void)xcr;
    *out = 0x3ULL; /* x87 + SSE only (no AVX) */
    return 1;
}

Bg3ThreadState *bg3_thread_create_state(size_t stack_size) {
    if (stack_size < 2 * 1024 * 1024) stack_size = 2 * 1024 * 1024;
    Bg3ThreadState *ts = (Bg3ThreadState *)calloc(1, sizeof(Bg3ThreadState));
    if (!ts) return NULL;

    /* Allocate guest stack with 1 guard page at bottom. */
    size_t alloc_sz = stack_size + 4096;
    uint8_t *stk = (uint8_t *)mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (stk == MAP_FAILED) {
        free(ts);
        return NULL;
    }
    mprotect(stk, 4096, PROT_NONE);
    ts->stack_mem = stk;
    ts->stack_size = alloc_sz;

    /* Allocate x86-64 Linux Variant II TLS block:
     *   [tls_block ... fs_base] contains static .tdata/.tbss at negative offsets from fs_base.
     *   [fs_base + 0x00] = fs_base (self pointer)
     *   [fs_base + 0x10] = fs_base (TCB self)
     *   [fs_base + 0x28] = stack canary
     *   [fs_base + 0x30] = pointer guard
     */
    uint64_t tls_src = 0;
    size_t tls_filesz = 0, tls_memsz = 0, tls_align = 16;
    bg3_tls_get_template(&tls_src, &tls_filesz, &tls_memsz, &tls_align);
    if (tls_align < 16) tls_align = 16;
    size_t static_sz = (tls_memsz + tls_align - 1) & ~(tls_align - 1);
    if (static_sz < 4096) static_sz = 4096;
    /* Extra headroom below static_sz in case of negative offsets, plus 4 KiB TCB above fs_base. */
    size_t tls_total = static_sz + 8192;
    uint8_t *tls_mem = (uint8_t *)mmap(NULL, tls_total, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (tls_mem == MAP_FAILED) {
        munmap(stk, alloc_sz);
        free(ts);
        return NULL;
    }
    uint64_t fs_base = ((uint64_t)(uintptr_t)(tls_mem + static_sz + 4096)) & ~63ULL;
    if (tls_src != 0 && tls_filesz > 0) {
        memcpy((void *)(uintptr_t)(fs_base - static_sz), (const void *)(uintptr_t)tls_src, tls_filesz);
    }
    *(uint64_t *)(uintptr_t)(fs_base + 0x00) = fs_base;
    *(uint64_t *)(uintptr_t)(fs_base + 0x10) = fs_base;
    *(uint64_t *)(uintptr_t)(fs_base + 0x28) = 0x5a5a123456789a00ULL;
    *(uint64_t *)(uintptr_t)(fs_base + 0x30) = 0x1122334455667788ULL;

    ts->tls_mem = tls_mem;
    ts->tls_size = tls_total;
    ts->fs_base = fs_base;
    ts->tid = (int)syscall(SYS_gettid);
    ts->guest_errno = 0;

    ts->cpu.r[R_RSP] = ((uint64_t)(uintptr_t)(stk + alloc_sz - 256)) & ~15ULL;
    ts->cpu.step_limit = UINT64_MAX;
    ts->cpu.call_limit = 4096;
    ts->cpu.mxcsr = 0x1f80;
    ts->cpu.flags = 0x202;
    ts->cpu.fs_base = fs_base;
    ts->cpu.gs_base = fs_base;
    ts->cpu.dispatch = bg3_dispatch;
    ts->cpu.cpuid = bg3_cpuid_handler;
    ts->cpu.xgetbv = bg3_xgetbv_handler;
    ts->cpu.syscall_fn = bg3_syscall_dispatch;
    ts->cpu.platform_context = ts;

    tls_current = ts;
    return ts;
}

void bg3_thread_destroy_state(Bg3ThreadState *ts) {
    if (!ts) return;
    if (tls_current == ts) tls_current = NULL;
    if (ts->tls_mem) munmap(ts->tls_mem, ts->tls_size);
    if (ts->stack_mem) munmap(ts->stack_mem, ts->stack_size);
    free(ts);
}

/* ============================================================================
 * Host Trampoline Registry (SysV AMD64 guest -> host C handlers)
 * ============================================================================ */

#define MAX_TRAMPS 4096

typedef struct TrampEntry {
    char name[160];
    Bg3HostHandler fn;
    const void *fast_sysv_fn;
    int32_t (*fn_ctx)(SeCpu *, void *);
    void *ctx;
    int warned;
} TrampEntry;

static TrampEntry g_tramps[MAX_TRAMPS];
static uint32_t g_tramp_count = 0;
static pthread_mutex_t g_tramp_lock = PTHREAD_MUTEX_INITIALIZER;

static int32_t unimplemented_stub(SeCpu *c, void *ctx) {
    TrampEntry *e = (TrampEntry *)ctx;
    if (!e->warned) {
        e->warned = 1;
        LOGW("UNIMPLEMENTED host import called: %s (rdi=0x%llx rsi=0x%llx rdx=0x%llx)",
             e->name,
             (unsigned long long)SYSV_ARG0(c),
             (unsigned long long)SYSV_ARG1(c),
             (unsigned long long)SYSV_ARG2(c));
    }
    return sysv_ret(c, 0);
}

static uint64_t tramp_va_for_idx(uint32_t idx) {
    return BG3_TRAMP_BASE + (uint64_t)idx * BG3_TRAMP_STRIDE;
}

uint64_t bg3_register_trampoline(const char *name, Bg3HostHandler fn) {
    return bg3_register_fast_trampoline(name, fn, NULL);
}

uint64_t bg3_register_fast_trampoline(const char *name, Bg3HostHandler fn, const void *fast_sysv_fn) {
    pthread_mutex_lock(&g_tramp_lock);
    for (uint32_t i = 0; i < g_tramp_count; i++) {
        if (strcmp(g_tramps[i].name, name) == 0) {
            g_tramps[i].fn = fn;
            g_tramps[i].fast_sysv_fn = fast_sysv_fn;
            g_tramps[i].fn_ctx = NULL;
            g_tramps[i].ctx = NULL;
            uint64_t va = tramp_va_for_idx(i);
            pthread_mutex_unlock(&g_tramp_lock);
            return va;
        }
    }
    if (g_tramp_count >= MAX_TRAMPS) {
        pthread_mutex_unlock(&g_tramp_lock);
        LOGE("Trampoline table full registering %s", name);
        return 0;
    }
    uint32_t idx = g_tramp_count++;
    snprintf(g_tramps[idx].name, sizeof(g_tramps[idx].name), "%s", name);
    g_tramps[idx].fn = fn;
    g_tramps[idx].fast_sysv_fn = fast_sysv_fn;
    g_tramps[idx].fn_ctx = NULL;
    g_tramps[idx].ctx = NULL;
    g_tramps[idx].warned = 0;
    uint64_t va = tramp_va_for_idx(idx);
    pthread_mutex_unlock(&g_tramp_lock);
    return va;
}

uint64_t bg3_register_trampoline_ctx(const char *name, int32_t (*fn)(SeCpu *, void *), void *ctx) {
    pthread_mutex_lock(&g_tramp_lock);
    for (uint32_t i = 0; i < g_tramp_count; i++) {
        if (strcmp(g_tramps[i].name, name) == 0) {
            g_tramps[i].fn = NULL;
            g_tramps[i].fn_ctx = fn;
            g_tramps[i].ctx = ctx;
            uint64_t va = tramp_va_for_idx(i);
            pthread_mutex_unlock(&g_tramp_lock);
            return va;
        }
    }
    if (g_tramp_count >= MAX_TRAMPS) {
        pthread_mutex_unlock(&g_tramp_lock);
        return 0;
    }
    uint32_t idx = g_tramp_count++;
    snprintf(g_tramps[idx].name, sizeof(g_tramps[idx].name), "%s", name);
    g_tramps[idx].fn = NULL;
    g_tramps[idx].fn_ctx = fn;
    g_tramps[idx].ctx = ctx;
    g_tramps[idx].warned = 0;
    uint64_t va = tramp_va_for_idx(idx);
    pthread_mutex_unlock(&g_tramp_lock);
    return va;
}

uint64_t bg3_find_registered_import(const char *sym_name) {
    pthread_mutex_lock(&g_tramp_lock);
    for (uint32_t i = 0; i < g_tramp_count; i++) {
        if (strcmp(g_tramps[i].name, sym_name) == 0 && g_tramps[i].fn_ctx != unimplemented_stub) {
            uint64_t va = tramp_va_for_idx(i);
            pthread_mutex_unlock(&g_tramp_lock);
            return va;
        }
    }
    pthread_mutex_unlock(&g_tramp_lock);
    return 0;
}

uint64_t bg3_lookup_or_register_import(const char *sym_name) {
    pthread_mutex_lock(&g_tramp_lock);
    for (uint32_t i = 0; i < g_tramp_count; i++) {
        if (strcmp(g_tramps[i].name, sym_name) == 0) {
            uint64_t va = tramp_va_for_idx(i);
            pthread_mutex_unlock(&g_tramp_lock);
            return va;
        }
    }
    if (g_tramp_count >= MAX_TRAMPS) {
        pthread_mutex_unlock(&g_tramp_lock);
        return 0;
    }
    uint32_t idx = g_tramp_count++;
    snprintf(g_tramps[idx].name, sizeof(g_tramps[idx].name), "%s", sym_name);
    g_tramps[idx].fn = NULL;
    g_tramps[idx].fn_ctx = unimplemented_stub;
    g_tramps[idx].ctx = &g_tramps[idx];
    g_tramps[idx].warned = 0;
    uint64_t va = tramp_va_for_idx(idx);
    pthread_mutex_unlock(&g_tramp_lock);
    return va;
}

void bg3_sync_trampolines_to_jit(void) {
    pthread_mutex_lock(&g_tramp_lock);
    uint32_t count = 0;
    uint32_t fast_count = 0;
    for (uint32_t i = 0; i < g_tramp_count; i++) {
        if (g_tramps[i].fast_sysv_fn != NULL) {
            w64_jit_register_fast_sysv(tramp_va_for_idx(i), g_tramps[i].fast_sysv_fn);
            fast_count++;
        } else if (g_tramps[i].fn != NULL) {
            w64_jit_register_direct(tramp_va_for_idx(i), (const void *)g_tramps[i].fn);
            count++;
        }
    }
    pthread_mutex_unlock(&g_tramp_lock);
    LOGI("Registered %u fast-sysv + %u direct host shims into JIT CodeTable", fast_count, count);
}

const char *bg3_tramp_name(uint64_t target) {
    if (target >= BG3_TRAMP_BASE && target < BG3_TRAMP_BASE + (uint64_t)MAX_TRAMPS * BG3_TRAMP_STRIDE) {
        uint64_t diff = target - BG3_TRAMP_BASE;
        if ((diff % BG3_TRAMP_STRIDE) == 0) {
            uint32_t idx = (uint32_t)(diff / BG3_TRAMP_STRIDE);
            if (idx < g_tramp_count) return g_tramps[idx].name;
        }
    }
    return NULL;
}

int32_t bg3_dispatch(SeCpu *c, uint64_t target) {
    if (target == BG3_RET_SENTINEL) {
        c->rip = BG3_RET_SENTINEL;
        return SE_OK;
    }
    if (target >= BG3_TRAMP_BASE && target < BG3_TRAMP_BASE + (uint64_t)MAX_TRAMPS * BG3_TRAMP_STRIDE) {
        uint64_t diff = target - BG3_TRAMP_BASE;
        if ((diff % BG3_TRAMP_STRIDE) == 0) {
            uint32_t idx = (uint32_t)(diff / BG3_TRAMP_STRIDE);
            if (idx < g_tramp_count) {
                TrampEntry *e = &g_tramps[idx];
                if (e->fn) return e->fn(c);
                if (e->fn_ctx) return e->fn_ctx(c, e->ctx);
            }
        }
    }
    LOGE("bg3_dispatch: unknown target 0x%llx (rip=0x%llx rsp=0x%llx)",
         (unsigned long long)target, (unsigned long long)c->rip, (unsigned long long)c->r[R_RSP]);
    c->rip = target;
    c->error = SE_TARGET;
    return SE_TARGET;
}

uint64_t bg3_call_guest(SeCpu *c, uint64_t guest_fn,
                        uint64_t a0, uint64_t a1, uint64_t a2,
                        uint64_t a3, uint64_t a4, uint64_t a5) {
    if (!c || guest_fn == 0) return 0;
    uint64_t saved_rip = c->rip;
    uint64_t saved_r[16];
    memcpy(saved_r, c->r, sizeof(saved_r));
    uint8_t saved_xmm[16][16];
    memcpy(saved_xmm, c->xmm, sizeof(saved_xmm));

    /* Align RSP to 16 bytes, then push synthetic return address (SysV: RSP % 16 == 8 at entry). */
    uint64_t sp = (c->r[R_RSP] & ~15ULL) - 8;
    *(uint64_t *)(uintptr_t)sp = BG3_RET_SENTINEL;
    c->r[R_RSP] = sp;
    c->r[R_RDI] = a0;
    c->r[R_RSI] = a1;
    c->r[R_RDX] = a2;
    c->r[R_RCX] = a3;
    c->r[R_R8]  = a4;
    c->r[R_R9]  = a5;
    c->rip = guest_fn;

    int32_t rc = w64_jit_call(c, guest_fn);
    uint64_t ret = c->r[R_RAX];
    if (rc != SE_OK && c->error == SE_OK) {
        c->error = rc;
    }

    memcpy(c->r, saved_r, sizeof(saved_r));
    memcpy(c->xmm, saved_xmm, sizeof(saved_xmm));
    c->rip = saved_rip;
    return ret;
}

/* ============================================================================
 * Linux x86-64 Raw Syscall Dispatcher (used by crashpad / inline syscalls)
 * ============================================================================ */

int32_t bg3_syscall_dispatch(SeCpu *c) {
    uint64_t nr = c->r[R_RAX];
    uint64_t a0 = c->r[R_RDI];
    uint64_t a1 = c->r[R_RSI];
    uint64_t a2 = c->r[R_RDX];
    uint64_t a3 = c->r[R_R10];
    uint64_t a4 = c->r[R_R8];
    uint64_t a5 = c->r[R_R9];
    int64_t res = -ENOSYS;

    switch (nr) {
        case 0: /* read */
            res = read((int)a0, (void *)(uintptr_t)a1, (size_t)a2);
            if (res < 0) res = -errno;
            break;
        case 1: /* write */
            res = write((int)a0, (const void *)(uintptr_t)a1, (size_t)a2);
            if (res < 0) res = -errno;
            break;
        case 3: /* close */
            res = close((int)a0);
            if (res < 0) res = -errno;
            break;
        case 9: /* mmap */ {
            int flags = (int)a3;
            void *p = mmap((void *)(uintptr_t)a0, (size_t)a1, (int)a2, flags, (int)a4, (off_t)a5);
            res = (p == MAP_FAILED) ? -errno : (int64_t)(uintptr_t)p;
            break;
        }
        case 10: /* mprotect */
            res = mprotect((void *)(uintptr_t)a0, (size_t)a1, (int)a2);
            if (res < 0) res = -errno;
            break;
        case 11: /* munmap */
            res = munmap((void *)(uintptr_t)a0, (size_t)a1);
            if (res < 0) res = -errno;
            break;
        case 28: /* madvise */ {
            int adv = (int)a2;
#ifdef __ANDROID__
            if (adv == 8) adv = MADV_DONTNEED;
#endif
            res = madvise((void *)(uintptr_t)a0, (size_t)a1, adv);
            if (res < 0) res = -errno;
            break;
        }
        case 13: /* rt_sigaction */
        case 14: /* rt_sigprocmask */
        case 131: /* sigaltstack */
            res = 0; /* no-op for crashpad signal handlers */
            break;
        case 24: /* sched_yield */
            bg3_smart_yield();
            res = 0;
            break;
        case 39: /* getpid */
            res = getpid();
            break;
        case 60: /* exit */
        case 231: /* exit_group */
            c->error = SE_TRAP;
            c->r[R_RAX] = a0;
            return SE_TRAP;
        case 63: /* uname */ {
            struct utsname u;
            if (uname(&u) == 0 && a0) {
                /* x86-64 struct new_utsname has 6 fields of 65 bytes = 390 bytes */
                char *dst = (char *)(uintptr_t)a0;
                memset(dst, 0, 390);
                snprintf(dst + 0,   65, "Linux");
                snprintf(dst + 65,  65, "%s", u.nodename);
                snprintf(dst + 130, 65, "%s", u.release);
                snprintf(dst + 195, 65, "%s", u.version);
                snprintf(dst + 260, 65, "x86_64");
                res = 0;
            } else {
                res = -EFAULT;
            }
            break;
        }
        case 157: /* prctl */
            res = 0;
            break;
        case 186: /* gettid */ {
            Bg3ThreadState *ts = bg3_current_thread();
            res = (int64_t)(ts ? ts->tid : (int)syscall(SYS_gettid));
            break;
        }
        case 202: /* futex */
        {
            extern uint64_t g_bg3_futex_cnt;
            __atomic_fetch_add(&g_bg3_futex_cnt, 1, __ATOMIC_RELAXED);
            res = syscall(SYS_futex, (uint32_t *)(uintptr_t)a0, (int)a1, (uint32_t)a2,
                          (const struct timespec *)(uintptr_t)a3, (uint32_t *)(uintptr_t)a4, (uint32_t)a5);
            if (res < 0) res = -errno;
            break;
        }
        case 228: /* clock_gettime */
            res = clock_gettime((clockid_t)a0, (struct timespec *)(uintptr_t)a1);
            if (res < 0) res = -errno;
            break;
        case 318: /* getrandom */
            res = getrandom((void *)(uintptr_t)a0, (size_t)a1, (unsigned int)a2);
            if (res < 0) res = -errno;
            break;
        default:
            LOGW("Unhandled x86-64 syscall nr=%llu (a0=0x%llx a1=0x%llx)",
                 (unsigned long long)nr, (unsigned long long)a0, (unsigned long long)a1);
            res = -ENOSYS;
            break;
    }
    c->r[R_RAX] = (uint64_t)res;
    c->r[R_RCX] = c->rip;
    c->r[R_R11] = c->flags;
    return SE_OK;
}
