#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BG3PTH", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "BG3PTH", __VA_ARGS__)
#else
#define LOGI(...) do { fprintf(stderr, "[pth] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define LOGW(...) do { fprintf(stderr, "[pth][WARN] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#endif

/* ============================================================================
 * x86-64 glibc -> Host pthread primitive bridges
 *
 * x86-64 glibc sizes:
 *   pthread_mutex_t   = 40 bytes (offset 16 = __kind: 0=NORMAL, 1=RECURSIVE, 2=ERRORCHECK)
 *   pthread_cond_t    = 48 bytes
 *   pthread_rwlock_t  = 56 bytes
 *   sem_t             = 32 bytes
 *   pthread_attr_t    = 56 bytes
 *   pthread_mutexattr_t = 4 bytes
 *   pthread_condattr_t  = 4 bytes
 *   pthread_rwlockattr_t = 8 bytes
 *   pthread_spinlock_t  = 4 bytes
 *   pthread_once_t      = 4 bytes
 *
 * We embed a 64-bit magic + host pointer inside the guest struct (lazy-init on
 * first use for statically zero/initializer-created mutexes/conds/rwlocks!).
 * ============================================================================ */

#define MAGIC_MUTEX  0x4D54583155473342ULL
#define MAGIC_COND   0x434E443155473342ULL
#define MAGIC_RWLOCK 0x52574C3155473342ULL
#define MAGIC_SEM    0x53454D3155473342ULL

typedef struct GuestBox {
    uint64_t magic;
    void *host_ptr;
} GuestBox;

static pthread_mutex_t g_lazy_init_lock = PTHREAD_MUTEX_INITIALIZER;

static pthread_mutex_t *get_or_init_mutex(void *gmem) {
    if (!gmem) return NULL;
    GuestBox *box = (GuestBox *)gmem;
    if (__atomic_load_n(&box->magic, __ATOMIC_ACQUIRE) == MAGIC_MUTEX) {
        return (pthread_mutex_t *)box->host_ptr;
    }
    pthread_mutex_lock(&g_lazy_init_lock);
    if (__atomic_load_n(&box->magic, __ATOMIC_RELAXED) != MAGIC_MUTEX) {
        /* Inspect glibc __kind at byte offset 16 (before we overwrite bytes 0..15). */
        int kind = 0;
        memcpy(&kind, (const uint8_t *)gmem + 16, sizeof(int));
        pthread_mutex_t *hm = (pthread_mutex_t *)calloc(1, sizeof(pthread_mutex_t));
        pthread_mutexattr_t attr;
        pthread_mutexattr_init(&attr);
        if ((kind & 3) == 1) {
            pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
        } else if ((kind & 3) == 2) {
            pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_ERRORCHECK);
        }
        pthread_mutex_init(hm, &attr);
        pthread_mutexattr_destroy(&attr);
        box->host_ptr = hm;
        __atomic_store_n(&box->magic, MAGIC_MUTEX, __ATOMIC_RELEASE);
    }
    pthread_mutex_t *res = (pthread_mutex_t *)box->host_ptr;
    pthread_mutex_unlock(&g_lazy_init_lock);
    return res;
}

static pthread_cond_t *get_or_init_cond(void *gmem) {
    if (!gmem) return NULL;
    GuestBox *box = (GuestBox *)gmem;
    if (__atomic_load_n(&box->magic, __ATOMIC_ACQUIRE) == MAGIC_COND) {
        return (pthread_cond_t *)box->host_ptr;
    }
    pthread_mutex_lock(&g_lazy_init_lock);
    if (__atomic_load_n(&box->magic, __ATOMIC_RELAXED) != MAGIC_COND) {
        pthread_cond_t *hc = (pthread_cond_t *)calloc(1, sizeof(pthread_cond_t));
        pthread_cond_init(hc, NULL);
        box->host_ptr = hc;
        __atomic_store_n(&box->magic, MAGIC_COND, __ATOMIC_RELEASE);
    }
    pthread_cond_t *res = (pthread_cond_t *)box->host_ptr;
    pthread_mutex_unlock(&g_lazy_init_lock);
    return res;
}

static pthread_rwlock_t *get_or_init_rwlock(void *gmem) {
    if (!gmem) return NULL;
    GuestBox *box = (GuestBox *)gmem;
    if (__atomic_load_n(&box->magic, __ATOMIC_ACQUIRE) == MAGIC_RWLOCK) {
        return (pthread_rwlock_t *)box->host_ptr;
    }
    pthread_mutex_lock(&g_lazy_init_lock);
    if (__atomic_load_n(&box->magic, __ATOMIC_RELAXED) != MAGIC_RWLOCK) {
        pthread_rwlock_t *hr = (pthread_rwlock_t *)calloc(1, sizeof(pthread_rwlock_t));
        pthread_rwlock_init(hr, NULL);
        box->host_ptr = hr;
        __atomic_store_n(&box->magic, MAGIC_RWLOCK, __ATOMIC_RELEASE);
    }
    pthread_rwlock_t *res = (pthread_rwlock_t *)box->host_ptr;
    pthread_mutex_unlock(&g_lazy_init_lock);
    return res;
}

static sem_t *get_or_init_sem(void *gmem) {
    if (!gmem) return NULL;
    GuestBox *box = (GuestBox *)gmem;
    if (__atomic_load_n(&box->magic, __ATOMIC_ACQUIRE) == MAGIC_SEM) {
        return (sem_t *)box->host_ptr;
    }
    pthread_mutex_lock(&g_lazy_init_lock);
    if (__atomic_load_n(&box->magic, __ATOMIC_RELAXED) != MAGIC_SEM) {
        sem_t *hs = (sem_t *)calloc(1, sizeof(sem_t));
        sem_init(hs, 0, 0);
        box->host_ptr = hs;
        __atomic_store_n(&box->magic, MAGIC_SEM, __ATOMIC_RELEASE);
    }
    sem_t *res = (sem_t *)box->host_ptr;
    pthread_mutex_unlock(&g_lazy_init_lock);
    return res;
}

/* Guest pthread_key table (supports guest destructor callbacks!). */
#define MAX_GUEST_KEYS 1024
static struct {
    int used;
    uint64_t guest_dtor;
    pthread_key_t host_key;
} g_keys[MAX_GUEST_KEYS];
static pthread_mutex_t g_key_lock = PTHREAD_MUTEX_INITIALIZER;

static void run_guest_key_dtors(SeCpu *cpu) {
    for (int pass = 0; pass < 4; pass++) {
        int any = 0;
        for (int i = 0; i < MAX_GUEST_KEYS; i++) {
            if (!g_keys[i].used || g_keys[i].guest_dtor == 0) continue;
            void *val = pthread_getspecific(g_keys[i].host_key);
            if (val != NULL) {
                pthread_setspecific(g_keys[i].host_key, NULL);
                bg3_call_guest(cpu, g_keys[i].guest_dtor, (uint64_t)(uintptr_t)val, 0, 0, 0, 0, 0);
                any = 1;
            }
        }
        if (!any) break;
    }
}

/* Guest thread bootstrap. */
typedef struct GuestThreadLaunch {
    uint64_t start_routine;
    uint64_t arg;
    size_t stack_size;
} GuestThreadLaunch;

/* ============================================================================
 * Dynamic big.LITTLE / Prime+Perf Core Affinity & Low-Slack Scheduler Tuning
 *
 * Inspects cpuinfo_max_freq once at startup (works on any Android SoC: 2+6
 * Snapdragon 8 Elite, 1+5+2, 1+4+3, etc.) and pins BG3's 8 hottest threads
 * 1:1 to dedicated cores so:
 *   - GameThread & ServerWorker th get the two fastest Prime cores (4.32 GHz)
 *     with zero L1-I/L1-D migration misses;
 *   - Main Vulkan RenderThread + WT/High/WT_0..3 each get a dedicated Perf
 *     core instead of piling 4-deep onto one throttled core;
 *   - Background scheduler / WT/Low threads stay off the Prime cores;
 *   - PR_SET_TIMERSLACK=1 eliminates Android's 50 us hrtimer coalescing lag!
 * ============================================================================ */
static int g_topo_init = 0;
static int g_topo_ncpu = 0;
static int g_topo_order[16]; /* CPU indices sorted descending by max freq */
static pthread_mutex_t g_topo_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_gamethread_pinned = 0;
static int g_serverworker_pinned = 0;
static __thread int tls_is_critical_thread = -1; /* -1 = lazy-detect via PR_GET_NAME */

static void init_cpu_topology_once(void) {
    if (__atomic_load_n(&g_topo_init, __ATOMIC_ACQUIRE)) return;
    pthread_mutex_lock(&g_topo_lock);
    if (!__atomic_load_n(&g_topo_init, __ATOMIC_RELAXED)) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        if (n < 1) n = 1;
        if (n > 16) n = 16;
        g_topo_ncpu = (int)n;
        long freqs[16];
        for (int i = 0; i < g_topo_ncpu; i++) {
            g_topo_order[i] = i;
            freqs[i] = 0;
            char p[96];
            snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
            FILE *f = fopen(p, "r");
            if (f) {
                (void)fscanf(f, "%ld", &freqs[i]);
                fclose(f);
            }
        }
        /* Insertion sort descending by (max_freq, cpu_id) so Prime cores come first. */
        for (int i = 1; i < g_topo_ncpu; i++) {
            int c = g_topo_order[i];
            long fc = freqs[c];
            int j = i - 1;
            while (j >= 0 && (freqs[g_topo_order[j]] < fc ||
                              (freqs[g_topo_order[j]] == fc && g_topo_order[j] < c))) {
                g_topo_order[j + 1] = g_topo_order[j];
                j--;
            }
            g_topo_order[j + 1] = c;
        }
        LOGI("CPU topology (%d cores, prime->perf): [%d(%ldMHz), %d(%ldMHz), %d, %d, %d, %d, %d, %d]",
             g_topo_ncpu,
             g_topo_ncpu > 0 ? g_topo_order[0] : -1, g_topo_ncpu > 0 ? freqs[g_topo_order[0]] / 1000 : 0,
             g_topo_ncpu > 1 ? g_topo_order[1] : -1, g_topo_ncpu > 1 ? freqs[g_topo_order[1]] / 1000 : 0,
             g_topo_ncpu > 2 ? g_topo_order[2] : -1, g_topo_ncpu > 3 ? g_topo_order[3] : -1,
             g_topo_ncpu > 4 ? g_topo_order[4] : -1, g_topo_ncpu > 5 ? g_topo_order[5] : -1,
             g_topo_ncpu > 6 ? g_topo_order[6] : -1, g_topo_ncpu > 7 ? g_topo_order[7] : -1);
        __atomic_store_n(&g_topo_init, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_topo_lock);
}

static void pin_tid_to_cpu(pid_t tid, int cpu) {
    if (cpu < 0 || cpu >= 16) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)sched_setaffinity(tid, sizeof(set), &set);
}

static void reset_tid_to_all_cpus(pid_t tid) {
    init_cpu_topology_once();
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < g_topo_ncpu; i++) {
        CPU_SET(i, &set);
    }
    (void)sched_setaffinity(tid, sizeof(set), &set);
}

static void pin_tid_to_perf_cores(pid_t tid) {
    init_cpu_topology_once();
    if (g_topo_ncpu < 4) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    /* All cores EXCEPT the 2 Prime cores (order[0], order[1]). */
    for (int i = 2; i < g_topo_ncpu; i++) {
        CPU_SET(g_topo_order[i], &set);
    }
    (void)sched_setaffinity(tid, sizeof(set), &set);
}

void bg3_pin_render_thread(void) {
    prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
    tls_is_critical_thread = 1;
    init_cpu_topology_once();
    if (g_topo_ncpu >= 8) {
        /* Dedicated Perf core (cpu0 on 8 Elite) for main Vulkan submission thread. */
        pin_tid_to_cpu(0, g_topo_order[7]);
    }
}

static void pin_guest_thread_by_name(pthread_t pt, const char *nm) {
    init_cpu_topology_once();
    if (g_topo_ncpu < 8 || !nm) return;
#ifdef __ANDROID__
    pid_t tid = pthread_gettid_np(pt);
    if (tid <= 0) tid = 0;
#else
    pid_t tid = pthread_equal(pt, pthread_self()) ? 0 : -1;
    if (tid < 0) return;
#endif
    int is_self = pthread_equal(pt, pthread_self());

    if (strncmp(nm, "ServerWorker", 12) == 0) {
        if (__atomic_exchange_n(&g_serverworker_pinned, 1, __ATOMIC_ACQ_REL) == 0) {
            pin_tid_to_cpu(tid, g_topo_order[0]); /* Prime core 0 (cpu7 @ 4.32 GHz) */
            if (is_self) tls_is_critical_thread = 1;
        } else {
            pin_tid_to_perf_cores(tid);
        }
    } else if (strcmp(nm, "GameThread") == 0) {
        if (__atomic_exchange_n(&g_gamethread_pinned, 1, __ATOMIC_ACQ_REL) == 0) {
            pin_tid_to_cpu(tid, g_topo_order[1]); /* Prime core 1 (cpu6 @ 4.32 GHz) */
            if (is_self) tls_is_critical_thread = 1;
        } else {
            pin_tid_to_perf_cores(tid);
        }
    } else if (strncmp(nm, "WT/High/WT_", 11) == 0) {
        int idx = nm[11] - '0';
        if (idx >= 0 && idx <= 3) {
            /* Dedicated Perf cores cpu1, cpu2, cpu3, cpu4 — zero piling! */
            pin_tid_to_cpu(tid, g_topo_order[6 - idx]);
            if (is_self) tls_is_critical_thread = 1;
        }
    } else if (strncmp(nm, "WorkerThreadSch", 15) == 0 ||
               strncmp(nm, "WT/Low/", 7) == 0 ||
               strncmp(nm, "TextureStreamer", 15) == 0 ||
               strncmp(nm, "GPUDevice", 9) == 0) {
        /* Keep background/scheduler threads across Perf cores, off the two Prime cores! */
        pin_tid_to_perf_cores(tid);
    } else {
        /* Unnamed/pool threads (e.g. LoadPsoCache) use all cores in parallel! */
        reset_tid_to_all_cpus(tid);
    }
}

static void *guest_thread_entry(void *opaque) {
    GuestThreadLaunch *l = (GuestThreadLaunch *)opaque;
    uint64_t fn = l->start_routine;
    uint64_t arg = l->arg;
    size_t stksz = l->stack_size;
    free(l);

    prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
    Bg3ThreadState *ts = bg3_thread_create_state(stksz);
    if (!ts) return NULL;
    uint64_t retval = bg3_call_guest(&ts->cpu, fn, arg, 0, 0, 0, 0, 0);
    run_guest_key_dtors(&ts->cpu);
    bg3_thread_destroy_state(ts);
    return (void *)(uintptr_t)retval;
}

/* Guest pthread_attr_t stores simple fields at offset 0: stack_size (u64), detachstate (i32). */
typedef struct GuestPthreadAttr {
    size_t stack_size;
    int detach_state;
} GuestPthreadAttr;

static int32_t shim_pthread_attr_init(SeCpu *c) {
    GuestPthreadAttr *a = (GuestPthreadAttr *)(uintptr_t)SYSV_ARG0(c);
    if (a) { a->stack_size = 8 * 1024 * 1024; a->detach_state = PTHREAD_CREATE_JOINABLE; }
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_attr_destroy(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_pthread_attr_setstacksize(SeCpu *c) {
    GuestPthreadAttr *a = (GuestPthreadAttr *)(uintptr_t)SYSV_ARG0(c);
    if (a) a->stack_size = (size_t)SYSV_ARG1(c);
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_attr_getstacksize(SeCpu *c) {
    GuestPthreadAttr *a = (GuestPthreadAttr *)(uintptr_t)SYSV_ARG0(c);
    size_t *out = (size_t *)(uintptr_t)SYSV_ARG1(c);
    if (out) *out = (a && a->stack_size) ? a->stack_size : (8 * 1024 * 1024);
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_attr_setdetachstate(SeCpu *c) {
    GuestPthreadAttr *a = (GuestPthreadAttr *)(uintptr_t)SYSV_ARG0(c);
    if (a) a->detach_state = (int)SYSV_ARG1(c);
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_attr_getdetachstate(SeCpu *c) {
    GuestPthreadAttr *a = (GuestPthreadAttr *)(uintptr_t)SYSV_ARG0(c);
    int *out = (int *)(uintptr_t)SYSV_ARG1(c);
    if (out) *out = a ? a->detach_state : PTHREAD_CREATE_JOINABLE;
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_attr_noop(SeCpu *c) { return sysv_ret(c, 0); }

static int32_t shim_pthread_create(SeCpu *c) {
    uint64_t *tid_out = (uint64_t *)(uintptr_t)SYSV_ARG0(c);
    GuestPthreadAttr *ga = (GuestPthreadAttr *)(uintptr_t)SYSV_ARG1(c);
    uint64_t start_fn = SYSV_ARG2(c);
    uint64_t arg = SYSV_ARG3(c);

    GuestThreadLaunch *l = (GuestThreadLaunch *)malloc(sizeof(*l));
    l->start_routine = start_fn;
    l->arg = arg;
    l->stack_size = (ga && ga->stack_size >= 2 * 1024 * 1024) ? ga->stack_size : (8 * 1024 * 1024);

    pthread_attr_t ha;
    pthread_attr_init(&ha);
    pthread_attr_setstacksize(&ha, 4 * 1024 * 1024);
    if (ga && ga->detach_state == PTHREAD_CREATE_DETACHED) {
        pthread_attr_setdetachstate(&ha, PTHREAD_CREATE_DETACHED);
    }

    /* Temporarily set caller affinity to all Perf cores during pthread_create so child
     * worker pools (e.g. LoadPsoCache + unnamed GameThread helpers) run in parallel across
     * all Perf cores without stealing the 2 Prime cores from GameThread/ServerWorker! */
    cpu_set_t saved_set;
    int had_affinity = (sched_getaffinity(0, sizeof(saved_set), &saved_set) == 0);
    if (had_affinity) {
        pin_tid_to_perf_cores(0);
    }
    pthread_t pt = 0;
    int rc = pthread_create(&pt, &ha, guest_thread_entry, l);
    if (had_affinity) {
        (void)sched_setaffinity(0, sizeof(saved_set), &saved_set);
    }
    pthread_attr_destroy(&ha);
    if (rc != 0) {
        free(l);
        return sysv_ret(c, (uint64_t)rc);
    }
    if (tid_out) *tid_out = (uint64_t)(uintptr_t)pt;
    return sysv_ret(c, 0);
}

static int32_t shim_pthread_join(SeCpu *c) {
    pthread_t pt = (pthread_t)(uintptr_t)SYSV_ARG0(c);
    void **retval = (void **)(uintptr_t)SYSV_ARG1(c);
    int rc = pthread_join(pt, retval);
    return sysv_ret(c, (uint64_t)rc);
}
static int32_t shim_pthread_detach(SeCpu *c) {
    return sysv_ret(c, (uint64_t)pthread_detach((pthread_t)(uintptr_t)SYSV_ARG0(c)));
}
static int32_t shim_pthread_self(SeCpu *c) {
    return sysv_ret(c, (uint64_t)(uintptr_t)pthread_self());
}
static int32_t shim_pthread_equal(SeCpu *c) {
    return sysv_ret(c, (uint64_t)pthread_equal((pthread_t)(uintptr_t)SYSV_ARG0(c),
                                               (pthread_t)(uintptr_t)SYSV_ARG1(c)));
}
static int32_t shim_pthread_exit(SeCpu *c) {
    Bg3ThreadState *ts = bg3_current_thread();
    void *ret = (void *)(uintptr_t)SYSV_ARG0(c);
    if (ts) {
        run_guest_key_dtors(&ts->cpu);
        bg3_thread_destroy_state(ts);
    }
    pthread_exit(ret);
    return SE_OK;
}
static int32_t shim_pthread_setname_np(SeCpu *c) {
    pthread_t pt = (pthread_t)(uintptr_t)SYSV_ARG0(c);
    const char *nm = (const char *)(uintptr_t)SYSV_ARG1(c);
    if (!nm) return sysv_ret(c, 0);
    char trunc[16];
    snprintf(trunc, sizeof(trunc), "%.15s", nm);
    int rc = pthread_setname_np(pt, trunc);
    pin_guest_thread_by_name(pt, nm);
    return sysv_ret(c, (uint64_t)rc);
}
static int32_t shim_pthread_getname_np(SeCpu *c) {
    char *buf = (char *)(uintptr_t)SYSV_ARG1(c);
    size_t len = (size_t)SYSV_ARG2(c);
    if (buf && len > 0) snprintf(buf, len, "bg3-worker");
    return sysv_ret(c, 0);
}
extern uint64_t g_bg3_yield_cnt;

static inline uint64_t bg3_read_ticks(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static uint64_t bg3_ticks_per_50us(void) {
    static uint64_t cached = 0;
    uint64_t v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v != 0) return v;
#if defined(__aarch64__)
    uint64_t freq = 0;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    v = freq / 20000ULL;
    if (v == 0) v = 1000ULL;
#else
    v = 50000ULL;
#endif
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v;
}

/* Adaptive backoff for guest pthread_yield / sched_yield spin-wait loops.
 * Eliminates Linux/Android kernel runqueue spinlock contention caused by
 * BG3's GameThread & WorkerThreadScheduler tight pthread_yield() loops. */
void bg3_smart_yield(void) {
    static __thread uint64_t tls_last_tick = 0;
    static __thread uint32_t tls_streak = 0;
    __atomic_fetch_add(&g_bg3_yield_cnt, 1, __ATOMIC_RELAXED);

    uint64_t now = bg3_read_ticks();
    uint64_t thresh = bg3_ticks_per_50us();
    if (now - tls_last_tick > thresh) {
        tls_streak = 0;
    }
    tls_last_tick = now;
    uint32_t s = ++tls_streak;

    if (__builtin_expect(tls_is_critical_thread < 0, 0)) {
        char comm[20] = {0};
        prctl(PR_GET_NAME, comm, 0, 0, 0);
        if (strcmp(comm, "GameThread") == 0 ||
            strncmp(comm, "ServerWorker", 12) == 0 ||
            strncmp(comm, "WT/High/", 8) == 0 ||
            strcmp(comm, "ch.plum.bg3") == 0) {
            tls_is_critical_thread = 1;
        } else {
            tls_is_critical_thread = 0;
        }
    }

    /* Progressive low-latency backoff (PR_SET_TIMERSLACK=1 gives ~12 us real wake!):
     * - Critical frame threads (GameThread / ServerWorker / RenderThread / WT/High):
     *   short yield, then 10 us micro-nap, then 50 us cool idle.
     * - Background threads (WorkerThreadScheduler / WT/Low): 150 us cool WFI idle. */
    if (tls_is_critical_thread) {
        if (s <= 32) {
#if defined(__aarch64__)
            __asm__ volatile("yield" ::: "memory");
#endif
        } else if (s <= 64) {
            if ((s & 3u) == 0u) {
                sched_yield();
            } else {
#if defined(__aarch64__)
                __asm__ volatile("yield" ::: "memory");
#endif
            }
        } else if (s <= 160) {
            struct timespec req = { 0, 10000 }; /* 10 us ultra-low-latency micro-nap */
            nanosleep(&req, NULL);
            tls_last_tick = bg3_read_ticks();
        } else {
            struct timespec req = { 0, 50000 }; /* 50 us cool idle backoff */
            nanosleep(&req, NULL);
            tls_last_tick = bg3_read_ticks();
        }
        return;
    }

    if (s <= 16) {
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#endif
    } else if (s <= 32) {
        if ((s & 3u) == 0u) {
            sched_yield();
        } else {
#if defined(__aarch64__)
            __asm__ volatile("yield" ::: "memory");
#endif
        }
    } else {
        struct timespec req = { 0, 150000 }; /* 150 us cool idle backoff */
        nanosleep(&req, NULL);
        tls_last_tick = bg3_read_ticks();
    }
}

static int32_t shim_pthread_yield(SeCpu *c) {
    bg3_smart_yield();
    return sysv_ret(c, 0);
}

/* Mutexes */
static int32_t shim_pthread_mutexattr_init(SeCpu *c) {
    int *a = (int *)(uintptr_t)SYSV_ARG0(c);
    if (a) *a = 0;
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_mutexattr_destroy(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_pthread_mutexattr_settype(SeCpu *c) {
    int *a = (int *)(uintptr_t)SYSV_ARG0(c);
    if (a) *a = (int)SYSV_ARG1(c);
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_mutexattr_gettype(SeCpu *c) {
    int *a = (int *)(uintptr_t)SYSV_ARG0(c);
    int *out = (int *)(uintptr_t)SYSV_ARG1(c);
    if (out) *out = a ? *a : 0;
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_mutex_init(SeCpu *c) {
    void *gm = (void *)(uintptr_t)SYSV_ARG0(c);
    const int *ga = (const int *)(uintptr_t)SYSV_ARG1(c);
    if (!gm) return sysv_ret(c, EINVAL);
    memset(gm, 0, 40);
    if (ga) {
        int kind = *ga;
        memcpy((uint8_t *)gm + 16, &kind, sizeof(int));
    }
    get_or_init_mutex(gm);
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_mutex_destroy(SeCpu *c) {
    GuestBox *box = (GuestBox *)(uintptr_t)SYSV_ARG0(c);
    if (box && __atomic_load_n(&box->magic, __ATOMIC_ACQUIRE) == MAGIC_MUTEX) {
        pthread_mutex_t *hm = (pthread_mutex_t *)box->host_ptr;
        __atomic_store_n(&box->magic, 0, __ATOMIC_RELEASE);
        box->host_ptr = NULL;
        if (hm) {
            pthread_mutex_destroy(hm);
            free(hm);
        }
    }
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_mutex_lock(SeCpu *c) {
    pthread_mutex_t *hm = get_or_init_mutex((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret(c, hm ? (uint64_t)pthread_mutex_lock(hm) : EINVAL);
}
static int32_t shim_pthread_mutex_trylock(SeCpu *c) {
    pthread_mutex_t *hm = get_or_init_mutex((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret(c, hm ? (uint64_t)pthread_mutex_trylock(hm) : EINVAL);
}
static int32_t shim_pthread_mutex_unlock(SeCpu *c) {
    pthread_mutex_t *hm = get_or_init_mutex((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret(c, hm ? (uint64_t)pthread_mutex_unlock(hm) : EINVAL);
}
static int32_t shim_pthread_mutex_timedlock(SeCpu *c) {
    pthread_mutex_t *hm = get_or_init_mutex((void *)(uintptr_t)SYSV_ARG0(c));
    const struct timespec *ts = (const struct timespec *)(uintptr_t)SYSV_ARG1(c);
    if (!hm) return sysv_ret(c, EINVAL);
#ifdef __ANDROID__
    if (pthread_mutex_trylock(hm) == 0) return sysv_ret(c, 0);
    (void)ts;
    return sysv_ret(c, (uint64_t)pthread_mutex_lock(hm));
#else
    return sysv_ret(c, (uint64_t)pthread_mutex_timedlock(hm, ts));
#endif
}

/* Condition variables */
static int32_t shim_pthread_condattr_init(SeCpu *c) {
    int *a = (int *)(uintptr_t)SYSV_ARG0(c);
    if (a) *a = CLOCK_REALTIME;
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_condattr_destroy(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_pthread_condattr_setclock(SeCpu *c) {
    int *a = (int *)(uintptr_t)SYSV_ARG0(c);
    if (a) *a = (int)SYSV_ARG1(c);
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_cond_init(SeCpu *c) {
    void *gc = (void *)(uintptr_t)SYSV_ARG0(c);
    const int *ga = (const int *)(uintptr_t)SYSV_ARG1(c);
    if (!gc) return sysv_ret(c, EINVAL);
    memset(gc, 0, 48);
    pthread_cond_t *hc = (pthread_cond_t *)calloc(1, sizeof(pthread_cond_t));
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
    if (ga && *ga == CLOCK_MONOTONIC) {
        pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
    }
    pthread_cond_init(hc, &ca);
    pthread_condattr_destroy(&ca);
    GuestBox *box = (GuestBox *)gc;
    box->host_ptr = hc;
    __atomic_store_n(&box->magic, MAGIC_COND, __ATOMIC_RELEASE);
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_cond_destroy(SeCpu *c) {
    GuestBox *box = (GuestBox *)(uintptr_t)SYSV_ARG0(c);
    if (box && __atomic_load_n(&box->magic, __ATOMIC_ACQUIRE) == MAGIC_COND) {
        pthread_cond_t *hc = (pthread_cond_t *)box->host_ptr;
        __atomic_store_n(&box->magic, 0, __ATOMIC_RELEASE);
        box->host_ptr = NULL;
        if (hc) {
            pthread_cond_destroy(hc);
            free(hc);
        }
    }
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_cond_wait(SeCpu *c) {
    pthread_cond_t *hc = get_or_init_cond((void *)(uintptr_t)SYSV_ARG0(c));
    pthread_mutex_t *hm = get_or_init_mutex((void *)(uintptr_t)SYSV_ARG1(c));
    return sysv_ret(c, (hc && hm) ? (uint64_t)pthread_cond_wait(hc, hm) : EINVAL);
}
static int32_t shim_pthread_cond_timedwait(SeCpu *c) {
    pthread_cond_t *hc = get_or_init_cond((void *)(uintptr_t)SYSV_ARG0(c));
    pthread_mutex_t *hm = get_or_init_mutex((void *)(uintptr_t)SYSV_ARG1(c));
    const struct timespec *ts = (const struct timespec *)(uintptr_t)SYSV_ARG2(c);
    return sysv_ret(c, (hc && hm && ts) ? (uint64_t)pthread_cond_timedwait(hc, hm, ts) : EINVAL);
}
static int32_t shim_pthread_cond_signal(SeCpu *c) {
    pthread_cond_t *hc = get_or_init_cond((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret(c, hc ? (uint64_t)pthread_cond_signal(hc) : EINVAL);
}
static int32_t shim_pthread_cond_broadcast(SeCpu *c) {
    pthread_cond_t *hc = get_or_init_cond((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret(c, hc ? (uint64_t)pthread_cond_broadcast(hc) : EINVAL);
}

/* RW locks */
static int32_t shim_pthread_rwlock_init(SeCpu *c) {
    void *gr = (void *)(uintptr_t)SYSV_ARG0(c);
    if (!gr) return sysv_ret(c, EINVAL);
    memset(gr, 0, 56);
    get_or_init_rwlock(gr);
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_rwlock_destroy(SeCpu *c) {
    GuestBox *box = (GuestBox *)(uintptr_t)SYSV_ARG0(c);
    if (box && __atomic_load_n(&box->magic, __ATOMIC_ACQUIRE) == MAGIC_RWLOCK) {
        pthread_rwlock_t *hr = (pthread_rwlock_t *)box->host_ptr;
        __atomic_store_n(&box->magic, 0, __ATOMIC_RELEASE);
        box->host_ptr = NULL;
        if (hr) { pthread_rwlock_destroy(hr); free(hr); }
    }
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_rwlock_rdlock(SeCpu *c) {
    pthread_rwlock_t *hr = get_or_init_rwlock((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret(c, hr ? (uint64_t)pthread_rwlock_rdlock(hr) : EINVAL);
}
static int32_t shim_pthread_rwlock_tryrdlock(SeCpu *c) {
    pthread_rwlock_t *hr = get_or_init_rwlock((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret(c, hr ? (uint64_t)pthread_rwlock_tryrdlock(hr) : EINVAL);
}
static int32_t shim_pthread_rwlock_wrlock(SeCpu *c) {
    pthread_rwlock_t *hr = get_or_init_rwlock((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret(c, hr ? (uint64_t)pthread_rwlock_wrlock(hr) : EINVAL);
}
static int32_t shim_pthread_rwlock_trywrlock(SeCpu *c) {
    pthread_rwlock_t *hr = get_or_init_rwlock((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret(c, hr ? (uint64_t)pthread_rwlock_trywrlock(hr) : EINVAL);
}
static int32_t shim_pthread_rwlock_unlock(SeCpu *c) {
    pthread_rwlock_t *hr = get_or_init_rwlock((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret(c, hr ? (uint64_t)pthread_rwlock_unlock(hr) : EINVAL);
}

/* Spinlocks (4-byte atomic integer directly in guest memory) */
static int32_t shim_pthread_spin_init(SeCpu *c) {
    int *s = (int *)(uintptr_t)SYSV_ARG0(c);
    if (s) __atomic_store_n(s, 0, __ATOMIC_RELEASE);
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_spin_destroy(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_pthread_spin_lock(SeCpu *c) {
    int *s = (int *)(uintptr_t)SYSV_ARG0(c);
    if (!s) return sysv_ret(c, EINVAL);
    for (int spins = 0; __atomic_exchange_n(s, 1, __ATOMIC_ACQUIRE) != 0; spins++) {
        if (spins < 64) {
#if defined(__aarch64__)
            __asm__ volatile("yield" ::: "memory");
#endif
        } else {
            bg3_smart_yield();
        }
    }
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_spin_unlock(SeCpu *c) {
    int *s = (int *)(uintptr_t)SYSV_ARG0(c);
    if (s) __atomic_store_n(s, 0, __ATOMIC_RELEASE);
    return sysv_ret(c, 0);
}

/* pthread_once (4-byte state: 0=uninit, 1=running, 2=done) */
static pthread_mutex_t g_once_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_once_cond = PTHREAD_COND_INITIALIZER;
static int32_t shim_pthread_once(SeCpu *c) {
    int32_t *ctrl = (int32_t *)(uintptr_t)SYSV_ARG0(c);
    uint64_t init_fn = SYSV_ARG1(c);
    if (!ctrl || !init_fn) return sysv_ret(c, EINVAL);
    if (__atomic_load_n(ctrl, __ATOMIC_ACQUIRE) == 2) return sysv_ret(c, 0);
    pthread_mutex_lock(&g_once_lock);
    while (__atomic_load_n(ctrl, __ATOMIC_RELAXED) == 1) {
        pthread_cond_wait(&g_once_cond, &g_once_lock);
    }
    if (__atomic_load_n(ctrl, __ATOMIC_RELAXED) == 0) {
        __atomic_store_n(ctrl, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_once_lock);
        bg3_call_guest(c, init_fn, 0, 0, 0, 0, 0, 0);
        pthread_mutex_lock(&g_once_lock);
        __atomic_store_n(ctrl, 2, __ATOMIC_RELEASE);
        pthread_cond_broadcast(&g_once_cond);
    }
    pthread_mutex_unlock(&g_once_lock);
    return sysv_ret(c, 0);
}

/* pthread_key_* */
static int32_t shim_pthread_key_create(SeCpu *c) {
    uint32_t *key_out = (uint32_t *)(uintptr_t)SYSV_ARG0(c);
    uint64_t dtor = SYSV_ARG1(c);
    pthread_mutex_lock(&g_key_lock);
    for (int i = 0; i < MAX_GUEST_KEYS; i++) {
        if (!g_keys[i].used) {
            if (pthread_key_create(&g_keys[i].host_key, NULL) != 0) {
                pthread_mutex_unlock(&g_key_lock);
                return sysv_ret(c, EAGAIN);
            }
            g_keys[i].used = 1;
            g_keys[i].guest_dtor = dtor;
            if (key_out) *key_out = (uint32_t)i;
            pthread_mutex_unlock(&g_key_lock);
            return sysv_ret(c, 0);
        }
    }
    pthread_mutex_unlock(&g_key_lock);
    return sysv_ret(c, EAGAIN);
}
static int32_t shim_pthread_key_delete(SeCpu *c) {
    uint32_t k = (uint32_t)SYSV_ARG0(c);
    pthread_mutex_lock(&g_key_lock);
    if (k < MAX_GUEST_KEYS && g_keys[k].used) {
        pthread_key_delete(g_keys[k].host_key);
        g_keys[k].used = 0;
        g_keys[k].guest_dtor = 0;
    }
    pthread_mutex_unlock(&g_key_lock);
    return sysv_ret(c, 0);
}
static int32_t shim_pthread_getspecific(SeCpu *c) {
    uint32_t k = (uint32_t)SYSV_ARG0(c);
    if (k >= MAX_GUEST_KEYS || !g_keys[k].used) return sysv_ret(c, 0);
    return sysv_ret(c, (uint64_t)(uintptr_t)pthread_getspecific(g_keys[k].host_key));
}
static int32_t shim_pthread_setspecific(SeCpu *c) {
    uint32_t k = (uint32_t)SYSV_ARG0(c);
    const void *v = (const void *)(uintptr_t)SYSV_ARG1(c);
    if (k >= MAX_GUEST_KEYS || !g_keys[k].used) return sysv_ret(c, EINVAL);
    return sysv_ret(c, (uint64_t)pthread_setspecific(g_keys[k].host_key, v));
}

/* Semaphores */
static int32_t shim_sem_init(SeCpu *c) {
    void *gs = (void *)(uintptr_t)SYSV_ARG0(c);
    int pshared = (int)SYSV_ARG1(c);
    unsigned int val = (unsigned int)SYSV_ARG2(c);
    if (!gs) return sysv_ret(c, (uint64_t)-1);
    memset(gs, 0, 32);
    sem_t *hs = (sem_t *)calloc(1, sizeof(sem_t));
    int rc = sem_init(hs, pshared, val);
    GuestBox *box = (GuestBox *)gs;
    box->host_ptr = hs;
    __atomic_store_n(&box->magic, MAGIC_SEM, __ATOMIC_RELEASE);
    return sysv_ret(c, (uint64_t)(int64_t)rc);
}
static int32_t shim_sem_destroy(SeCpu *c) {
    GuestBox *box = (GuestBox *)(uintptr_t)SYSV_ARG0(c);
    if (box && __atomic_load_n(&box->magic, __ATOMIC_ACQUIRE) == MAGIC_SEM) {
        sem_t *hs = (sem_t *)box->host_ptr;
        __atomic_store_n(&box->magic, 0, __ATOMIC_RELEASE);
        box->host_ptr = NULL;
        if (hs) { sem_destroy(hs); free(hs); }
    }
    return sysv_ret(c, 0);
}
static int32_t shim_sem_wait(SeCpu *c) {
    sem_t *hs = get_or_init_sem((void *)(uintptr_t)SYSV_ARG0(c));
    int rc = hs ? sem_wait(hs) : -1;
    if (rc < 0 && bg3_current_thread()) bg3_current_thread()->guest_errno = errno;
    return sysv_ret(c, (uint64_t)(int64_t)rc);
}
static int32_t shim_sem_timedwait(SeCpu *c) {
    sem_t *hs = get_or_init_sem((void *)(uintptr_t)SYSV_ARG0(c));
    const struct timespec *ts = (const struct timespec *)(uintptr_t)SYSV_ARG1(c);
    int rc = (hs && ts) ? sem_timedwait(hs, ts) : -1;
    if (rc < 0 && bg3_current_thread()) bg3_current_thread()->guest_errno = errno;
    return sysv_ret(c, (uint64_t)(int64_t)rc);
}
static int32_t shim_sem_post(SeCpu *c) {
    sem_t *hs = get_or_init_sem((void *)(uintptr_t)SYSV_ARG0(c));
    int rc = hs ? sem_post(hs) : -1;
    if (rc < 0 && bg3_current_thread()) bg3_current_thread()->guest_errno = errno;
    return sysv_ret(c, (uint64_t)(int64_t)rc);
}

/* Zero-SeCpu fast-sysv native wrappers for hot pthread primitives (zero 512B XMM spills!) */
static uint64_t fast_pthread_yield(void) { bg3_smart_yield(); return 0; }
static uint64_t fast_pthread_self(void) { return (uint64_t)(uintptr_t)pthread_self(); }
static uint64_t fast_pthread_equal(uint64_t a, uint64_t b) {
    return (uint64_t)pthread_equal((pthread_t)(uintptr_t)a, (pthread_t)(uintptr_t)b);
}
static uint64_t fast_pthread_mutex_lock(uint64_t gm) {
    pthread_mutex_t *hm = get_or_init_mutex((void *)(uintptr_t)gm);
    if (!hm) return EINVAL;
    /* Adaptive userspace spin before Bionic futex sleep (eliminates 30-50 us kernel
     * context-switch roundtrips on short 1-2 us GameThread/ServerWorker lock contentions!). */
    if (__builtin_expect(pthread_mutex_trylock(hm) == 0, 1)) return 0;
    for (int i = 0; i < 32; i++) {
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#endif
        if (pthread_mutex_trylock(hm) == 0) return 0;
    }
    return (uint64_t)pthread_mutex_lock(hm);
}
static uint64_t fast_pthread_mutex_trylock(uint64_t gm) {
    pthread_mutex_t *hm = get_or_init_mutex((void *)(uintptr_t)gm);
    return hm ? (uint64_t)pthread_mutex_trylock(hm) : EINVAL;
}
static uint64_t fast_pthread_mutex_unlock(uint64_t gm) {
    pthread_mutex_t *hm = get_or_init_mutex((void *)(uintptr_t)gm);
    return hm ? (uint64_t)pthread_mutex_unlock(hm) : EINVAL;
}
static uint64_t fast_pthread_cond_wait(uint64_t gc, uint64_t gm) {
    pthread_cond_t *hc = get_or_init_cond((void *)(uintptr_t)gc);
    pthread_mutex_t *hm = get_or_init_mutex((void *)(uintptr_t)gm);
    return (hc && hm) ? (uint64_t)pthread_cond_wait(hc, hm) : EINVAL;
}
static uint64_t fast_pthread_cond_timedwait(uint64_t gc, uint64_t gm, uint64_t ts) {
    pthread_cond_t *hc = get_or_init_cond((void *)(uintptr_t)gc);
    pthread_mutex_t *hm = get_or_init_mutex((void *)(uintptr_t)gm);
    return (hc && hm && ts) ? (uint64_t)pthread_cond_timedwait(hc, hm, (const struct timespec *)(uintptr_t)ts) : EINVAL;
}
static uint64_t fast_pthread_cond_signal(uint64_t gc) {
    pthread_cond_t *hc = get_or_init_cond((void *)(uintptr_t)gc);
    return hc ? (uint64_t)pthread_cond_signal(hc) : EINVAL;
}
static uint64_t fast_pthread_cond_broadcast(uint64_t gc) {
    pthread_cond_t *hc = get_or_init_cond((void *)(uintptr_t)gc);
    return hc ? (uint64_t)pthread_cond_broadcast(hc) : EINVAL;
}
static uint64_t fast_pthread_rwlock_rdlock(uint64_t gr) {
    pthread_rwlock_t *hr = get_or_init_rwlock((void *)(uintptr_t)gr);
    if (!hr) return EINVAL;
    if (__builtin_expect(pthread_rwlock_tryrdlock(hr) == 0, 1)) return 0;
    for (int i = 0; i < 32; i++) {
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#endif
        if (pthread_rwlock_tryrdlock(hr) == 0) return 0;
    }
    return (uint64_t)pthread_rwlock_rdlock(hr);
}
static uint64_t fast_pthread_rwlock_tryrdlock(uint64_t gr) {
    pthread_rwlock_t *hr = get_or_init_rwlock((void *)(uintptr_t)gr);
    return hr ? (uint64_t)pthread_rwlock_tryrdlock(hr) : EINVAL;
}
static uint64_t fast_pthread_rwlock_wrlock(uint64_t gr) {
    pthread_rwlock_t *hr = get_or_init_rwlock((void *)(uintptr_t)gr);
    if (!hr) return EINVAL;
    if (__builtin_expect(pthread_rwlock_trywrlock(hr) == 0, 1)) return 0;
    for (int i = 0; i < 32; i++) {
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#endif
        if (pthread_rwlock_trywrlock(hr) == 0) return 0;
    }
    return (uint64_t)pthread_rwlock_wrlock(hr);
}
static uint64_t fast_pthread_rwlock_trywrlock(uint64_t gr) {
    pthread_rwlock_t *hr = get_or_init_rwlock((void *)(uintptr_t)gr);
    return hr ? (uint64_t)pthread_rwlock_trywrlock(hr) : EINVAL;
}
static uint64_t fast_pthread_rwlock_unlock(uint64_t gr) {
    pthread_rwlock_t *hr = get_or_init_rwlock((void *)(uintptr_t)gr);
    return hr ? (uint64_t)pthread_rwlock_unlock(hr) : EINVAL;
}
static uint64_t fast_pthread_spin_lock(uint64_t sp) {
    int *s = (int *)(uintptr_t)sp;
    if (!s) return EINVAL;
    for (int spins = 0; __atomic_exchange_n(s, 1, __ATOMIC_ACQUIRE) != 0; spins++) {
        if (spins < 16) {
#if defined(__aarch64__)
            __asm__ volatile("yield" ::: "memory");
#endif
        } else {
            bg3_smart_yield();
        }
    }
    return 0;
}
static uint64_t fast_pthread_spin_unlock(uint64_t sp) {
    int *s = (int *)(uintptr_t)sp;
    if (s) __atomic_store_n(s, 0, __ATOMIC_RELEASE);
    return 0;
}
static uint64_t fast_pthread_getspecific(uint64_t key) {
    uint32_t k = (uint32_t)key;
    if (k >= MAX_GUEST_KEYS || !g_keys[k].used) return 0;
    return (uint64_t)(uintptr_t)pthread_getspecific(g_keys[k].host_key);
}
static uint64_t fast_pthread_setspecific(uint64_t key, uint64_t val) {
    uint32_t k = (uint32_t)key;
    if (k >= MAX_GUEST_KEYS || !g_keys[k].used) return EINVAL;
    return (uint64_t)pthread_setspecific(g_keys[k].host_key, (const void *)(uintptr_t)val);
}

static uint64_t fast_sem_wait(uint64_t gs) {
    sem_t *hs = get_or_init_sem((void *)(uintptr_t)gs);
    if (!hs) {
        if (bg3_current_thread()) bg3_current_thread()->guest_errno = EINVAL;
        return (uint64_t)(int64_t)-1;
    }
    if (__builtin_expect(sem_trywait(hs) == 0, 1)) return 0;
    for (int i = 0; i < 32; i++) {
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#endif
        if (sem_trywait(hs) == 0) return 0;
    }
    int rc = sem_wait(hs);
    if (rc < 0 && bg3_current_thread()) bg3_current_thread()->guest_errno = errno;
    return (uint64_t)(int64_t)rc;
}
static uint64_t fast_sem_timedwait(uint64_t gs, uint64_t ts) {
    sem_t *hs = get_or_init_sem((void *)(uintptr_t)gs);
    int rc = (hs && ts) ? sem_timedwait(hs, (const struct timespec *)(uintptr_t)ts) : -1;
    if (rc < 0 && bg3_current_thread()) bg3_current_thread()->guest_errno = errno;
    return (uint64_t)(int64_t)rc;
}
static uint64_t fast_sem_post(uint64_t gs) {
    sem_t *hs = get_or_init_sem((void *)(uintptr_t)gs);
    int rc = hs ? sem_post(hs) : -1;
    if (rc < 0 && bg3_current_thread()) bg3_current_thread()->guest_errno = errno;
    return (uint64_t)(int64_t)rc;
}

void bg3_register_pthread_shims(void) {
    bg3_register_trampoline("pthread_create", shim_pthread_create);
    bg3_register_trampoline("pthread_join", shim_pthread_join);
    bg3_register_trampoline("pthread_detach", shim_pthread_detach);
    bg3_register_fast_trampoline("pthread_self", shim_pthread_self, (const void *)fast_pthread_self);
    bg3_register_fast_trampoline("pthread_equal", shim_pthread_equal, (const void *)fast_pthread_equal);
    bg3_register_trampoline("pthread_exit", shim_pthread_exit);
    bg3_register_trampoline("pthread_setname_np", shim_pthread_setname_np);
    bg3_register_trampoline("pthread_getname_np", shim_pthread_getname_np);
    bg3_register_fast_trampoline("pthread_yield", shim_pthread_yield, (const void *)fast_pthread_yield);
    bg3_register_trampoline("pthread_setaffinity_np", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_getaffinity_np", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_setschedprio", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_setschedparam", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_getschedparam", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_sigmask", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_cancel", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_atfork", shim_pthread_attr_noop);

    bg3_register_trampoline("pthread_attr_init", shim_pthread_attr_init);
    bg3_register_trampoline("pthread_attr_destroy", shim_pthread_attr_destroy);
    bg3_register_trampoline("pthread_attr_setstacksize", shim_pthread_attr_setstacksize);
    bg3_register_trampoline("pthread_attr_getstacksize", shim_pthread_attr_getstacksize);
    bg3_register_trampoline("pthread_attr_setdetachstate", shim_pthread_attr_setdetachstate);
    bg3_register_trampoline("pthread_attr_getdetachstate", shim_pthread_attr_getdetachstate);
    bg3_register_trampoline("pthread_attr_setschedpolicy", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_attr_setschedparam", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_attr_getschedparam", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_attr_setaffinity_np", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_attr_setinheritsched", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_attr_setscope", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_getattr_np", shim_pthread_attr_init);

    bg3_register_trampoline("pthread_mutexattr_init", shim_pthread_mutexattr_init);
    bg3_register_trampoline("pthread_mutexattr_destroy", shim_pthread_mutexattr_destroy);
    bg3_register_trampoline("pthread_mutexattr_settype", shim_pthread_mutexattr_settype);
    bg3_register_trampoline("pthread_mutexattr_gettype", shim_pthread_mutexattr_gettype);
    bg3_register_trampoline("pthread_mutexattr_setpshared", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_mutexattr_setprotocol", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_mutexattr_setrobust", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_mutex_init", shim_pthread_mutex_init);
    bg3_register_trampoline("pthread_mutex_destroy", shim_pthread_mutex_destroy);
    bg3_register_fast_trampoline("pthread_mutex_lock", shim_pthread_mutex_lock, (const void *)fast_pthread_mutex_lock);
    bg3_register_fast_trampoline("pthread_mutex_trylock", shim_pthread_mutex_trylock, (const void *)fast_pthread_mutex_trylock);
    bg3_register_fast_trampoline("pthread_mutex_unlock", shim_pthread_mutex_unlock, (const void *)fast_pthread_mutex_unlock);
    bg3_register_trampoline("pthread_mutex_timedlock", shim_pthread_mutex_timedlock);

    bg3_register_trampoline("pthread_condattr_init", shim_pthread_condattr_init);
    bg3_register_trampoline("pthread_condattr_destroy", shim_pthread_condattr_destroy);
    bg3_register_trampoline("pthread_condattr_setclock", shim_pthread_condattr_setclock);
    bg3_register_trampoline("pthread_condattr_setpshared", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_cond_init", shim_pthread_cond_init);
    bg3_register_trampoline("pthread_cond_destroy", shim_pthread_cond_destroy);
    bg3_register_fast_trampoline("pthread_cond_wait", shim_pthread_cond_wait, (const void *)fast_pthread_cond_wait);
    bg3_register_fast_trampoline("pthread_cond_timedwait", shim_pthread_cond_timedwait, (const void *)fast_pthread_cond_timedwait);
    bg3_register_fast_trampoline("pthread_cond_signal", shim_pthread_cond_signal, (const void *)fast_pthread_cond_signal);
    bg3_register_fast_trampoline("pthread_cond_broadcast", shim_pthread_cond_broadcast, (const void *)fast_pthread_cond_broadcast);

    bg3_register_trampoline("pthread_rwlockattr_init", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_rwlockattr_destroy", shim_pthread_attr_noop);
    bg3_register_trampoline("pthread_rwlock_init", shim_pthread_rwlock_init);
    bg3_register_trampoline("pthread_rwlock_destroy", shim_pthread_rwlock_destroy);
    bg3_register_fast_trampoline("pthread_rwlock_rdlock", shim_pthread_rwlock_rdlock, (const void *)fast_pthread_rwlock_rdlock);
    bg3_register_fast_trampoline("pthread_rwlock_tryrdlock", shim_pthread_rwlock_tryrdlock, (const void *)fast_pthread_rwlock_tryrdlock);
    bg3_register_fast_trampoline("pthread_rwlock_wrlock", shim_pthread_rwlock_wrlock, (const void *)fast_pthread_rwlock_wrlock);
    bg3_register_fast_trampoline("pthread_rwlock_trywrlock", shim_pthread_rwlock_trywrlock, (const void *)fast_pthread_rwlock_trywrlock);
    bg3_register_fast_trampoline("pthread_rwlock_unlock", shim_pthread_rwlock_unlock, (const void *)fast_pthread_rwlock_unlock);

    bg3_register_trampoline("pthread_spin_init", shim_pthread_spin_init);
    bg3_register_trampoline("pthread_spin_destroy", shim_pthread_spin_destroy);
    bg3_register_fast_trampoline("pthread_spin_lock", shim_pthread_spin_lock, (const void *)fast_pthread_spin_lock);
    bg3_register_fast_trampoline("pthread_spin_unlock", shim_pthread_spin_unlock, (const void *)fast_pthread_spin_unlock);

    bg3_register_trampoline("pthread_once", shim_pthread_once);
    bg3_register_trampoline("pthread_key_create", shim_pthread_key_create);
    bg3_register_trampoline("pthread_key_delete", shim_pthread_key_delete);
    bg3_register_fast_trampoline("pthread_getspecific", shim_pthread_getspecific, (const void *)fast_pthread_getspecific);
    bg3_register_fast_trampoline("pthread_setspecific", shim_pthread_setspecific, (const void *)fast_pthread_setspecific);

    bg3_register_trampoline("sem_init", shim_sem_init);
    bg3_register_trampoline("sem_destroy", shim_sem_destroy);
    bg3_register_fast_trampoline("sem_wait", shim_sem_wait, (const void *)fast_sem_wait);
    bg3_register_fast_trampoline("sem_timedwait", shim_sem_timedwait, (const void *)fast_sem_timedwait);
    bg3_register_fast_trampoline("sem_post", shim_sem_post, (const void *)fast_sem_post);
}
