#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BG3PA", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "BG3PA", __VA_ARGS__)
#else
#define LOGI(...) do { fprintf(stderr, "[pulse] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define LOGW(...) do { fprintf(stderr, "[pulse][WARN] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#endif

/* ============================================================================
 * Clean-room PulseAudio (libpulse.so.0) -> Android AAudio MMAP Audio Bridge
 *
 * Wwise on Linux defaults to PulseAudio (CAkPulseAudioSink) and dynamically
 * loads 39 pa_* symbols from libpulse.so.0. We implement a lightweight in-proc
 * PulseAudio server shim exposing a single 48 kHz stereo float32 sink backed
 * directly by our lock-free AAudio MMAP ring buffer.
 * ============================================================================ */

#define PA_SAMPLE_U8        0
#define PA_SAMPLE_S16LE     3
#define PA_SAMPLE_FLOAT32LE 5
#define PA_SAMPLE_S32LE     7

#define PA_CONTEXT_UNCONNECTED 0
#define PA_CONTEXT_READY       4
#define PA_CONTEXT_TERMINATED  6

#define PA_STREAM_UNCONNECTED  0
#define PA_STREAM_READY        2
#define PA_STREAM_TERMINATED   4

#define PA_OPERATION_RUNNING   0
#define PA_OPERATION_DONE      1

#define PA_SINK_RUNNING        0

typedef struct PaSampleSpec {
    int32_t format;
    uint32_t rate;
    uint8_t channels;
    uint8_t _pad[3];
} PaSampleSpec;

typedef struct PaBufferAttr {
    uint32_t maxlength;
    uint32_t tlength;
    uint32_t prebuf;
    uint32_t minreq;
    uint32_t fragsize;
} PaBufferAttr;

/* Exact x86-64 Linux PulseAudio pa_server_info offsets used by Wwise. */
typedef struct PaServerInfo {
    const char *user_name;           /* +0x00 */
    const char *host_name;           /* +0x08 */
    const char *server_version;      /* +0x10 */
    const char *server_name;         /* +0x18 */
    PaSampleSpec sample_spec;        /* +0x20 (+0x20 fmt, +0x24 rate, +0x28 ch) */
    uint8_t _pad0[4];                /* +0x2c */
    const char *default_sink_name;   /* +0x30 */
    const char *default_source_name; /* +0x38 */
    uint32_t cookie;                 /* +0x40 */
    uint8_t _pad1[64];
} PaServerInfo;

_Static_assert(__builtin_offsetof(PaServerInfo, sample_spec) == 0x20, "pa_server_info.sample_spec");
_Static_assert(__builtin_offsetof(PaServerInfo, default_sink_name) == 0x30, "pa_server_info.default_sink_name");

/* Exact x86-64 Linux PulseAudio pa_sink_info offsets used by Wwise. */
typedef struct PaSinkInfo {
    const char *name;                /* +0x00 */
    uint32_t index;                  /* +0x08 */
    uint32_t _pad0;                  /* +0x0c */
    const char *description;         /* +0x10 */
    PaSampleSpec sample_spec;        /* +0x18 (+0x18 fmt, +0x1c rate, +0x20 ch) */
    uint8_t _pad_mid[0x16c - 0x24];  /* channel_map, owner_module, volume, mute, monitor, latency, driver, flags, proplist, configured_latency, base_volume */
    uint32_t state;                  /* +0x16c (PA_SINK_RUNNING = 0) */
    uint8_t _pad_end[64];
} PaSinkInfo;

_Static_assert(__builtin_offsetof(PaSinkInfo, description) == 0x10, "pa_sink_info.description");
_Static_assert(__builtin_offsetof(PaSinkInfo, sample_spec) == 0x18, "pa_sink_info.sample_spec");
_Static_assert(__builtin_offsetof(PaSinkInfo, state) == 0x16c, "pa_sink_info.state");

typedef struct Bg3PaStream Bg3PaStream;

typedef struct Bg3PaMainloop {
    int threaded;
    pthread_mutex_t lock;
    pthread_cond_t cond;
    pthread_t thread;
    int started;
    volatile int stopping;
    Bg3PaStream *active_stream;
} Bg3PaMainloop;

typedef struct Bg3PaContext {
    Bg3PaMainloop *ml;
    int state;
    uint64_t state_cb;
    uint64_t state_ud;
} Bg3PaContext;

typedef struct Bg3PaOperation {
    int state;
} Bg3PaOperation;

struct Bg3PaStream {
    Bg3PaContext *ctx;
    int state;
    int corked;
    PaSampleSpec spec;
    PaBufferAttr attr;
    uint32_t bytes_per_frame;
    uint64_t state_cb;
    uint64_t state_ud;
    uint64_t write_cb;
    uint64_t write_ud;
    uint8_t *stage_buf;
    size_t stage_cap;
    float *conv_buf;
    size_t conv_frames_cap;
    uint64_t writes_count;
};

static uint32_t sample_bytes(int32_t fmt) {
    switch (fmt) {
        case PA_SAMPLE_U8:        return 1;
        case PA_SAMPLE_S16LE:     return 2;
        case PA_SAMPLE_FLOAT32LE: return 4;
        case PA_SAMPLE_S32LE:     return 4;
        default:                  return 4;
    }
}

static size_t stream_writable_bytes(const Bg3PaStream *s) {
    if (!s || s->state != PA_STREAM_READY || s->corked) return 0;
    uint32_t free_frames = bg3_android_audio_writable_frames();
    size_t bytes = (size_t)free_frames * (size_t)s->bytes_per_frame;
    if (s->attr.tlength > 0 && bytes > s->attr.tlength) {
        bytes = s->attr.tlength;
    }
    return bytes;
}

static void *pa_mainloop_thread(void *arg) {
    Bg3PaMainloop *ml = (Bg3PaMainloop *)arg;
    Bg3ThreadState *ts = bg3_thread_create_state(2 * 1024 * 1024);
    if (!ts) return NULL;

    LOGI("PulseAudio pacing thread started");
    while (!ml->stopping && !g_bg3_should_quit) {
        struct timespec req = { 0, 5000000L }; /* 5 ms poll cadence */
        nanosleep(&req, NULL);

        pthread_mutex_lock(&ml->lock);
        Bg3PaStream *s = ml->active_stream;
        uint64_t wcb = 0, wud = 0;
        size_t wbytes = 0;
        if (s && s->state == PA_STREAM_READY && !s->corked && s->write_cb) {
            wbytes = stream_writable_bytes(s);
            uint32_t thresh = s->attr.minreq ? s->attr.minreq : (s->bytes_per_frame * 512);
            if (wbytes >= thresh) {
                wcb = s->write_cb;
                wud = s->write_ud;
            }
        }
        pthread_mutex_unlock(&ml->lock);

        if (wcb) {
            bg3_call_guest(&ts->cpu, wcb, (uint64_t)(uintptr_t)s, (uint64_t)wbytes, wud, 0, 0, 0);
        }
    }

    LOGI("PulseAudio pacing thread stopped");
    bg3_thread_destroy_state(ts);
    return NULL;
}

static Bg3PaMainloop *create_mainloop(int threaded) {
    Bg3PaMainloop *ml = (Bg3PaMainloop *)calloc(1, sizeof(Bg3PaMainloop));
    if (!ml) return NULL;
    ml->threaded = threaded;
    pthread_mutexattr_t ma;
    pthread_mutexattr_init(&ma);
    pthread_mutexattr_settype(&ma, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&ml->lock, &ma);
    pthread_mutexattr_destroy(&ma);
    pthread_cond_init(&ml->cond, NULL);
    return ml;
}

/* --- Mainloop shims --- */
static int32_t shim_pa_mainloop_new(SeCpu *c) {
    return sysv_ret(c, (uint64_t)(uintptr_t)create_mainloop(0));
}
static int32_t shim_pa_mainloop_free(SeCpu *c) {
    Bg3PaMainloop *ml = (Bg3PaMainloop *)(uintptr_t)SYSV_ARG0(c);
    if (ml) {
        pthread_cond_destroy(&ml->cond);
        pthread_mutex_destroy(&ml->lock);
        free(ml);
    }
    return sysv_ret_void(c);
}
static int32_t shim_pa_mainloop_get_api(SeCpu *c) {
    /* Return the mainloop handle itself as the opaque api pointer. */
    return sysv_ret(c, SYSV_ARG0(c));
}
static int32_t shim_pa_mainloop_iterate(SeCpu *c) {
    return sysv_ret(c, 1);
}

static int32_t shim_pa_threaded_mainloop_new(SeCpu *c) {
    return sysv_ret(c, (uint64_t)(uintptr_t)create_mainloop(1));
}
static int32_t shim_pa_threaded_mainloop_start(SeCpu *c) {
    Bg3PaMainloop *ml = (Bg3PaMainloop *)(uintptr_t)SYSV_ARG0(c);
    if (!ml) return sysv_ret(c, (uint64_t)-1);
    if (!ml->started) {
        ml->stopping = 0;
        if (pthread_create(&ml->thread, NULL, pa_mainloop_thread, ml) == 0) {
            ml->started = 1;
        }
    }
    return sysv_ret(c, 0);
}
static int32_t shim_pa_threaded_mainloop_stop(SeCpu *c) {
    Bg3PaMainloop *ml = (Bg3PaMainloop *)(uintptr_t)SYSV_ARG0(c);
    if (ml && ml->started) {
        ml->stopping = 1;
        pthread_cond_broadcast(&ml->cond);
        pthread_join(ml->thread, NULL);
        ml->started = 0;
    }
    return sysv_ret_void(c);
}
static int32_t shim_pa_threaded_mainloop_free(SeCpu *c) {
    Bg3PaMainloop *ml = (Bg3PaMainloop *)(uintptr_t)SYSV_ARG0(c);
    if (ml) {
        if (ml->started) {
            ml->stopping = 1;
            pthread_cond_broadcast(&ml->cond);
            pthread_join(ml->thread, NULL);
            ml->started = 0;
        }
        pthread_cond_destroy(&ml->cond);
        pthread_mutex_destroy(&ml->lock);
        free(ml);
    }
    return sysv_ret_void(c);
}
static int32_t shim_pa_threaded_mainloop_get_api(SeCpu *c) {
    return sysv_ret(c, SYSV_ARG0(c));
}
static int32_t shim_pa_threaded_mainloop_lock(SeCpu *c) {
    Bg3PaMainloop *ml = (Bg3PaMainloop *)(uintptr_t)SYSV_ARG0(c);
    if (ml) pthread_mutex_lock(&ml->lock);
    return sysv_ret_void(c);
}
static int32_t shim_pa_threaded_mainloop_unlock(SeCpu *c) {
    Bg3PaMainloop *ml = (Bg3PaMainloop *)(uintptr_t)SYSV_ARG0(c);
    if (ml) pthread_mutex_unlock(&ml->lock);
    return sysv_ret_void(c);
}
static int32_t shim_pa_threaded_mainloop_wait(SeCpu *c) {
    Bg3PaMainloop *ml = (Bg3PaMainloop *)(uintptr_t)SYSV_ARG0(c);
    if (ml) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 10000000L; /* 10 ms bounded wait so we can never deadlock */
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        pthread_cond_timedwait(&ml->cond, &ml->lock, &ts);
    }
    return sysv_ret_void(c);
}
static int32_t shim_pa_threaded_mainloop_signal(SeCpu *c) {
    Bg3PaMainloop *ml = (Bg3PaMainloop *)(uintptr_t)SYSV_ARG0(c);
    if (ml) pthread_cond_broadcast(&ml->cond);
    return sysv_ret_void(c);
}

/* --- Context shims --- */
static int32_t shim_pa_context_new(SeCpu *c) {
    Bg3PaMainloop *ml = (Bg3PaMainloop *)(uintptr_t)SYSV_ARG0(c);
    Bg3PaContext *ctx = (Bg3PaContext *)calloc(1, sizeof(Bg3PaContext));
    if (!ctx) return sysv_ret(c, 0);
    ctx->ml = ml;
    ctx->state = PA_CONTEXT_UNCONNECTED;
    return sysv_ret(c, (uint64_t)(uintptr_t)ctx);
}
static int32_t shim_pa_context_unref(SeCpu *c) {
    free((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret_void(c);
}
static int32_t shim_pa_context_set_state_callback(SeCpu *c) {
    Bg3PaContext *ctx = (Bg3PaContext *)(uintptr_t)SYSV_ARG0(c);
    if (ctx) {
        ctx->state_cb = SYSV_ARG1(c);
        ctx->state_ud = SYSV_ARG2(c);
    }
    return sysv_ret_void(c);
}
static int32_t shim_pa_context_set_event_callback(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_pa_context_connect(SeCpu *c) {
    Bg3PaContext *ctx = (Bg3PaContext *)(uintptr_t)SYSV_ARG0(c);
    if (!ctx) return sysv_ret(c, (uint64_t)-1);
    ctx->state = PA_CONTEXT_READY;
    if (ctx->state_cb) {
        bg3_call_guest(c, ctx->state_cb, (uint64_t)(uintptr_t)ctx, ctx->state_ud, 0, 0, 0, 0);
    }
    return sysv_ret(c, 0);
}
static int32_t shim_pa_context_disconnect(SeCpu *c) {
    Bg3PaContext *ctx = (Bg3PaContext *)(uintptr_t)SYSV_ARG0(c);
    if (ctx) ctx->state = PA_CONTEXT_TERMINATED;
    return sysv_ret_void(c);
}
static int32_t shim_pa_context_get_state(SeCpu *c) {
    Bg3PaContext *ctx = (Bg3PaContext *)(uintptr_t)SYSV_ARG0(c);
    return sysv_ret(c, ctx ? (uint64_t)ctx->state : PA_CONTEXT_TERMINATED);
}

static Bg3PaOperation *make_done_op(void) {
    Bg3PaOperation *op = (Bg3PaOperation *)calloc(1, sizeof(Bg3PaOperation));
    if (op) op->state = PA_OPERATION_DONE;
    return op;
}

static int32_t shim_pa_context_get_server_info(SeCpu *c) {
    Bg3PaContext *ctx = (Bg3PaContext *)(uintptr_t)SYSV_ARG0(c);
    uint64_t cb = SYSV_ARG1(c);
    uint64_t ud = SYSV_ARG2(c);
    if (cb) {
        static const char k_user[] = "android";
        static const char k_host[] = "odin";
        static const char k_ver[]  = "15.0";
        static const char k_srv[]  = "bg3-aaudio-pulse";
        static const char k_sink[] = "android_aaudio";
        PaServerInfo info;
        memset(&info, 0, sizeof(info));
        info.user_name = k_user;
        info.host_name = k_host;
        info.server_version = k_ver;
        info.server_name = k_srv;
        info.sample_spec.format = PA_SAMPLE_FLOAT32LE;
        info.sample_spec.rate = 48000;
        info.sample_spec.channels = 2;
        info.default_sink_name = k_sink;
        info.default_source_name = k_sink;
        bg3_call_guest(c, cb, (uint64_t)(uintptr_t)ctx, (uint64_t)(uintptr_t)&info, ud, 0, 0, 0);
    }
    return sysv_ret(c, (uint64_t)(uintptr_t)make_done_op());
}

static int32_t shim_pa_context_get_sink_info_list(SeCpu *c) {
    Bg3PaContext *ctx = (Bg3PaContext *)(uintptr_t)SYSV_ARG0(c);
    uint64_t cb = SYSV_ARG1(c);
    uint64_t ud = SYSV_ARG2(c);
    if (cb) {
        static const char k_name[] = "android_aaudio";
        static const char k_desc[] = "Android AAudio MMAP Stereo";
        PaSinkInfo info;
        memset(&info, 0, sizeof(info));
        info.name = k_name;
        info.index = 0;
        info.description = k_desc;
        info.sample_spec.format = PA_SAMPLE_FLOAT32LE;
        info.sample_spec.rate = 48000;
        info.sample_spec.channels = 2;
        info.state = PA_SINK_RUNNING;
        /* First call: our sink device (eol = 0). */
        bg3_call_guest(c, cb, (uint64_t)(uintptr_t)ctx, (uint64_t)(uintptr_t)&info, 0, ud, 0, 0);
        /* Second call: end of list (eol = 1). */
        bg3_call_guest(c, cb, (uint64_t)(uintptr_t)ctx, 0, 1, ud, 0, 0);
    }
    return sysv_ret(c, (uint64_t)(uintptr_t)make_done_op());
}

/* --- Operation & utility shims --- */
static int32_t shim_pa_operation_get_state(SeCpu *c) {
    Bg3PaOperation *op = (Bg3PaOperation *)(uintptr_t)SYSV_ARG0(c);
    return sysv_ret(c, op ? (uint64_t)op->state : PA_OPERATION_DONE);
}
static int32_t shim_pa_operation_unref(SeCpu *c) {
    free((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret_void(c);
}
static int32_t shim_pa_sample_spec_valid(SeCpu *c) {
    const PaSampleSpec *ss = (const PaSampleSpec *)(uintptr_t)SYSV_ARG0(c);
    int ok = (ss != NULL && ss->channels >= 1 && ss->channels <= 32 &&
              ss->rate >= 8000 && ss->rate <= 384000 &&
              ss->format >= 0 && ss->format <= 13);
    return sysv_ret(c, (uint64_t)ok);
}
static int32_t shim_pa_channel_map_valid(SeCpu *c) {
    const uint8_t *cm = (const uint8_t *)(uintptr_t)SYSV_ARG0(c);
    int ok = (cm != NULL && cm[0] >= 1 && cm[0] <= 32);
    return sysv_ret(c, (uint64_t)ok);
}
static int32_t shim_pa_strerror(SeCpu *c) {
    static const char k_ok[] = "OK";
    return sysv_ret(c, (uint64_t)(uintptr_t)k_ok);
}

/* --- Stream shims --- */
static int32_t shim_pa_stream_new(SeCpu *c) {
    Bg3PaContext *ctx = (Bg3PaContext *)(uintptr_t)SYSV_ARG0(c);
    const char *name = (const char *)(uintptr_t)SYSV_ARG1(c);
    const PaSampleSpec *ss = (const PaSampleSpec *)(uintptr_t)SYSV_ARG2(c);
    Bg3PaStream *s = (Bg3PaStream *)calloc(1, sizeof(Bg3PaStream));
    if (!s) return sysv_ret(c, 0);
    s->ctx = ctx;
    s->state = PA_STREAM_UNCONNECTED;
    if (ss) {
        s->spec = *ss;
    } else {
        s->spec.format = PA_SAMPLE_FLOAT32LE;
        s->spec.rate = 48000;
        s->spec.channels = 2;
    }
    if (s->spec.rate == 0) s->spec.rate = 48000;
    if (s->spec.channels == 0) s->spec.channels = 2;
    s->bytes_per_frame = sample_bytes(s->spec.format) * (uint32_t)s->spec.channels;
    s->attr.minreq = s->bytes_per_frame * 512;
    s->attr.tlength = s->bytes_per_frame * 6144;
    s->attr.maxlength = s->bytes_per_frame * 12288;
    s->attr.prebuf = s->bytes_per_frame * 1024;
    s->attr.fragsize = s->attr.minreq;
    LOGI("pa_stream_new(\"%s\", fmt=%d rate=%u ch=%u bpf=%u)",
         name ? name : "", s->spec.format, s->spec.rate, s->spec.channels, s->bytes_per_frame);
    return sysv_ret(c, (uint64_t)(uintptr_t)s);
}

static int32_t shim_pa_stream_set_state_callback(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    if (s) { s->state_cb = SYSV_ARG1(c); s->state_ud = SYSV_ARG2(c); }
    return sysv_ret_void(c);
}
static int32_t shim_pa_stream_set_write_callback(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    if (s) { s->write_cb = SYSV_ARG1(c); s->write_ud = SYSV_ARG2(c); }
    return sysv_ret_void(c);
}
static int32_t shim_pa_stream_set_underflow_callback(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_pa_stream_set_overflow_callback(SeCpu *c)  { return sysv_ret_void(c); }

static int32_t shim_pa_stream_connect_playback(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    const char *dev = (const char *)(uintptr_t)SYSV_ARG1(c);
    const PaBufferAttr *attr = (const PaBufferAttr *)(uintptr_t)SYSV_ARG2(c);
    if (!s) return sysv_ret(c, (uint64_t)-1);

    if (attr) {
        if (attr->minreq && attr->minreq != 0xffffffffU) s->attr.minreq = attr->minreq;
        if (attr->tlength && attr->tlength != 0xffffffffU) {
            uint32_t max_tl = s->bytes_per_frame * 6144;
            s->attr.tlength = attr->tlength > max_tl ? attr->tlength : max_tl;
        }
        if (attr->maxlength && attr->maxlength != 0xffffffffU) {
            s->attr.maxlength = attr->maxlength > s->attr.tlength ? attr->maxlength : s->attr.tlength * 2;
        }
        if (attr->prebuf && attr->prebuf != 0xffffffffU) s->attr.prebuf = attr->prebuf;
    }

    bg3_android_audio_init((int)s->spec.rate, (int)s->spec.channels);
    s->state = PA_STREAM_READY;
    s->corked = 0;

    if (s->ctx && s->ctx->ml) {
        pthread_mutex_lock(&s->ctx->ml->lock);
        s->ctx->ml->active_stream = s;
        pthread_mutex_unlock(&s->ctx->ml->lock);
    }

    LOGI("pa_stream_connect_playback(dev=%s, rate=%u, ch=%u, fmt=%d, minreq=%u, tlength=%u) -> READY",
         dev ? dev : "default", s->spec.rate, s->spec.channels, s->spec.format,
         s->attr.minreq, s->attr.tlength);

    if (s->state_cb) {
        bg3_call_guest(c, s->state_cb, (uint64_t)(uintptr_t)s, s->state_ud, 0, 0, 0, 0);
    }
    return sysv_ret(c, 0);
}

static int32_t shim_pa_stream_disconnect(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    if (s) {
        if (s->ctx && s->ctx->ml) {
            pthread_mutex_lock(&s->ctx->ml->lock);
            if (s->ctx->ml->active_stream == s) s->ctx->ml->active_stream = NULL;
            pthread_mutex_unlock(&s->ctx->ml->lock);
        }
        s->state = PA_STREAM_TERMINATED;
    }
    return sysv_ret(c, 0);
}

static int32_t shim_pa_stream_unref(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    if (s) {
        if (s->ctx && s->ctx->ml) {
            pthread_mutex_lock(&s->ctx->ml->lock);
            if (s->ctx->ml->active_stream == s) s->ctx->ml->active_stream = NULL;
            pthread_mutex_unlock(&s->ctx->ml->lock);
        }
        free(s->stage_buf);
        free(s->conv_buf);
        free(s);
    }
    return sysv_ret_void(c);
}

static int32_t shim_pa_stream_get_state(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    return sysv_ret(c, s ? (uint64_t)s->state : PA_STREAM_TERMINATED);
}

static int32_t shim_pa_stream_cork(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    int b = (int)SYSV_ARG1(c);
    uint64_t cb = SYSV_ARG2(c);
    uint64_t ud = SYSV_ARG3(c);
    if (s) s->corked = b ? 1 : 0;
    if (cb) bg3_call_guest(c, cb, (uint64_t)(uintptr_t)s, 1, ud, 0, 0, 0);
    return sysv_ret(c, (uint64_t)(uintptr_t)make_done_op());
}
static int32_t shim_pa_stream_is_corked(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    return sysv_ret(c, s ? (uint64_t)s->corked : 0);
}
static int32_t shim_pa_stream_flush(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    uint64_t cb = SYSV_ARG1(c);
    uint64_t ud = SYSV_ARG2(c);
    if (cb) bg3_call_guest(c, cb, (uint64_t)(uintptr_t)s, 1, ud, 0, 0, 0);
    return sysv_ret(c, (uint64_t)(uintptr_t)make_done_op());
}
static int32_t shim_pa_stream_drain(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    uint64_t cb = SYSV_ARG1(c);
    uint64_t ud = SYSV_ARG2(c);
    if (cb) bg3_call_guest(c, cb, (uint64_t)(uintptr_t)s, 1, ud, 0, 0, 0);
    return sysv_ret(c, (uint64_t)(uintptr_t)make_done_op());
}
static int32_t shim_pa_stream_get_buffer_attr(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    return sysv_ret(c, s ? (uint64_t)(uintptr_t)&s->attr : 0);
}
static int32_t shim_pa_stream_writable_size(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    return sysv_ret(c, (uint64_t)stream_writable_bytes(s));
}
static int32_t shim_pa_stream_begin_write(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    void **data_out = (void **)(uintptr_t)SYSV_ARG1(c);
    size_t *nbytes_io = (size_t *)(uintptr_t)SYSV_ARG2(c);
    if (!s || !data_out || !nbytes_io) return sysv_ret(c, (uint64_t)-1);
    size_t req = *nbytes_io;
    if (req == (size_t)-1 || req == 0) req = s->attr.minreq ? s->attr.minreq : 4096;
    if (req > s->stage_cap) {
        size_t ncap = req < 65536 ? 65536 : req;
        uint8_t *nb = (uint8_t *)realloc(s->stage_buf, ncap);
        if (!nb) return sysv_ret(c, (uint64_t)-1);
        s->stage_buf = nb;
        s->stage_cap = ncap;
    }
    *data_out = s->stage_buf;
    *nbytes_io = req;
    return sysv_ret(c, 0);
}
static int32_t shim_pa_stream_cancel_write(SeCpu *c) { return sysv_ret(c, 0); }

static int32_t shim_pa_stream_write(SeCpu *c) {
    Bg3PaStream *s = (Bg3PaStream *)(uintptr_t)SYSV_ARG0(c);
    const void *data = (const void *)(uintptr_t)SYSV_ARG1(c);
    size_t nbytes = (size_t)SYSV_ARG2(c);
    if (!s || !data || nbytes == 0 || s->bytes_per_frame == 0) return sysv_ret(c, 0);

    size_t frames = nbytes / s->bytes_per_frame;
    if (frames == 0) return sysv_ret(c, 0);

    uint32_t ch = s->spec.channels;
    if (s->spec.format == PA_SAMPLE_FLOAT32LE && ch == 2) {
        bg3_android_audio_write((const float *)data, (int)frames);
    } else {
        if (frames > s->conv_frames_cap) {
            float *nb = (float *)realloc(s->conv_buf, frames * 2 * sizeof(float));
            if (!nb) return sysv_ret(c, 0);
            s->conv_buf = nb;
            s->conv_frames_cap = frames;
        }
        if (s->spec.format == PA_SAMPLE_FLOAT32LE) {
            const float *src = (const float *)data;
            for (size_t i = 0; i < frames; i++) {
                float l = src[i * ch + 0];
                float r = (ch >= 2) ? src[i * ch + 1] : l;
                if (ch >= 6) {
                    /* Downmix 5.1/7.1 center + surrounds gently into stereo */
                    float c_ch = src[i * ch + 2] * 0.707f;
                    float sl = src[i * ch + 4] * 0.5f;
                    float sr = src[i * ch + 5] * 0.5f;
                    l += c_ch + sl;
                    r += c_ch + sr;
                }
                s->conv_buf[i * 2 + 0] = l;
                s->conv_buf[i * 2 + 1] = r;
            }
        } else if (s->spec.format == PA_SAMPLE_S16LE) {
            const int16_t *src = (const int16_t *)data;
            for (size_t i = 0; i < frames; i++) {
                float l = (float)src[i * ch + 0] * (1.0f / 32768.0f);
                float r = (ch >= 2) ? ((float)src[i * ch + 1] * (1.0f / 32768.0f)) : l;
                s->conv_buf[i * 2 + 0] = l;
                s->conv_buf[i * 2 + 1] = r;
            }
        } else {
            memset(s->conv_buf, 0, frames * 2 * sizeof(float));
        }
        bg3_android_audio_write(s->conv_buf, (int)frames);
    }

    s->writes_count++;
    if (s->writes_count == 1 || (s->writes_count % 500) == 0) {
        LOGI("pa_stream_write #%llu frames=%zu underruns=%u",
             (unsigned long long)s->writes_count, frames, bg3_android_audio_underruns());
    }
    return sysv_ret(c, 0);
}

typedef struct PaSymEntry {
    const char *name;
    Bg3HostHandler fn;
} PaSymEntry;

static const PaSymEntry k_pa_syms[] = {
    { "pa_mainloop_new", shim_pa_mainloop_new },
    { "pa_mainloop_free", shim_pa_mainloop_free },
    { "pa_mainloop_get_api", shim_pa_mainloop_get_api },
    { "pa_mainloop_iterate", shim_pa_mainloop_iterate },
    { "pa_threaded_mainloop_new", shim_pa_threaded_mainloop_new },
    { "pa_threaded_mainloop_free", shim_pa_threaded_mainloop_free },
    { "pa_threaded_mainloop_get_api", shim_pa_threaded_mainloop_get_api },
    { "pa_threaded_mainloop_lock", shim_pa_threaded_mainloop_lock },
    { "pa_threaded_mainloop_unlock", shim_pa_threaded_mainloop_unlock },
    { "pa_threaded_mainloop_start", shim_pa_threaded_mainloop_start },
    { "pa_threaded_mainloop_stop", shim_pa_threaded_mainloop_stop },
    { "pa_threaded_mainloop_wait", shim_pa_threaded_mainloop_wait },
    { "pa_threaded_mainloop_signal", shim_pa_threaded_mainloop_signal },
    { "pa_context_new", shim_pa_context_new },
    { "pa_context_unref", shim_pa_context_unref },
    { "pa_context_set_state_callback", shim_pa_context_set_state_callback },
    { "pa_context_set_event_callback", shim_pa_context_set_event_callback },
    { "pa_context_connect", shim_pa_context_connect },
    { "pa_context_disconnect", shim_pa_context_disconnect },
    { "pa_context_get_state", shim_pa_context_get_state },
    { "pa_context_get_server_info", shim_pa_context_get_server_info },
    { "pa_context_get_sink_info_list", shim_pa_context_get_sink_info_list },
    { "pa_operation_get_state", shim_pa_operation_get_state },
    { "pa_operation_unref", shim_pa_operation_unref },
    { "pa_sample_spec_valid", shim_pa_sample_spec_valid },
    { "pa_channel_map_valid", shim_pa_channel_map_valid },
    { "pa_strerror", shim_pa_strerror },
    { "pa_stream_new", shim_pa_stream_new },
    { "pa_stream_unref", shim_pa_stream_unref },
    { "pa_stream_set_state_callback", shim_pa_stream_set_state_callback },
    { "pa_stream_set_write_callback", shim_pa_stream_set_write_callback },
    { "pa_stream_set_underflow_callback", shim_pa_stream_set_underflow_callback },
    { "pa_stream_set_overflow_callback", shim_pa_stream_set_overflow_callback },
    { "pa_stream_connect_playback", shim_pa_stream_connect_playback },
    { "pa_stream_disconnect", shim_pa_stream_disconnect },
    { "pa_stream_get_state", shim_pa_stream_get_state },
    { "pa_stream_cork", shim_pa_stream_cork },
    { "pa_stream_is_corked", shim_pa_stream_is_corked },
    { "pa_stream_flush", shim_pa_stream_flush },
    { "pa_stream_drain", shim_pa_stream_drain },
    { "pa_stream_get_buffer_attr", shim_pa_stream_get_buffer_attr },
    { "pa_stream_writable_size", shim_pa_stream_writable_size },
    { "pa_stream_begin_write", shim_pa_stream_begin_write },
    { "pa_stream_cancel_write", shim_pa_stream_cancel_write },
    { "pa_stream_write", shim_pa_stream_write },
    { NULL, NULL }
};

void *bg3_pulse_dlopen(void) {
    return (void *)0x50554C53ULL;
}

uint64_t bg3_pulse_dlsym(const char *name) {
    if (!name) return 0;
    for (int i = 0; k_pa_syms[i].name; i++) {
        if (strcmp(k_pa_syms[i].name, name) == 0) {
            return bg3_register_trampoline(k_pa_syms[i].name, k_pa_syms[i].fn);
        }
    }
    LOGW("Unmapped libpulse symbol: %s", name);
    return 0;
}
