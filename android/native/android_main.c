#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <aaudio/AAudio.h>
#include <android/log.h>
#include <android/native_window.h>
#include <android/native_window_jni.h>
#include <dlfcn.h>
#include <jni.h>
#include <malloc.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/system_properties.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BG3PORT", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "BG3PORT", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "BG3PORT", __VA_ARGS__)

/* Declared in sdl2_bridge.c */
extern void bg3_sdl_push_event(const void *ev56);
extern void bg3_sdl_set_window_size(int w, int h);
extern void bg3_sdl_set_mouse_state(int x, int y, uint32_t mask);

/* ============================================================================
 * Native Window & Surface State
 * ============================================================================ */

static ANativeWindow *g_window = NULL;
static int g_surf_w = 1280;
static int g_surf_h = 720;
static pthread_mutex_t g_win_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_game_running = 0;
static char g_crash_log_path[640] = "";
static char g_runtime_log_path[640] = "";

static void append_runtime_log(const char *line) {
    if (!g_runtime_log_path[0] || !line) return;
    FILE *f = fopen(g_runtime_log_path, "a");
    if (f) { fprintf(f, "%s\n", line); fclose(f); }
}

void *bg3_android_get_window(void) {
    pthread_mutex_lock(&g_win_lock);
    void *w = g_window;
    pthread_mutex_unlock(&g_win_lock);
    return w;
}

void bg3_android_get_surface_size(int *w, int *h) {
    pthread_mutex_lock(&g_win_lock);
    if (w) *w = g_surf_w;
    if (h) *h = g_surf_h;
    pthread_mutex_unlock(&g_win_lock);
}

/* ============================================================================
 * Lock-Free AAudio MMAP Low-Latency 48 kHz Stereo Sink
 * ============================================================================ */

#define AUDIO_RING_FRAMES 32768 /* power of 2, stereo = 65536 floats (~680ms max) */
#define AUDIO_RING_MASK   (AUDIO_RING_FRAMES - 1)

static float g_audio_ring[AUDIO_RING_FRAMES * 2];
static atomic_uint g_ring_w = 0;
static atomic_uint g_ring_r = 0;
static atomic_int g_audio_primed = 0;
static uint32_t g_audio_target_frames = 4096;
static AAudioStream *g_audio_stream = NULL;
static pthread_mutex_t g_audio_lock = PTHREAD_MUTEX_INITIALIZER;
static atomic_uint g_audio_underruns = 0;

static aaudio_data_callback_result_t aaudio_cb(AAudioStream *stream, void *userdata,
                                               void *audioData, int32_t numFrames) {
    (void)stream; (void)userdata;
    static __thread int prio_set = 0;
    if (!prio_set) {
        setpriority(PRIO_PROCESS, 0, -16);
        prio_set = 1;
    }

    float *out = (float *)audioData;
    uint32_t w = atomic_load_explicit(&g_ring_w, memory_order_acquire);
    uint32_t r = atomic_load_explicit(&g_ring_r, memory_order_relaxed);
    uint32_t avail = w - r;

    if (!atomic_load_explicit(&g_audio_primed, memory_order_relaxed)) {
        if (avail < g_audio_target_frames) {
            memset(out, 0, (size_t)numFrames * 2 * sizeof(float));
            return AAUDIO_CALLBACK_RESULT_CONTINUE;
        }
        atomic_store_explicit(&g_audio_primed, 1, memory_order_release);
    }

    uint32_t to_read = (uint32_t)numFrames;
    if (avail < to_read) {
        atomic_fetch_add_explicit(&g_audio_underruns, 1, memory_order_relaxed);
        to_read = avail;
    }
    for (uint32_t i = 0; i < to_read; i++) {
        uint32_t idx = (r + i) & AUDIO_RING_MASK;
        out[i * 2 + 0] = g_audio_ring[idx * 2 + 0];
        out[i * 2 + 1] = g_audio_ring[idx * 2 + 1];
    }
    if (to_read < (uint32_t)numFrames) {
        memset(out + to_read * 2, 0, (size_t)((uint32_t)numFrames - to_read) * 2 * sizeof(float));
    }
    atomic_store_explicit(&g_ring_r, r + to_read, memory_order_release);
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

void bg3_android_audio_init(int sample_rate, int channels) {
    (void)channels;
    pthread_mutex_lock(&g_audio_lock);
    if (g_audio_stream) {
        pthread_mutex_unlock(&g_audio_lock);
        return;
    }
    if (sample_rate <= 0) sample_rate = 48000;
    atomic_store(&g_ring_w, 0);
    atomic_store(&g_ring_r, 0);
    atomic_store(&g_audio_primed, 0);

    AAudioStreamBuilder *b = NULL;
    if (AAudio_createStreamBuilder(&b) != AAUDIO_OK || !b) {
        pthread_mutex_unlock(&g_audio_lock);
        return;
    }
    AAudioStreamBuilder_setDirection(b, AAUDIO_DIRECTION_OUTPUT);
    AAudioStreamBuilder_setSampleRate(b, sample_rate);
    AAudioStreamBuilder_setChannelCount(b, 2);
    AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_FLOAT);
    AAudioStreamBuilder_setSharingMode(b, AAUDIO_SHARING_MODE_SHARED);
    AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    AAudioStreamBuilder_setUsage(b, AAUDIO_USAGE_GAME);
    AAudioStreamBuilder_setDataCallback(b, aaudio_cb, NULL);

    aaudio_result_t r = AAudioStreamBuilder_openStream(b, &g_audio_stream);
    AAudioStreamBuilder_delete(b);
    if (r != AAUDIO_OK || !g_audio_stream) {
        LOGE("AAudio openStream failed: %d", r);
        g_audio_stream = NULL;
        pthread_mutex_unlock(&g_audio_lock);
        return;
    }
    int32_t burst = AAudioStream_getFramesPerBurst(g_audio_stream);
    int32_t dev_frames = AAudioStream_getBufferSizeInFrames(g_audio_stream);
    if (burst > 0) AAudioStream_setBufferSizeInFrames(g_audio_stream, burst * 4);
    uint32_t adaptive = (uint32_t)(dev_frames > 0 ? dev_frames * 3 : 4096);
    g_audio_target_frames = adaptive > 4096 ? adaptive : 4096;
    AAudioStream_requestStart(g_audio_stream);
    LOGI("AAudio MMAP started: rate=%d burst=%d target=%u perf=%d",
         AAudioStream_getSampleRate(g_audio_stream), burst, g_audio_target_frames,
         AAudioStream_getPerformanceMode(g_audio_stream));
    pthread_mutex_unlock(&g_audio_lock);
}

void bg3_android_audio_write(const float *interleaved, int frames) {
    if (!interleaved || frames <= 0) return;
    uint32_t w = atomic_load_explicit(&g_ring_w, memory_order_relaxed);
    uint32_t r = atomic_load_explicit(&g_ring_r, memory_order_acquire);
    uint32_t used = w - r;
    /* Cap queue latency gently to ~250ms so audio never drifts behind video. */
    uint32_t max_q = 12288;
    if (used >= max_q) return;
    uint32_t space = max_q - used;
    uint32_t n = (uint32_t)frames < space ? (uint32_t)frames : space;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t idx = (w + i) & AUDIO_RING_MASK;
        g_audio_ring[idx * 2 + 0] = interleaved[i * 2 + 0];
        g_audio_ring[idx * 2 + 1] = interleaved[i * 2 + 1];
    }
    atomic_store_explicit(&g_ring_w, w + n, memory_order_release);
}

uint32_t bg3_android_audio_writable_frames(void) {
    uint32_t w = atomic_load_explicit(&g_ring_w, memory_order_relaxed);
    uint32_t r = atomic_load_explicit(&g_ring_r, memory_order_acquire);
    uint32_t used = w - r;
    /* Keep ring target around 8192 frames (~170ms at 48 kHz) for smooth playback across level loads. */
    uint32_t cap = g_audio_target_frames + 4096;
    if (cap < 8192) cap = 8192;
    if (cap > 12288) cap = 12288;
    return (used < cap) ? (cap - used) : 0;
}

uint32_t bg3_android_audio_underruns(void) {
    return atomic_load_explicit(&g_audio_underruns, memory_order_relaxed);
}

void bg3_android_audio_shutdown(void) {
    pthread_mutex_lock(&g_audio_lock);
    if (g_audio_stream) {
        AAudioStream_requestStop(g_audio_stream);
        AAudioStream_close(g_audio_stream);
        g_audio_stream = NULL;
    }
    pthread_mutex_unlock(&g_audio_lock);
}

/* ============================================================================
 * Crash Handler (logcat + <userDir>/last_crash.log)
 * ============================================================================ */

static void android_crash_handler(int sig, siginfo_t *si, void *uctx) {
    ucontext_t *uc = (ucontext_t *)uctx;
#if defined(__aarch64__)
    size_t pc = (size_t)uc->uc_mcontext.pc;
#else
    size_t pc = 0;
#endif
    size_t off = 0;
    uint64_t gva = w64_jit_lookup_host_pc(pc, &off);
    Bg3ThreadState *ts = bg3_current_thread();
    const char *tn = ts ? bg3_tramp_name(ts->cpu.rip) : NULL;
    Dl_info dli;
    memset(&dli, 0, sizeof(dli));
    dladdr((void *)pc, &dli);
    char msg[960];
    int n = snprintf(msg, sizeof(msg),
             "[CRASH] sig=%d addr=%p host_pc=0x%zx (%s!%s+0x%zx) jit_guest_fn=0x%llx+0x%zx rip=0x%llx (%s) rdi=0x%llx rsi=0x%llx rdx=0x%llx rsp=0x%llx",
             sig, si->si_addr, pc,
             dli.dli_fname ? dli.dli_fname : "?",
             dli.dli_sname ? dli.dli_sname : "?",
             dli.dli_saddr ? (pc - (size_t)dli.dli_saddr) : 0,
             (unsigned long long)gva, off,
             ts ? (unsigned long long)ts->cpu.rip : 0ULL,
             tn ? tn : "guest",
             ts ? (unsigned long long)ts->cpu.r[R_RDI] : 0ULL,
             ts ? (unsigned long long)ts->cpu.r[R_RSI] : 0ULL,
             ts ? (unsigned long long)ts->cpu.r[R_RDX] : 0ULL,
             ts ? (unsigned long long)ts->cpu.r[R_RSP] : 0ULL);
    if (gva >= 0x100000000ULL && n > 0 && n < (int)sizeof(msg) - 80) {
        const uint8_t *gb = (const uint8_t *)(uintptr_t)gva;
        n += snprintf(msg + n, sizeof(msg) - (size_t)n, " x86=");
        for (int i = 0; i < 24 && n < (int)sizeof(msg) - 4; i++) {
            n += snprintf(msg + n, sizeof(msg) - (size_t)n, "%02x", gb[i]);
        }
    }
    if (ts && ts->cpu.r[R_RSP] >= 0x100000000ULL && n > 0 && n < (int)sizeof(msg) - 48) {
        uint64_t ra0 = *(const uint64_t *)(uintptr_t)ts->cpu.r[R_RSP];
        n += snprintf(msg + n, sizeof(msg) - (size_t)n, " [rsp]=0x%llx", (unsigned long long)ra0);
    }
    LOGE("%s", msg);
    if (g_crash_log_path[0]) {
        FILE *f = fopen(g_crash_log_path, "w");
        if (f) { fprintf(f, "%s\n", msg); fclose(f); }
    }
    _exit(128 + sig);
}

/* ============================================================================
 * Engine Thread & JNI Entrypoints
 * ============================================================================ */

typedef struct LaunchParams {
    char game_dir[512];
    char user_dir[512];
} LaunchParams;

static void *bg3_engine_thread(void *opaque) {
    LaunchParams *lp = (LaunchParams *)opaque;
    char bin_dir[640], cache_dir[640], exe_arg[640];
    snprintf(bin_dir, sizeof(bin_dir), "%s/bin", lp->game_dir);
    snprintf(cache_dir, sizeof(cache_dir), "%s/jit_cache", lp->user_dir);
    snprintf(exe_arg, sizeof(exe_arg), "%s/bg3", bin_dir);
    snprintf(g_crash_log_path, sizeof(g_crash_log_path), "%s/last_crash.log", lp->user_dir);
    snprintf(g_runtime_log_path, sizeof(g_runtime_log_path), "%s/runtime.log", lp->user_dir);
    setenv("BG3_USER_DIR", lp->user_dir, 1);
    {
        FILE *rf = fopen(g_runtime_log_path, "w");
        if (rf) {
            fprintf(rf, "[bg3] Starting Clean-Room Lazy JIT: game=%s user=%s res_cap=%dx%d\n",
                    lp->game_dir, lp->user_dir, g_bg3_max_width, g_bg3_max_height);
            fclose(rf);
        }
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = android_crash_handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGABRT, &sa, NULL);

    LOGI("Starting BG3 Clean-Room Lazy JIT: game=%s user=%s res_cap=%dx%d low_ram=%d phys=%lluMB",
         lp->game_dir, lp->user_dir, g_bg3_max_width, g_bg3_max_height,
         bg3_is_low_ram(), (unsigned long long)bg3_phys_ram_mb());

    if (bg3_is_low_ram()) {
#ifdef M_DECAY_TIME
        /* Tell Android Scudo allocator to purge freed pages immediately on 8 GB devices. */
        mallopt(M_DECAY_TIME, 1);
#endif
    }

    if (bg3_elf_load_all(bin_dir, cache_dir) != 0) {
        LOGE("bg3_elf_load_all failed for %s", bin_dir);
        free(lp);
        g_game_running = 0;
        return NULL;
    }

    char *argv[] = { exe_arg, "--no-crash-reporter", NULL };
    int rc = bg3_elf_run_main(lp->game_dir, lp->user_dir, 2, argv);
    LOGI("bg3_elf_run_main finished with rc=%d", rc);
    {
        char done_line[96];
        snprintf(done_line, sizeof(done_line), "[bg3] exited rc=%d audio_underruns=%u", rc, bg3_android_audio_underruns());
        append_runtime_log(done_line);
    }
    bg3_android_audio_shutdown();
    free(lp);
    g_game_running = 0;
    return NULL;
}

static uint32_t sdl_ticks_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint32_t)(ts.tv_sec * 1000ULL + ts.tv_nsec / 1000000ULL);
}

JNIEXPORT void JNICALL Java_ch_plum_bg3_Bg3Activity_nativeStart(
        JNIEnv *env, jclass cls, jstring jGameDir, jstring jUserDir,
        jint maxW, jint maxH, jobject jSurface) {
    (void)cls;
    pthread_mutex_lock(&g_win_lock);
    if (g_window) {
        ANativeWindow_release(g_window);
        g_window = NULL;
    }
    if (jSurface) {
        g_window = ANativeWindow_fromSurface(env, jSurface);
        if (g_window) {
            g_surf_w = ANativeWindow_getWidth(g_window);
            g_surf_h = ANativeWindow_getHeight(g_window);
        }
    }
    g_bg3_max_width = maxW;
    g_bg3_max_height = maxH;
    bg3_sdl_set_window_size(g_surf_w, g_surf_h);
    int already = g_game_running;
    g_game_running = 1;
    pthread_mutex_unlock(&g_win_lock);

    if (already) return;

    g_bg3_should_quit = 0;
    {
        char prop_env[PROP_VALUE_MAX];
        memset(prop_env, 0, sizeof(prop_env));
        int plen = __system_property_get("debug.bg3.env", prop_env);
        if (plen > 0) {
            LOGI("debug.bg3.env=%s", prop_env);
            char *savep = NULL;
            for (char *tok = strtok_r(prop_env, ";, ", &savep); tok; tok = strtok_r(NULL, ";, ", &savep)) {
                char *eq = strchr(tok, '=');
                if (eq && eq > tok) {
                    *eq = '\0';
                    setenv(tok, eq + 1, 1);
                    LOGI("prop env %s=%s", tok, eq + 1);
                }
            }
        }
    }
    LaunchParams *lp = (LaunchParams *)calloc(1, sizeof(LaunchParams));
    const char *gd = (*env)->GetStringUTFChars(env, jGameDir, NULL);
    const char *ud = (*env)->GetStringUTFChars(env, jUserDir, NULL);
    snprintf(lp->game_dir, sizeof(lp->game_dir), "%s", gd ? gd : "");
    snprintf(lp->user_dir, sizeof(lp->user_dir), "%s", ud ? ud : "");
    if (gd) (*env)->ReleaseStringUTFChars(env, jGameDir, gd);
    if (ud) (*env)->ReleaseStringUTFChars(env, jUserDir, ud);

    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8 * 1024 * 1024);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_create(&th, &attr, bg3_engine_thread, lp);
    pthread_attr_destroy(&attr);
}

JNIEXPORT void JNICALL Java_ch_plum_bg3_Bg3Activity_nativeSurfaceChanged(
        JNIEnv *env, jclass cls, jobject jSurface, jint w, jint h) {
    (void)cls;
    pthread_mutex_lock(&g_win_lock);
    if (g_window) ANativeWindow_release(g_window);
    g_window = jSurface ? ANativeWindow_fromSurface(env, jSurface) : NULL;
    if (w > 0 && h > 0) {
        g_surf_w = w;
        g_surf_h = h;
        bg3_sdl_set_window_size(w, h);
    }
    pthread_mutex_unlock(&g_win_lock);
}

JNIEXPORT void JNICALL Java_ch_plum_bg3_Bg3Activity_nativeSurfaceDestroyed(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    pthread_mutex_lock(&g_win_lock);
    if (g_window) {
        ANativeWindow_release(g_window);
        g_window = NULL;
    }
    pthread_mutex_unlock(&g_win_lock);
}

JNIEXPORT void JNICALL Java_ch_plum_bg3_Bg3Activity_nativeStop(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    g_bg3_should_quit = 1;
}

JNIEXPORT void JNICALL Java_ch_plum_bg3_Bg3Activity_nativeSetEnv(JNIEnv *env, jclass cls, jstring k, jstring v) {
    (void)cls;
    if (!k) return;
    const char *ks = (*env)->GetStringUTFChars(env, k, NULL);
    const char *vs = v ? (*env)->GetStringUTFChars(env, v, NULL) : "";
    if (ks && *ks) {
        setenv(ks, vs ? vs : "", 1);
        LOGI("env %s=%s", ks, vs ? vs : "");
    }
    if (ks) (*env)->ReleaseStringUTFChars(env, k, ks);
    if (v && vs) (*env)->ReleaseStringUTFChars(env, v, vs);
}

/* Push SDL2 Controller Button event (SDL_CONTROLLERBUTTONDOWN=0x651, UP=0x652). */
JNIEXPORT void JNICALL Java_ch_plum_bg3_Bg3Activity_nativeControllerButton(
        JNIEnv *env, jclass cls, jint button, jboolean down) {
    (void)env; (void)cls;
    uint8_t ev[56];
    memset(ev, 0, sizeof(ev));
    uint32_t type = down ? 0x651u : 0x652u;
    uint32_t ts = sdl_ticks_ms();
    int32_t which = 1; /* Matches SDL_JoystickInstanceID() == 1 */
    memcpy(ev + 0, &type, 4);
    memcpy(ev + 4, &ts, 4);
    memcpy(ev + 8, &which, 4);
    ev[12] = (uint8_t)button;
    ev[13] = down ? 1 : 0;
    static int pad_log = 0;
    if (pad_log < 16) {
        pad_log++;
        LOGI("Controller button=%d down=%d (which=%d)", (int)button, (int)down, which);
    }
    bg3_sdl_push_event(ev);
}

/* Push SDL2 Controller Axis event (SDL_CONTROLLERAXISMOTION=0x650). */
JNIEXPORT void JNICALL Java_ch_plum_bg3_Bg3Activity_nativeControllerAxis(
        JNIEnv *env, jclass cls, jint axis, jint value16) {
    (void)env; (void)cls;
    uint8_t ev[56];
    memset(ev, 0, sizeof(ev));
    uint32_t type = 0x650u;
    uint32_t ts = sdl_ticks_ms();
    int32_t which = 1; /* Matches SDL_JoystickInstanceID() == 1 */
    int16_t v = (int16_t)value16;
    memcpy(ev + 0, &type, 4);
    memcpy(ev + 4, &ts, 4);
    memcpy(ev + 8, &which, 4);
    ev[12] = (uint8_t)axis;
    memcpy(ev + 16, &v, 2);
    bg3_sdl_push_event(ev);
}

/* Push SDL2 Mouse motion / button event. */
JNIEXPORT void JNICALL Java_ch_plum_bg3_Bg3Activity_nativeMouseEvent(
        JNIEnv *env, jclass cls, jint x, jint y, jint button, jboolean down, jboolean isMotion) {
    (void)env; (void)cls;
    static uint32_t cur_mask = 0;
    static int prev_x = -1, prev_y = -1;
    int xrel = (prev_x >= 0) ? (x - prev_x) : 0;
    int yrel = (prev_y >= 0) ? (y - prev_y) : 0;
    prev_x = x;
    prev_y = y;
    if (!isMotion && button >= 1 && button <= 3) {
        if (down) cur_mask |= (1u << (button - 1));
        else cur_mask &= ~(1u << (button - 1));
    }
    bg3_sdl_set_mouse_state(x, y, cur_mask);

    uint8_t ev[56];
    memset(ev, 0, sizeof(ev));
    uint32_t ts = sdl_ticks_ms();
    uint32_t win_id = 1;
    uint32_t which = 0;
    if (isMotion) {
        uint32_t type = 0x400u; /* SDL_MOUSEMOTION */
        memcpy(ev + 0, &type, 4);
        memcpy(ev + 4, &ts, 4);
        memcpy(ev + 8, &win_id, 4);
        memcpy(ev + 12, &which, 4);
        memcpy(ev + 16, &cur_mask, 4);
        memcpy(ev + 20, &x, 4);
        memcpy(ev + 24, &y, 4);
        memcpy(ev + 28, &xrel, 4);
        memcpy(ev + 32, &yrel, 4);
    } else {
        uint32_t type = down ? 0x401u : 0x402u; /* SDL_MOUSEBUTTONDOWN / UP */
        memcpy(ev + 0, &type, 4);
        memcpy(ev + 4, &ts, 4);
        memcpy(ev + 8, &win_id, 4);
        memcpy(ev + 12, &which, 4);
        ev[16] = (uint8_t)button;
        ev[17] = down ? 1 : 0;
        ev[18] = 1; /* clicks */
        memcpy(ev + 20, &x, 4);
        memcpy(ev + 24, &y, 4);
    }
    bg3_sdl_push_event(ev);
}

/* Push SDL2 Key event (SDL_KEYDOWN=0x300, UP=0x301). */
JNIEXPORT void JNICALL Java_ch_plum_bg3_Bg3Activity_nativeKeyEvent(
        JNIEnv *env, jclass cls, jint scancode, jint keycode, jboolean down) {
    (void)env; (void)cls;
    uint8_t ev[56];
    memset(ev, 0, sizeof(ev));
    uint32_t type = down ? 0x300u : 0x301u;
    uint32_t ts = sdl_ticks_ms();
    uint32_t win_id = 1;
    memcpy(ev + 0, &type, 4);
    memcpy(ev + 4, &ts, 4);
    memcpy(ev + 8, &win_id, 4);
    ev[12] = down ? 1 : 0;
    memcpy(ev + 16, &scancode, 4);
    memcpy(ev + 20, &keycode, 4);
    bg3_sdl_push_event(ev);
}

JNIEXPORT void JNICALL Java_ch_plum_bg3_Bg3Activity_nativeTrimMemory(
        JNIEnv *env, jclass cls, jint level) {
    (void)env; (void)cls;
    LOGI("onTrimMemory(level=%d) -> reclaiming native heap & x86 .text pages", (int)level);
    bg3_reclaim_memory(level >= 10);
}
