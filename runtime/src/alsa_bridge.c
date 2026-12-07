#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BG3ALSA", __VA_ARGS__)
#else
#define LOGI(...) do { fprintf(stderr, "[alsa] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#endif

/* ============================================================================
 * Clean-room ALSA (libasound.so.2) -> Android AAudio MMAP Audio Bridge
 *
 * Wwise tries dlopen("libpulse.so.0") first (we return NULL) and falls back to
 * dlopen("libasound.so.2"), calling ~33 snd_pcm_* functions at 48 kHz stereo.
 * We pace writes to wall-clock 48 kHz and stream straight into AAudio MMAP!
 * ============================================================================ */

typedef struct Bg3AlsaPcm {
    unsigned int rate;
    unsigned int channels;
    int format; /* 2 = S16_LE, 14 = FLOAT_LE */
    unsigned long period_frames;
    unsigned long buffer_frames;
    int started;
    uint64_t next_deadline_ns;
    float conv_buf[4096 * 8];
} Bg3AlsaPcm;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int32_t shim_snd_pcm_open(SeCpu *c) {
    Bg3AlsaPcm **out = (Bg3AlsaPcm **)(uintptr_t)SYSV_ARG0(c);
    const char *name = (const char *)(uintptr_t)SYSV_ARG1(c);
    Bg3AlsaPcm *p = (Bg3AlsaPcm *)calloc(1, sizeof(Bg3AlsaPcm));
    if (!p) return sysv_ret(c, (uint64_t)-12);
    p->rate = 48000;
    p->channels = 2;
    p->format = 14; /* SND_PCM_FORMAT_FLOAT_LE */
    p->period_frames = 512;
    p->buffer_frames = 2048;
    if (out) *out = p;
    LOGI("snd_pcm_open(%s) -> %p", name ? name : "default", (void *)p);
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_close(SeCpu *c) {
    Bg3AlsaPcm *p = (Bg3AlsaPcm *)(uintptr_t)SYSV_ARG0(c);
    bg3_android_audio_shutdown();
    free(p);
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params_malloc(SeCpu *c) {
    void **out = (void **)(uintptr_t)SYSV_ARG0(c);
    if (out) *out = calloc(1, 256);
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params_free(SeCpu *c) {
    free((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret_void(c);
}
static int32_t shim_snd_pcm_hw_params_sizeof(SeCpu *c) { return sysv_ret(c, 256); }
static int32_t shim_snd_pcm_sw_params_sizeof(SeCpu *c) { return sysv_ret(c, 128); }
static int32_t shim_snd_pcm_hw_params_any(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_snd_pcm_hw_params_set_access(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_snd_pcm_hw_params_set_format(SeCpu *c) {
    Bg3AlsaPcm *p = (Bg3AlsaPcm *)(uintptr_t)SYSV_ARG0(c);
    if (p) p->format = (int)SYSV_ARG2(c);
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params_set_channels(SeCpu *c) {
    Bg3AlsaPcm *p = (Bg3AlsaPcm *)(uintptr_t)SYSV_ARG0(c);
    if (p) p->channels = (unsigned int)SYSV_ARG2(c);
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params_set_rate_near(SeCpu *c) {
    Bg3AlsaPcm *p = (Bg3AlsaPcm *)(uintptr_t)SYSV_ARG0(c);
    unsigned int *rate = (unsigned int *)(uintptr_t)SYSV_ARG2(c);
    if (p && rate && *rate > 0) p->rate = *rate;
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params_set_rate(SeCpu *c) {
    Bg3AlsaPcm *p = (Bg3AlsaPcm *)(uintptr_t)SYSV_ARG0(c);
    if (p) p->rate = (unsigned int)SYSV_ARG2(c);
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params_set_period_size_near(SeCpu *c) {
    Bg3AlsaPcm *p = (Bg3AlsaPcm *)(uintptr_t)SYSV_ARG0(c);
    unsigned long *val = (unsigned long *)(uintptr_t)SYSV_ARG2(c);
    if (p && val && *val > 0) p->period_frames = *val;
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params_set_buffer_size_near(SeCpu *c) {
    Bg3AlsaPcm *p = (Bg3AlsaPcm *)(uintptr_t)SYSV_ARG0(c);
    unsigned long *val = (unsigned long *)(uintptr_t)SYSV_ARG2(c);
    if (p && val && *val > 0) p->buffer_frames = *val;
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params_get_period_size(SeCpu *c) {
    unsigned long *val = (unsigned long *)(uintptr_t)SYSV_ARG1(c);
    if (val) *val = 512;
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params_get_buffer_size(SeCpu *c) {
    unsigned long *val = (unsigned long *)(uintptr_t)SYSV_ARG1(c);
    if (val) *val = 2048;
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params_get_channels_max(SeCpu *c) {
    unsigned int *val = (unsigned int *)(uintptr_t)SYSV_ARG1(c);
    if (val) *val = 2; /* Stereo output on Odin 3 */
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params_get_channels_min(SeCpu *c) {
    unsigned int *val = (unsigned int *)(uintptr_t)SYSV_ARG1(c);
    if (val) *val = 2;
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_hw_params(SeCpu *c) {
    Bg3AlsaPcm *p = (Bg3AlsaPcm *)(uintptr_t)SYSV_ARG0(c);
    if (p) {
        LOGI("snd_pcm_hw_params: rate=%u ch=%u fmt=%d period=%lu buf=%lu",
             p->rate, p->channels, p->format, p->period_frames, p->buffer_frames);
        bg3_android_audio_init((int)p->rate, (int)(p->channels ? p->channels : 2));
        p->next_deadline_ns = now_ns();
    }
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_prepare(SeCpu *c) {
    Bg3AlsaPcm *p = (Bg3AlsaPcm *)(uintptr_t)SYSV_ARG0(c);
    if (p) { p->started = 1; p->next_deadline_ns = now_ns(); }
    return sysv_ret(c, 0);
}
static int32_t shim_snd_pcm_writei(SeCpu *c) {
    Bg3AlsaPcm *p = (Bg3AlsaPcm *)(uintptr_t)SYSV_ARG0(c);
    const void *buf = (const void *)(uintptr_t)SYSV_ARG1(c);
    unsigned long frames = (unsigned long)SYSV_ARG2(c);
    if (!p || !buf || frames == 0) return sysv_ret(c, 0);

    unsigned int ch = p->channels ? p->channels : 2;
    unsigned long chunk = frames > 4096 ? 4096 : frames;
    if (p->format == 2) {
        /* SND_PCM_FORMAT_S16_LE -> float32 stereo */
        const int16_t *s16 = (const int16_t *)buf;
        for (unsigned long i = 0; i < chunk; i++) {
            p->conv_buf[i * 2 + 0] = (float)s16[i * ch + 0] * (1.0f / 32768.0f);
            p->conv_buf[i * 2 + 1] = (float)s16[i * ch + (ch > 1 ? 1 : 0)] * (1.0f / 32768.0f);
        }
        bg3_android_audio_write(p->conv_buf, (int)chunk);
    } else if (ch == 2) {
        bg3_android_audio_write((const float *)buf, (int)chunk);
    } else {
        const float *fp = (const float *)buf;
        for (unsigned long i = 0; i < chunk; i++) {
            p->conv_buf[i * 2 + 0] = fp[i * ch + 0];
            p->conv_buf[i * 2 + 1] = fp[i * ch + (ch > 1 ? 1 : 0)];
        }
        bg3_android_audio_write(p->conv_buf, (int)chunk);
    }

    /* Pace Wwise mixer thread to real time so it never busy-spins. */
    uint64_t dur_ns = (uint64_t)chunk * 1000000000ULL / (p->rate ? p->rate : 48000);
    uint64_t now = now_ns();
    if (p->next_deadline_ns < now) p->next_deadline_ns = now;
    p->next_deadline_ns += dur_ns;
    if (p->next_deadline_ns > now + dur_ns) {
        uint64_t sleep_ns = p->next_deadline_ns - now - dur_ns;
        if (sleep_ns > 0 && sleep_ns < 100000000ULL) {
            struct timespec ts = { 0, (long)sleep_ns };
            nanosleep(&ts, NULL);
        }
    }
    return sysv_ret(c, (uint64_t)chunk);
}
static int32_t shim_snd_pcm_avail_update(SeCpu *c) { return sysv_ret(c, 512); }
static int32_t shim_snd_pcm_wait(SeCpu *c) { return sysv_ret(c, 1); }
static int32_t shim_snd_pcm_state(SeCpu *c) { return sysv_ret(c, 3); /* SND_PCM_STATE_RUNNING */ }
static int32_t shim_snd_pcm_recover(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_snd_pcm_noop0(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_snd_strerror(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)"Success"); }

static const struct { const char *name; Bg3HostHandler fn; } g_alsa_syms[] = {
    { "snd_pcm_open", shim_snd_pcm_open },
    { "snd_pcm_close", shim_snd_pcm_close },
    { "snd_pcm_prepare", shim_snd_pcm_prepare },
    { "snd_pcm_start", shim_snd_pcm_prepare },
    { "snd_pcm_drop", shim_snd_pcm_noop0 },
    { "snd_pcm_drain", shim_snd_pcm_noop0 },
    { "snd_pcm_pause", shim_snd_pcm_noop0 },
    { "snd_pcm_resume", shim_snd_pcm_noop0 },
    { "snd_pcm_reset", shim_snd_pcm_noop0 },
    { "snd_pcm_recover", shim_snd_pcm_recover },
    { "snd_pcm_state", shim_snd_pcm_state },
    { "snd_pcm_wait", shim_snd_pcm_wait },
    { "snd_pcm_avail", shim_snd_pcm_avail_update },
    { "snd_pcm_avail_update", shim_snd_pcm_avail_update },
    { "snd_pcm_writei", shim_snd_pcm_writei },
    { "snd_pcm_hw_params_malloc", shim_snd_pcm_hw_params_malloc },
    { "snd_pcm_hw_params_free", shim_snd_pcm_hw_params_free },
    { "snd_pcm_hw_params_sizeof", shim_snd_pcm_hw_params_sizeof },
    { "snd_pcm_sw_params_sizeof", shim_snd_pcm_sw_params_sizeof },
    { "snd_pcm_sw_params_malloc", shim_snd_pcm_hw_params_malloc },
    { "snd_pcm_sw_params_free", shim_snd_pcm_hw_params_free },
    { "snd_pcm_hw_params_any", shim_snd_pcm_hw_params_any },
    { "snd_pcm_hw_params_set_access", shim_snd_pcm_hw_params_set_access },
    { "snd_pcm_hw_params_set_format", shim_snd_pcm_hw_params_set_format },
    { "snd_pcm_hw_params_set_channels", shim_snd_pcm_hw_params_set_channels },
    { "snd_pcm_hw_params_set_channels_near", shim_snd_pcm_hw_params_set_channels },
    { "snd_pcm_hw_params_get_channels_max", shim_snd_pcm_hw_params_get_channels_max },
    { "snd_pcm_hw_params_get_channels_min", shim_snd_pcm_hw_params_get_channels_min },
    { "snd_pcm_hw_params_set_rate", shim_snd_pcm_hw_params_set_rate },
    { "snd_pcm_hw_params_set_rate_near", shim_snd_pcm_hw_params_set_rate_near },
    { "snd_pcm_hw_params_set_rate_resample", shim_snd_pcm_noop0 },
    { "snd_pcm_hw_params_set_period_size", shim_snd_pcm_hw_params_set_period_size_near },
    { "snd_pcm_hw_params_set_period_size_near", shim_snd_pcm_hw_params_set_period_size_near },
    { "snd_pcm_hw_params_get_period_size", shim_snd_pcm_hw_params_get_period_size },
    { "snd_pcm_hw_params_set_periods_near", shim_snd_pcm_noop0 },
    { "snd_pcm_hw_params_set_buffer_size", shim_snd_pcm_hw_params_set_buffer_size_near },
    { "snd_pcm_hw_params_set_buffer_size_near", shim_snd_pcm_hw_params_set_buffer_size_near },
    { "snd_pcm_hw_params_get_buffer_size", shim_snd_pcm_hw_params_get_buffer_size },
    { "snd_pcm_hw_params", shim_snd_pcm_hw_params },
    { "snd_pcm_sw_params_current", shim_snd_pcm_noop0 },
    { "snd_pcm_sw_params_set_start_threshold", shim_snd_pcm_noop0 },
    { "snd_pcm_sw_params_set_avail_min", shim_snd_pcm_noop0 },
    { "snd_pcm_sw_params", shim_snd_pcm_noop0 },
    { "snd_strerror", shim_snd_strerror },
    { "snd_device_name_hint", shim_snd_pcm_noop0 },
    { "snd_device_name_free_hint", shim_snd_pcm_noop0 },
    { "snd_device_name_get_hint", shim_snd_pcm_noop0 },
    { "snd_lib_error_set_handler", shim_snd_pcm_noop0 },
    { NULL, NULL }
};

void *bg3_alsa_dlopen(void) {
    return (void *)0x414C5341ULL;
}

uint64_t bg3_alsa_dlsym(const char *name) {
    if (!name) return 0;
    for (int i = 0; g_alsa_syms[i].name; i++) {
        if (strcmp(g_alsa_syms[i].name, name) == 0) {
            return bg3_lookup_or_register_import(name);
        }
    }
    return bg3_lookup_or_register_import(name);
}

void bg3_register_alsa_shims(void) {
    for (int i = 0; g_alsa_syms[i].name; i++) {
        bg3_register_trampoline(g_alsa_syms[i].name, g_alsa_syms[i].fn);
    }
}
