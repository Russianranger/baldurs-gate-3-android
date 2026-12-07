#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BG3SDL", __VA_ARGS__)
#else
#define LOGI(...) do { fprintf(stderr, "[sdl2] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#endif

/* ============================================================================
 * Clean-room SDL2 ABI Bridge (all 71 SDL_* symbols imported by BG3 Linux x86-64)
 *
 * Returns SDL_SYSWM_X11 from SDL_GetWindowWMInfo so BG3 creates a Vulkan
 * surface via vkCreateXlibSurfaceKHR -> vk_bridge.c -> vkCreateAndroidSurfaceKHR!
 * ============================================================================ */

/* Exact SDL2 ABI structs (LP64 x86-64). */
typedef struct Bg3SDLDisplayMode {
    uint32_t format;
    int32_t w;
    int32_t h;
    int32_t refresh_rate;
    void *driverdata;
} Bg3SDLDisplayMode;

typedef struct Bg3SDLRect {
    int32_t x, y, w, h;
} Bg3SDLRect;

typedef struct Bg3SDLVersion {
    uint8_t major, minor, patch;
} Bg3SDLVersion;

typedef struct Bg3SDLSysWMInfo {
    Bg3SDLVersion version;
    uint8_t _pad0;
    int32_t subsystem; /* SDL_SYSWM_X11 = 2 */
    union {
        struct {
            void *display;
            uint64_t window;
        } x11;
        uint8_t dummy[64];
    } info;
} Bg3SDLSysWMInfo;

typedef struct Bg3SDLSurface {
    uint32_t flags;
    void *format;
    int32_t w, h;
    int32_t pitch;
    void *pixels;
    void *userdata;
    int32_t locked;
    void *list_blitmap;
    Bg3SDLRect clip_rect;
    void *map;
    int32_t refcount;
} Bg3SDLSurface;

/* SDL_Event is a 56-byte union in SDL2. */
typedef struct Bg3SDLEvent {
    uint32_t type;
    uint32_t timestamp;
    uint8_t data[48];
} Bg3SDLEvent;

#define EVENT_Q_CAP 512
static Bg3SDLEvent g_evq[EVENT_Q_CAP];
static int g_evq_head = 0, g_evq_tail = 0;
static pthread_mutex_t g_evq_lock = PTHREAD_MUTEX_INITIALIZER;

static int g_win_w = 1280;
static int g_win_h = 720;
static int g_win_id = 1;
static int g_win_created = 0;
static int g_mouse_x = 640, g_mouse_y = 360;
static uint32_t g_mouse_mask = 0;
static int g_text_input = 0;
static int g_cursor_shown = 1;
static int g_win_grab = 0;
static char g_clipboard[4096] = "";
static int g_controller_connected = 1; /* Expose virtual/hardware gamepad #0 by default */

void bg3_sdl_push_event(const void *ev56) {
    pthread_mutex_lock(&g_evq_lock);
    int next = (g_evq_head + 1) % EVENT_Q_CAP;
    if (next != g_evq_tail) {
        memcpy(&g_evq[g_evq_head], ev56, sizeof(Bg3SDLEvent));
        g_evq_head = next;
    }
    pthread_mutex_unlock(&g_evq_lock);
}

void bg3_sdl_set_window_size(int w, int h) {
    if (w > 0 && h > 0) {
        if (g_bg3_max_width > 0 && w > g_bg3_max_width) {
            double s = (double)g_bg3_max_width / (double)w;
            w = g_bg3_max_width;
            h = (int)((double)h * s);
        }
        g_win_w = w;
        g_win_h = h;
    }
}

void bg3_sdl_set_mouse_state(int x, int y, uint32_t mask) {
    g_mouse_x = x;
    g_mouse_y = y;
    g_mouse_mask = mask;
}

static void refresh_surface_dims(void) {
    int sw = 0, sh = 0;
    bg3_android_get_surface_size(&sw, &sh);
    if (sw > 0 && sh > 0) {
        bg3_sdl_set_window_size(sw, sh);
    }
}

static int g_controller_added_sent = 0;

static void maybe_emit_controller_added(uint32_t flags) {
    if ((flags & 0x2000u) && g_controller_connected && !g_controller_added_sent) {
        g_controller_added_sent = 1;
        Bg3SDLEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.type = 0x653u; /* SDL_CONTROLLERDEVICEADDED */
        bg3_sdl_push_event(&ev);
        LOGI("Emitted SDL_CONTROLLERDEVICEADDED (which=0)");
    }
}

static int32_t shim_SDL_Init(SeCpu *c) {
    uint32_t flags = (uint32_t)SYSV_ARG0(c);
    refresh_surface_dims();
    LOGI("SDL_Init(0x%x) display=%dx%d", flags, g_win_w, g_win_h);
    maybe_emit_controller_added(flags);
    return sysv_ret(c, 0);
}
static int32_t shim_SDL_InitSubSystem(SeCpu *c) {
    uint32_t flags = (uint32_t)SYSV_ARG0(c);
    maybe_emit_controller_added(flags);
    return sysv_ret(c, 0);
}
static int32_t shim_SDL_QuitSubSystem(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_SDL_SetHint(SeCpu *c) { return sysv_ret(c, 1); }
static int32_t shim_SDL_GetError(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)""); }
static int32_t shim_SDL_free(SeCpu *c) { free((void *)(uintptr_t)SYSV_ARG0(c)); return sysv_ret_void(c); }

static int32_t shim_SDL_GetNumVideoDisplays(SeCpu *c) { return sysv_ret(c, 1); }
static int32_t shim_SDL_GetDisplayName(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)"Odin3 Display"); }
static int32_t shim_SDL_GetDisplayBounds(SeCpu *c) {
    refresh_surface_dims();
    Bg3SDLRect *r = (Bg3SDLRect *)(uintptr_t)SYSV_ARG1(c);
    if (r) { r->x = 0; r->y = 0; r->w = g_win_w; r->h = g_win_h; }
    return sysv_ret(c, 0);
}
static int32_t shim_SDL_GetNumDisplayModes(SeCpu *c) { return sysv_ret(c, 1); }
static int32_t shim_SDL_GetDisplayMode(SeCpu *c) {
    refresh_surface_dims();
    Bg3SDLDisplayMode *m = (Bg3SDLDisplayMode *)(uintptr_t)SYSV_ARG2(c);
    if (m) {
        m->format = 0x16362004u; /* SDL_PIXELFORMAT_ARGB8888 */
        m->w = g_win_w;
        m->h = g_win_h;
        m->refresh_rate = 60;
        m->driverdata = NULL;
    }
    return sysv_ret(c, 0);
}
static int32_t shim_SDL_GetDesktopDisplayMode(SeCpu *c) {
    refresh_surface_dims();
    Bg3SDLDisplayMode *m = (Bg3SDLDisplayMode *)(uintptr_t)SYSV_ARG1(c);
    if (m) {
        m->format = 0x16362004u;
        m->w = g_win_w;
        m->h = g_win_h;
        m->refresh_rate = 60;
        m->driverdata = NULL;
    }
    return sysv_ret(c, 0);
}
static int32_t shim_SDL_GetClosestDisplayMode(SeCpu *c) {
    refresh_surface_dims();
    Bg3SDLDisplayMode *out = (Bg3SDLDisplayMode *)(uintptr_t)SYSV_ARG2(c);
    if (out) {
        out->format = 0x16362004u;
        out->w = g_win_w;
        out->h = g_win_h;
        out->refresh_rate = 60;
        out->driverdata = NULL;
    }
    return sysv_ret(c, (uint64_t)(uintptr_t)out);
}

static void push_window_event(uint8_t win_ev, int32_t d1, int32_t d2) {
    Bg3SDLEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.type = 0x200u; /* SDL_WINDOWEVENT */
    uint32_t wid = (uint32_t)g_win_id;
    memcpy(ev.data + 0, &wid, 4);
    ev.data[4] = win_ev;
    memcpy(ev.data + 8, &d1, 4);
    memcpy(ev.data + 12, &d2, 4);
    bg3_sdl_push_event(&ev);
}

static int32_t shim_SDL_CreateWindow(SeCpu *c) {
    const char *title = (const char *)(uintptr_t)SYSV_ARG0(c);
    int w = (int)SYSV_ARG3(c);
    int h = (int)SYSV_ARG4(c);
    refresh_surface_dims();
    g_win_created = 1;
    LOGI("SDL_CreateWindow(\"%s\", req=%dx%d -> actual=%dx%d)", title ? title : "", w, h, g_win_w, g_win_h);
    /* Notify BG3 that the window is shown, active, and focused (prevents 30-FPS unfocused throttling!). */
    push_window_event(1 /* SDL_WINDOWEVENT_SHOWN */, 0, 0);
    push_window_event(3 /* SDL_WINDOWEVENT_EXPOSED */, 0, 0);
    push_window_event(10 /* SDL_WINDOWEVENT_ENTER */, 0, 0);
    push_window_event(12 /* SDL_WINDOWEVENT_FOCUS_GAINED */, 0, 0);
    /* Re-emit controller attach once window exists in case initial queue was flushed. */
    if (g_controller_connected) {
        Bg3SDLEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.type = 0x653u; /* SDL_CONTROLLERDEVICEADDED (which = device index 0) */
        bg3_sdl_push_event(&ev);
    }
    return sysv_ret(c, 0x53444C5700000001ULL);
}
static int32_t shim_SDL_CreateWindowFrom(SeCpu *c) { return sysv_ret(c, 0x53444C5700000001ULL); }
static int32_t shim_SDL_DestroyWindow(SeCpu *c) { g_win_created = 0; return sysv_ret_void(c); }
static int32_t shim_SDL_GetWindowID(SeCpu *c) { return sysv_ret(c, (uint64_t)g_win_id); }
static int32_t shim_SDL_GetWindowDisplayIndex(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SDL_GetWindowFlags(SeCpu *c) {
    /* SDL_WINDOW_SHOWN | SDL_WINDOW_INPUT_FOCUS | SDL_WINDOW_MOUSE_FOCUS | SDL_WINDOW_VULKAN */
    return sysv_ret(c, 0x00000004ULL | 0x00000200ULL | 0x00000400ULL | 0x10000000ULL);
}
static int32_t shim_SDL_GetWindowSize(SeCpu *c) {
    refresh_surface_dims();
    int *w = (int *)(uintptr_t)SYSV_ARG1(c);
    int *h = (int *)(uintptr_t)SYSV_ARG2(c);
    if (w) *w = g_win_w;
    if (h) *h = g_win_h;
    return sysv_ret_void(c);
}
static int32_t shim_SDL_SetWindowSize(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_SDL_GetWindowPosition(SeCpu *c) {
    int *x = (int *)(uintptr_t)SYSV_ARG1(c);
    int *y = (int *)(uintptr_t)SYSV_ARG2(c);
    if (x) *x = 0;
    if (y) *y = 0;
    return sysv_ret_void(c);
}
static int32_t shim_SDL_SetWindowPosition(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_SDL_SetWindowTitle(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_SDL_SetWindowIcon(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_SDL_SetWindowDisplayMode(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SDL_SetWindowFullscreen(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SDL_SetWindowOpacity(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SDL_SetWindowGrab(SeCpu *c) { g_win_grab = (int)SYSV_ARG1(c); return sysv_ret_void(c); }
static int32_t shim_SDL_GetWindowGrab(SeCpu *c) { return sysv_ret(c, (uint64_t)g_win_grab); }
static int32_t shim_SDL_ShowWindow(SeCpu *c) {
    push_window_event(1 /* SHOWN */, 0, 0);
    push_window_event(12 /* FOCUS_GAINED */, 0, 0);
    return sysv_ret_void(c);
}
static int32_t shim_SDL_HideWindow(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_SDL_RaiseWindow(SeCpu *c) {
    push_window_event(12 /* FOCUS_GAINED */, 0, 0);
    return sysv_ret_void(c);
}
static int32_t shim_SDL_RestoreWindow(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_SDL_MinimizeWindow(SeCpu *c) { return sysv_ret_void(c); }

static int32_t shim_SDL_GetWindowWMInfo(SeCpu *c) {
    Bg3SDLSysWMInfo *info = (Bg3SDLSysWMInfo *)(uintptr_t)SYSV_ARG1(c);
    if (!info) return sysv_ret(c, 0);
    info->version.major = 2;
    info->version.minor = 30;
    info->version.patch = 0;
    info->subsystem = 2; /* SDL_SYSWM_X11 */
    info->info.x11.display = (void *)0x5831314400000001ULL;
    info->info.x11.window = 0x5831315700000001ULL;
    return sysv_ret(c, 1); /* SDL_TRUE */
}

static uint32_t g_last_down_ts_btn[32] = {0};
static uint32_t g_last_down_ts_key[256] = {0};

static int32_t shim_SDL_PollEvent(SeCpu *c) {
    Bg3SDLEvent *out = (Bg3SDLEvent *)(uintptr_t)SYSV_ARG0(c);
    if (g_bg3_should_quit) {
        if (out) {
            memset(out, 0, sizeof(*out));
            out->type = 0x100; /* SDL_QUIT */
        }
        return sysv_ret(c, 1);
    }
    pthread_mutex_lock(&g_evq_lock);
    if (g_evq_tail != g_evq_head) {
        Bg3SDLEvent *ev = &g_evq[g_evq_tail];
        /* Prevent same-frame DOWN+UP collapse (e.g. quick taps or adb input keyevent):
         * if a BUTTONUP/KEYUP arrives within 20ms of its DOWN, hold it for the next frame. */
        if (ev->type == 0x652u) { /* SDL_CONTROLLERBUTTONUP */
            uint8_t btn = ev->data[4];
            if (btn < 32 && g_last_down_ts_btn[btn] != 0) {
                uint32_t dt = ev->timestamp - g_last_down_ts_btn[btn];
                if (dt < 25) {
                    g_last_down_ts_btn[btn] = 0; /* deliver on next PollEvent loop */
                    pthread_mutex_unlock(&g_evq_lock);
                    return sysv_ret(c, 0);
                }
            }
        } else if (ev->type == 0x651u) { /* SDL_CONTROLLERBUTTONDOWN */
            uint8_t btn = ev->data[4];
            if (btn < 32) g_last_down_ts_btn[btn] = ev->timestamp ? ev->timestamp : 1;
        } else if (ev->type == 0x301u) { /* SDL_KEYUP */
            uint8_t sc = ev->data[8];
            if (g_last_down_ts_key[sc] != 0) {
                uint32_t dt = ev->timestamp - g_last_down_ts_key[sc];
                if (dt < 25) {
                    g_last_down_ts_key[sc] = 0;
                    pthread_mutex_unlock(&g_evq_lock);
                    return sysv_ret(c, 0);
                }
            }
        } else if (ev->type == 0x300u) { /* SDL_KEYDOWN */
            uint8_t sc = ev->data[8];
            g_last_down_ts_key[sc] = ev->timestamp ? ev->timestamp : 1;
        }
        if (out) *out = *ev;
        g_evq_tail = (g_evq_tail + 1) % EVENT_Q_CAP;
        pthread_mutex_unlock(&g_evq_lock);
        return sysv_ret(c, 1);
    }
    pthread_mutex_unlock(&g_evq_lock);
    return sysv_ret(c, 0);
}

static int32_t shim_SDL_GetMouseFocus(SeCpu *c) {
    return sysv_ret(c, g_win_created ? 0x53444C5700000001ULL : 0);
}
static int32_t shim_SDL_GetGlobalMouseState(SeCpu *c) {
    int *x = (int *)(uintptr_t)SYSV_ARG0(c);
    int *y = (int *)(uintptr_t)SYSV_ARG1(c);
    if (x) *x = g_mouse_x;
    if (y) *y = g_mouse_y;
    return sysv_ret(c, g_mouse_mask);
}
static int32_t shim_SDL_WarpMouseInWindow(SeCpu *c) {
    g_mouse_x = (int)SYSV_ARG1(c);
    g_mouse_y = (int)SYSV_ARG2(c);
    return sysv_ret_void(c);
}
static int32_t shim_SDL_ShowCursor(SeCpu *c) {
    int toggle = (int)SYSV_ARG0(c);
    if (toggle == 0 || toggle == 1) g_cursor_shown = toggle;
    return sysv_ret(c, (uint64_t)g_cursor_shown);
}
static int32_t shim_SDL_CreateSystemCursor(SeCpu *c) { return sysv_ret(c, 0x53444C4300000001ULL); }
static int32_t shim_SDL_CreateColorCursor(SeCpu *c) { return sysv_ret(c, 0x53444C4300000002ULL); }
static int32_t shim_SDL_GetDefaultCursor(SeCpu *c) { return sysv_ret(c, 0x53444C4300000001ULL); }
static int32_t shim_SDL_SetCursor(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_SDL_FreeCursor(SeCpu *c) { return sysv_ret_void(c); }

static int32_t shim_SDL_CreateRGBSurface(SeCpu *c) {
    int w = (int)SYSV_ARG1(c), h = (int)SYSV_ARG2(c), depth = (int)SYSV_ARG3(c);
    Bg3SDLSurface *s = (Bg3SDLSurface *)calloc(1, sizeof(Bg3SDLSurface));
    if (!s) return sysv_ret(c, 0);
    s->w = w; s->h = h; s->pitch = w * ((depth + 7) / 8);
    s->pixels = calloc(1, (size_t)(s->pitch > 0 && h > 0 ? s->pitch * h : 16));
    s->refcount = 1;
    return sysv_ret(c, (uint64_t)(uintptr_t)s);
}
static int32_t shim_SDL_CreateRGBSurfaceFrom(SeCpu *c) {
    void *px = (void *)(uintptr_t)SYSV_ARG0(c);
    int w = (int)SYSV_ARG1(c), h = (int)SYSV_ARG2(c), pitch = (int)SYSV_ARG4(c);
    Bg3SDLSurface *s = (Bg3SDLSurface *)calloc(1, sizeof(Bg3SDLSurface));
    if (!s) return sysv_ret(c, 0);
    s->w = w; s->h = h; s->pitch = pitch; s->pixels = px; s->flags = 1; s->refcount = 1;
    return sysv_ret(c, (uint64_t)(uintptr_t)s);
}
static int32_t shim_SDL_FreeSurface(SeCpu *c) {
    Bg3SDLSurface *s = (Bg3SDLSurface *)(uintptr_t)SYSV_ARG0(c);
    if (s) {
        if ((s->flags & 1) == 0) free(s->pixels);
        free(s);
    }
    return sysv_ret_void(c);
}
static int32_t shim_SDL_SetSurfaceBlendMode(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SDL_UpperBlitScaled(SeCpu *c) { return sysv_ret(c, 0); }

static int32_t shim_SDL_StartTextInput(SeCpu *c) { g_text_input = 1; return sysv_ret_void(c); }
static int32_t shim_SDL_StopTextInput(SeCpu *c) { g_text_input = 0; return sysv_ret_void(c); }
static int32_t shim_SDL_IsTextInputActive(SeCpu *c) { return sysv_ret(c, (uint64_t)g_text_input); }
static int32_t shim_SDL_HasClipboardText(SeCpu *c) { return sysv_ret(c, g_clipboard[0] != 0 ? 1 : 0); }
static int32_t shim_SDL_GetClipboardText(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strdup(g_clipboard)); }
static int32_t shim_SDL_SetClipboardText(SeCpu *c) {
    const char *s = (const char *)(uintptr_t)SYSV_ARG0(c);
    snprintf(g_clipboard, sizeof(g_clipboard), "%s", s ? s : "");
    return sysv_ret(c, 0);
}

/* GameController / Joystick (Odin 3 built-in Xbox-style gamepad = index 0) */
static int32_t shim_SDL_NumJoysticks(SeCpu *c) { return sysv_ret(c, (uint64_t)g_controller_connected); }
static int32_t shim_SDL_IsGameController(SeCpu *c) {
    int idx = (int)SYSV_ARG0(c);
    return sysv_ret(c, (idx == 0 && g_controller_connected) ? 1 : 0);
}
static int32_t shim_SDL_GameControllerOpen(SeCpu *c) {
    int idx = (int)SYSV_ARG0(c);
    uint64_t h = (idx == 0 && g_controller_connected) ? 0x53444C4700000001ULL : 0;
    static int logged = 0;
    if (!logged) {
        logged = 1;
        LOGI("SDL_GameControllerOpen(%d) -> 0x%llx", idx, (unsigned long long)h);
    }
    return sysv_ret(c, h);
}
static int32_t shim_SDL_GameControllerClose(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_SDL_GameControllerGetJoystick(SeCpu *c) { return sysv_ret(c, 0x53444C4A00000001ULL); }
static int32_t shim_SDL_GameControllerGetPlayerIndex(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SDL_JoystickGetPlayerIndex(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SDL_JoystickInstanceID(SeCpu *c) { return sysv_ret(c, 1); }
static int32_t shim_SDL_GameControllerGetType(SeCpu *c) { return sysv_ret(c, 2); /* SDL_CONTROLLER_TYPE_XBOXONE */ }
static int32_t shim_SDL_GameControllerGetSerial(SeCpu *c) {
    return sysv_ret(c, (uint64_t)(uintptr_t)"ODIN3-GAMEPAD-0001");
}
static int32_t shim_SDL_GameControllerHasLED(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SDL_GameControllerSetLED(SeCpu *c) { return sysv_ret(c, (uint64_t)-1); }
static int32_t shim_SDL_GameControllerHasRumble(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SDL_GameControllerRumble(SeCpu *c) { return sysv_ret(c, 0); }

void bg3_register_sdl2_shims(void) {
    bg3_register_trampoline("SDL_Init", shim_SDL_Init);
    bg3_register_trampoline("SDL_InitSubSystem", shim_SDL_InitSubSystem);
    bg3_register_trampoline("SDL_QuitSubSystem", shim_SDL_QuitSubSystem);
    bg3_register_trampoline("SDL_SetHint", shim_SDL_SetHint);
    bg3_register_trampoline("SDL_GetError", shim_SDL_GetError);
    bg3_register_trampoline("SDL_free", shim_SDL_free);

    bg3_register_trampoline("SDL_GetNumVideoDisplays", shim_SDL_GetNumVideoDisplays);
    bg3_register_trampoline("SDL_GetDisplayName", shim_SDL_GetDisplayName);
    bg3_register_trampoline("SDL_GetDisplayBounds", shim_SDL_GetDisplayBounds);
    bg3_register_trampoline("SDL_GetNumDisplayModes", shim_SDL_GetNumDisplayModes);
    bg3_register_trampoline("SDL_GetDisplayMode", shim_SDL_GetDisplayMode);
    bg3_register_trampoline("SDL_GetDesktopDisplayMode", shim_SDL_GetDesktopDisplayMode);
    bg3_register_trampoline("SDL_GetClosestDisplayMode", shim_SDL_GetClosestDisplayMode);

    bg3_register_trampoline("SDL_CreateWindow", shim_SDL_CreateWindow);
    bg3_register_trampoline("SDL_CreateWindowFrom", shim_SDL_CreateWindowFrom);
    bg3_register_trampoline("SDL_DestroyWindow", shim_SDL_DestroyWindow);
    bg3_register_trampoline("SDL_GetWindowID", shim_SDL_GetWindowID);
    bg3_register_trampoline("SDL_GetWindowDisplayIndex", shim_SDL_GetWindowDisplayIndex);
    bg3_register_trampoline("SDL_GetWindowFlags", shim_SDL_GetWindowFlags);
    bg3_register_trampoline("SDL_GetWindowSize", shim_SDL_GetWindowSize);
    bg3_register_trampoline("SDL_SetWindowSize", shim_SDL_SetWindowSize);
    bg3_register_trampoline("SDL_GetWindowPosition", shim_SDL_GetWindowPosition);
    bg3_register_trampoline("SDL_SetWindowPosition", shim_SDL_SetWindowPosition);
    bg3_register_trampoline("SDL_SetWindowTitle", shim_SDL_SetWindowTitle);
    bg3_register_trampoline("SDL_SetWindowIcon", shim_SDL_SetWindowIcon);
    bg3_register_trampoline("SDL_SetWindowDisplayMode", shim_SDL_SetWindowDisplayMode);
    bg3_register_trampoline("SDL_SetWindowFullscreen", shim_SDL_SetWindowFullscreen);
    bg3_register_trampoline("SDL_SetWindowOpacity", shim_SDL_SetWindowOpacity);
    bg3_register_trampoline("SDL_SetWindowGrab", shim_SDL_SetWindowGrab);
    bg3_register_trampoline("SDL_GetWindowGrab", shim_SDL_GetWindowGrab);
    bg3_register_trampoline("SDL_ShowWindow", shim_SDL_ShowWindow);
    bg3_register_trampoline("SDL_HideWindow", shim_SDL_HideWindow);
    bg3_register_trampoline("SDL_RaiseWindow", shim_SDL_RaiseWindow);
    bg3_register_trampoline("SDL_RestoreWindow", shim_SDL_RestoreWindow);
    bg3_register_trampoline("SDL_MinimizeWindow", shim_SDL_MinimizeWindow);
    bg3_register_trampoline("SDL_GetWindowWMInfo", shim_SDL_GetWindowWMInfo);

    bg3_register_trampoline("SDL_PollEvent", shim_SDL_PollEvent);
    bg3_register_trampoline("SDL_GetMouseFocus", shim_SDL_GetMouseFocus);
    bg3_register_trampoline("SDL_GetKeyboardFocus", shim_SDL_GetMouseFocus);
    bg3_register_trampoline("SDL_GetGlobalMouseState", shim_SDL_GetGlobalMouseState);
    bg3_register_trampoline("SDL_WarpMouseInWindow", shim_SDL_WarpMouseInWindow);
    bg3_register_trampoline("SDL_ShowCursor", shim_SDL_ShowCursor);
    bg3_register_trampoline("SDL_CreateSystemCursor", shim_SDL_CreateSystemCursor);
    bg3_register_trampoline("SDL_CreateColorCursor", shim_SDL_CreateColorCursor);
    bg3_register_trampoline("SDL_GetDefaultCursor", shim_SDL_GetDefaultCursor);
    bg3_register_trampoline("SDL_SetCursor", shim_SDL_SetCursor);
    bg3_register_trampoline("SDL_FreeCursor", shim_SDL_FreeCursor);

    bg3_register_trampoline("SDL_CreateRGBSurface", shim_SDL_CreateRGBSurface);
    bg3_register_trampoline("SDL_CreateRGBSurfaceFrom", shim_SDL_CreateRGBSurfaceFrom);
    bg3_register_trampoline("SDL_FreeSurface", shim_SDL_FreeSurface);
    bg3_register_trampoline("SDL_SetSurfaceBlendMode", shim_SDL_SetSurfaceBlendMode);
    bg3_register_trampoline("SDL_UpperBlitScaled", shim_SDL_UpperBlitScaled);

    bg3_register_trampoline("SDL_StartTextInput", shim_SDL_StartTextInput);
    bg3_register_trampoline("SDL_StopTextInput", shim_SDL_StopTextInput);
    bg3_register_trampoline("SDL_IsTextInputActive", shim_SDL_IsTextInputActive);
    bg3_register_trampoline("SDL_HasClipboardText", shim_SDL_HasClipboardText);
    bg3_register_trampoline("SDL_GetClipboardText", shim_SDL_GetClipboardText);
    bg3_register_trampoline("SDL_SetClipboardText", shim_SDL_SetClipboardText);

    bg3_register_trampoline("SDL_NumJoysticks", shim_SDL_NumJoysticks);
    bg3_register_trampoline("SDL_IsGameController", shim_SDL_IsGameController);
    bg3_register_trampoline("SDL_GameControllerOpen", shim_SDL_GameControllerOpen);
    bg3_register_trampoline("SDL_GameControllerClose", shim_SDL_GameControllerClose);
    bg3_register_trampoline("SDL_GameControllerGetJoystick", shim_SDL_GameControllerGetJoystick);
    bg3_register_trampoline("SDL_GameControllerGetPlayerIndex", shim_SDL_GameControllerGetPlayerIndex);
    bg3_register_trampoline("SDL_JoystickGetPlayerIndex", shim_SDL_JoystickGetPlayerIndex);
    bg3_register_trampoline("SDL_JoystickInstanceID", shim_SDL_JoystickInstanceID);
    bg3_register_trampoline("SDL_GameControllerGetType", shim_SDL_GameControllerGetType);
    bg3_register_trampoline("SDL_GameControllerGetSerial", shim_SDL_GameControllerGetSerial);
    bg3_register_trampoline("SDL_GameControllerHasLED", shim_SDL_GameControllerHasLED);
    bg3_register_trampoline("SDL_GameControllerSetLED", shim_SDL_GameControllerSetLED);
    bg3_register_trampoline("SDL_GameControllerHasRumble", shim_SDL_GameControllerHasRumble);
    bg3_register_trampoline("SDL_GameControllerRumble", shim_SDL_GameControllerRumble);
}
