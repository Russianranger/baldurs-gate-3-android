#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>

/* Headless Linux host platform stubs (Android replaces these in android_main.c). */
void *bg3_android_get_window(void) { return NULL; }
void bg3_android_get_surface_size(int *w, int *h) { if (w) *w = 1280; if (h) *h = 720; }
void bg3_android_audio_init(int sample_rate, int channels) {
    fprintf(stderr, "[host] audio_init rate=%d ch=%d\n", sample_rate, channels);
}
void bg3_android_audio_write(const float *interleaved, int frames) {
    (void)interleaved; (void)frames;
}
void bg3_android_audio_shutdown(void) {}

static void crash_handler(int sig, siginfo_t *si, void *uctx) {
    ucontext_t *uc = (ucontext_t *)uctx;
#if defined(__x86_64__)
    size_t pc = (size_t)uc->uc_mcontext.gregs[REG_RIP];
#elif defined(__aarch64__)
    size_t pc = (size_t)uc->uc_mcontext.pc;
#else
    size_t pc = 0;
#endif
    size_t off = 0;
    uint64_t gva = w64_jit_lookup_host_pc(pc, &off);
    Bg3ThreadState *ts = bg3_current_thread();
    const char *tn = ts ? bg3_tramp_name(ts->cpu.rip) : NULL;
    fprintf(stderr,
            "\n[CRASH] sig=%d addr=%p host_pc=0x%zx jit_guest_fn=0x%llx+0x%zx cpu_rip=0x%llx (%s) rdi=0x%llx rsi=0x%llx rdx=0x%llx rsp=0x%llx fs=0x%llx\n",
            sig, si->si_addr, pc, (unsigned long long)gva, off,
            ts ? (unsigned long long)ts->cpu.rip : 0ULL,
            tn ? tn : "guest",
            ts ? (unsigned long long)ts->cpu.r[R_RDI] : 0ULL,
            ts ? (unsigned long long)ts->cpu.r[R_RSI] : 0ULL,
            ts ? (unsigned long long)ts->cpu.r[R_RDX] : 0ULL,
            ts ? (unsigned long long)ts->cpu.r[R_RSP] : 0ULL,
            ts ? (unsigned long long)ts->fs_base : 0ULL);
    if (ts && ts->cpu.r[R_RSP] > 0x10000) {
        const uint64_t *sp = (const uint64_t *)(uintptr_t)ts->cpu.r[R_RSP];
        fprintf(stderr, "[CRASH] guest stack:");
        for (int i = 0; i < 16; i++) fprintf(stderr, " [%d]=0x%llx", i, (unsigned long long)sp[i]);
        fprintf(stderr, "\n");
    }
    _exit(128 + sig);
}

int main(int argc, char **argv) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = crash_handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGABRT, &sa, NULL);

    const char *game_dir = (argc > 1) ? argv[1] : "/bg3";
    const char *user_dir = (argc > 2) ? argv[2] : "/tmp/bg3_user";
    char bin_dir[640], cache_dir[640];
    snprintf(bin_dir, sizeof(bin_dir), "%s/bin", game_dir);
    snprintf(cache_dir, sizeof(cache_dir), "%s/jit_cache", user_dir);

    fprintf(stderr, "[host] Loading BG3 from %s (user_dir=%s)\n", game_dir, user_dir);
    if (bg3_elf_load_all(bin_dir, cache_dir) != 0) {
        fprintf(stderr, "[host] bg3_elf_load_all failed!\n");
        return 1;
    }

    char exe_arg[640];
    snprintf(exe_arg, sizeof(exe_arg), "%s/bg3", bin_dir);
    char *guest_argv[] = { exe_arg, "--no-crash-reporter", NULL };
    return bg3_elf_run_main(game_dir, user_dir, 2, guest_argv);
}
