#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <fenv.h>
#include <ifaddrs.h>
#include <locale.h>
#include <malloc.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <pwd.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/select.h>
#include <sys/sendfile.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#include <sys/time.h>
#include <sys/timerfd.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <wchar.h>
#include <wctype.h>

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BG3LIBC", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "BG3LIBC", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "BG3LIBC", __VA_ARGS__)
#else
#define LOGI(...) do { fprintf(stderr, "[libc] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define LOGW(...) do { fprintf(stderr, "[libc][WARN] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define LOGE(...) do { fprintf(stderr, "[libc][ERR] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#endif

extern char **environ;

/* ============================================================================
 * Data globals exposed via R_X86_64_GLOB_DAT
 * ============================================================================ */

static FILE *g_stdin_slot = NULL;
static FILE *g_stdout_slot = NULL;
static FILE *g_stderr_slot = NULL;

uint64_t bg3_resolve_data_import(const char *sym_name) {
    if (!g_stdin_slot) {
        g_stdin_slot = stdin;
        g_stdout_slot = stdout;
        g_stderr_slot = stderr;
    }
    if (strcmp(sym_name, "stdin") == 0)   return (uint64_t)(uintptr_t)&g_stdin_slot;
    if (strcmp(sym_name, "stdout") == 0)  return (uint64_t)(uintptr_t)&g_stdout_slot;
    if (strcmp(sym_name, "stderr") == 0)  return (uint64_t)(uintptr_t)&g_stderr_slot;
    if (strcmp(sym_name, "environ") == 0) return (uint64_t)(uintptr_t)&environ;
    return 0;
}

static inline void sync_errno(void) {
    Bg3ThreadState *ts = bg3_current_thread();
    if (ts) ts->guest_errno = errno;
}

/* ============================================================================
 * x86-64 glibc ABI Struct & Flag Translators
 * ============================================================================ */

typedef struct X86Stat64 {
    uint64_t st_dev;
    uint64_t st_ino;
    uint64_t st_nlink;
    uint32_t st_mode;
    uint32_t st_uid;
    uint32_t st_gid;
    uint32_t __pad0;
    uint64_t st_rdev;
    int64_t  st_size;
    int64_t  st_blksize;
    int64_t  st_blocks;
    int64_t  st_atim_sec;
    int64_t  st_atim_nsec;
    int64_t  st_mtim_sec;
    int64_t  st_mtim_nsec;
    int64_t  st_ctim_sec;
    int64_t  st_ctim_nsec;
    int64_t  __reserved[3];
} X86Stat64;

_Static_assert(sizeof(X86Stat64) == 144, "x86-64 struct stat64 must be 144 bytes");

static void fill_x86_stat64(X86Stat64 *dst, const struct stat *src) {
    memset(dst, 0, sizeof(*dst));
    dst->st_dev = (uint64_t)src->st_dev;
    dst->st_ino = (uint64_t)src->st_ino;
    dst->st_nlink = (uint64_t)src->st_nlink;
    dst->st_mode = (uint32_t)src->st_mode;
    dst->st_uid = (uint32_t)src->st_uid;
    dst->st_gid = (uint32_t)src->st_gid;
    dst->st_rdev = (uint64_t)src->st_rdev;
    dst->st_size = (int64_t)src->st_size;
    dst->st_blksize = (int64_t)src->st_blksize;
    dst->st_blocks = (int64_t)src->st_blocks;
    dst->st_atim_sec = (int64_t)src->st_atim.tv_sec;
    dst->st_atim_nsec = (int64_t)src->st_atim.tv_nsec;
    dst->st_mtim_sec = (int64_t)src->st_mtim.tv_sec;
    dst->st_mtim_nsec = (int64_t)src->st_mtim.tv_nsec;
    dst->st_ctim_sec = (int64_t)src->st_ctim.tv_sec;
    dst->st_ctim_nsec = (int64_t)src->st_ctim.tv_nsec;
}

static int x86_to_host_oflags(int xf) {
    int hf = xf & 3; /* O_RDONLY=0, O_WRONLY=1, O_RDWR=2 */
    if (xf & 0x000040) hf |= O_CREAT;
    if (xf & 0x000080) hf |= O_EXCL;
    if (xf & 0x000100) hf |= O_NOCTTY;
    if (xf & 0x000200) hf |= O_TRUNC;
    if (xf & 0x000400) hf |= O_APPEND;
    if (xf & 0x000800) hf |= O_NONBLOCK;
    if (xf & 0x001000) hf |= O_DSYNC;
#ifdef O_DIRECT
    if (xf & 0x004000) hf |= O_DIRECT;
#endif
    if (xf & 0x010000) hf |= O_DIRECTORY;
    if (xf & 0x020000) hf |= O_NOFOLLOW;
    if (xf & 0x080000) hf |= O_CLOEXEC;
    if (xf & 0x100000) hf |= O_SYNC;
    return hf;
}

/* ============================================================================
 * glibc ctype tables (exact little-endian _ISbit layout!)
 * ============================================================================ */

static uint16_t g_ctype_b_storage[384];
static int32_t g_ctype_tolower_storage[384];
static int32_t g_ctype_toupper_storage[384];
static const uint16_t *g_ctype_b_ptr = NULL;
static const int32_t *g_ctype_tolower_ptr = NULL;
static const int32_t *g_ctype_toupper_ptr = NULL;

static void init_glibc_ctype_tables(void) {
    if (g_ctype_b_ptr) return;
    for (int i = -128; i < 256; i++) {
        int idx = i + 128;
        g_ctype_tolower_storage[idx] = (i >= 'A' && i <= 'Z') ? (i + 32) : i;
        g_ctype_toupper_storage[idx] = (i >= 'a' && i <= 'z') ? (i - 32) : i;
        uint16_t m = 0;
        if (i >= 0 && i < 128) {
            if (isupper(i))  m |= 0x0100;
            if (islower(i))  m |= 0x0200;
            if (isalpha(i))  m |= 0x0400;
            if (isdigit(i))  m |= 0x0800;
            if (isxdigit(i)) m |= 0x1000;
            if (isspace(i))  m |= 0x2000;
            if (isprint(i))  m |= 0x4000;
            if (isgraph(i))  m |= 0x8000;
            if (isblank(i))  m |= 0x0001;
            if (iscntrl(i))  m |= 0x0002;
            if (ispunct(i))  m |= 0x0004;
            if (isalnum(i))  m |= 0x0008;
        }
        g_ctype_b_storage[idx] = m;
    }
    g_ctype_b_ptr = &g_ctype_b_storage[128];
    g_ctype_tolower_ptr = &g_ctype_tolower_storage[128];
    g_ctype_toupper_ptr = &g_ctype_toupper_storage[128];
}

static int32_t shim___ctype_b_loc(SeCpu *c) {
    init_glibc_ctype_tables();
    return sysv_ret(c, (uint64_t)(uintptr_t)&g_ctype_b_ptr);
}
static int32_t shim___ctype_tolower_loc(SeCpu *c) {
    init_glibc_ctype_tables();
    return sysv_ret(c, (uint64_t)(uintptr_t)&g_ctype_tolower_ptr);
}
static int32_t shim___ctype_toupper_loc(SeCpu *c) {
    init_glibc_ctype_tables();
    return sysv_ret(c, (uint64_t)(uintptr_t)&g_ctype_toupper_ptr);
}
static int32_t shim___ctype_get_mb_cur_max(SeCpu *c) { return sysv_ret(c, 4); }

/* ============================================================================
 * CRT / TLS / Exception Unwinding / Dynamic Linker Shims
 * ============================================================================ */

static int32_t shim___errno_location(SeCpu *c) {
    Bg3ThreadState *ts = bg3_current_thread();
    static int fallback_errno = 0;
    return sysv_ret(c, (uint64_t)(uintptr_t)(ts ? &ts->guest_errno : &fallback_errno));
}

static int32_t shim___libc_start_main(SeCpu *c) {
    uint64_t main_va = SYSV_ARG0(c);
    int argc = (int)SYSV_ARG1(c);
    char **argv = (char **)(uintptr_t)SYSV_ARG2(c);
    uint64_t init_va = SYSV_ARG3(c);
    LOGI("__libc_start_main: main=0x%llx argc=%d init=0x%llx",
         (unsigned long long)main_va, argc, (unsigned long long)init_va);
    if (init_va != 0) {
        bg3_call_guest(c, init_va, (uint64_t)argc, (uint64_t)(uintptr_t)argv,
                       (uint64_t)(uintptr_t)environ, 0, 0, 0);
    }
    uint64_t rc = bg3_call_guest(c, main_va, (uint64_t)argc, (uint64_t)(uintptr_t)argv,
                                 (uint64_t)(uintptr_t)environ, 0, 0, 0);
    LOGI("main() returned %lld", (long long)rc);
    c->r[R_RAX] = rc;
    c->error = SE_TRAP;
    return SE_TRAP;
}

typedef struct X86TlsIndex {
    uint64_t ti_module;
    uint64_t ti_offset;
} X86TlsIndex;

static int32_t shim___tls_get_addr(SeCpu *c) {
    const X86TlsIndex *ti = (const X86TlsIndex *)(uintptr_t)SYSV_ARG0(c);
    uint64_t src = 0;
    size_t fsz = 0, msz = 0, al = 16;
    bg3_tls_get_template(&src, &fsz, &msz, &al);
    if (al < 16) al = 16;
    size_t static_sz = (msz + al - 1) & ~(al - 1);
    uint64_t base = c->fs_base - static_sz;
    return sysv_ret(c, base + (ti ? ti->ti_offset : 0));
}

static int32_t shim___cxa_atexit(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim___cxa_finalize(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim___cxa_thread_atexit_impl(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim___register_atfork(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim___assert_fail(SeCpu *c) {
    const char *expr = (const char *)(uintptr_t)SYSV_ARG0(c);
    const char *file = (const char *)(uintptr_t)SYSV_ARG1(c);
    unsigned line = (unsigned)SYSV_ARG2(c);
    LOGE("GUEST ASSERT FAILED: %s (%s:%u)", expr ? expr : "?", file ? file : "?", line);
    c->error = SE_TRAP;
    return SE_TRAP;
}

typedef struct X86DlPhdrInfo {
    uint64_t dlpi_addr;
    const char *dlpi_name;
    const void *dlpi_phdr;
    uint16_t dlpi_phnum;
    uint16_t _pad[3];
    uint64_t dlpi_adds;
    uint64_t dlpi_subs;
    size_t dlpi_tls_modid;
    void *dlpi_tls_data;
} X86DlPhdrInfo;

static int32_t shim_dl_iterate_phdr(SeCpu *c) {
    uint64_t cb = SYSV_ARG0(c);
    uint64_t data = SYSV_ARG1(c);
    int n = bg3_elf_get_image_count();
    for (int i = 0; i < n; i++) {
        const Bg3ElfImage *img = bg3_elf_get_image(i);
        X86DlPhdrInfo info;
        memset(&info, 0, sizeof(info));
        info.dlpi_addr = img->base;
        info.dlpi_name = (i == 0) ? "" : img->name;
        info.dlpi_phdr = (const void *)(uintptr_t)img->phdr_va;
        info.dlpi_phnum = img->phnum;
        info.dlpi_adds = (uint64_t)n;
        uint64_t r = bg3_call_guest(c, cb, (uint64_t)(uintptr_t)&info, sizeof(info), data, 0, 0, 0);
        if ((int)r != 0) return sysv_ret(c, r);
    }
    return sysv_ret(c, 0);
}

typedef struct X86DlInfo {
    const char *dli_fname;
    void *dli_fbase;
    const char *dli_sname;
    void *dli_saddr;
} X86DlInfo;

static int32_t shim_dladdr(SeCpu *c) {
    uint64_t addr = SYSV_ARG0(c);
    X86DlInfo *out = (X86DlInfo *)(uintptr_t)SYSV_ARG1(c);
    if (!out) return sysv_ret(c, 0);
    memset(out, 0, sizeof(*out));
    int n = bg3_elf_get_image_count();
    for (int i = 0; i < n; i++) {
        const Bg3ElfImage *img = bg3_elf_get_image(i);
        if (addr >= img->base && addr < img->base + img->map_size) {
            out->dli_fname = img->path;
            out->dli_fbase = (void *)(uintptr_t)img->base;
            return sysv_ret(c, 1);
        }
    }
    return sysv_ret(c, 0);
}

#define DLHANDLE_VULKAN ((void *)0x564B0001ULL)
#define DLHANDLE_ALSA   ((void *)0x414C5341ULL)
#define DLHANDLE_PULSE  ((void *)0x50554C53ULL)
#define DLHANDLE_SELF   ((void *)0x53454C46ULL)
#define DLHANDLE_OSIRIS ((void *)0x4F534952ULL)
#define DLHANDLE_BINK   ((void *)0x42494E4BULL)
#define DLHANDLE_SDL2   ((void *)0x53444C32ULL)

static __thread const char *tls_dlerror_msg = NULL;

static int32_t shim_dlopen(SeCpu *c) {
    const char *name = (const char *)(uintptr_t)SYSV_ARG0(c);
    LOGI("dlopen(\"%s\")", name ? name : "NULL");
    tls_dlerror_msg = NULL;
    if (!name) return sysv_ret(c, (uint64_t)(uintptr_t)DLHANDLE_SELF);
    if (strstr(name, "libvulkan")) {
        void *h = bg3_vk_dlopen();
        if (!h) tls_dlerror_msg = "libvulkan not found";
        return sysv_ret(c, (uint64_t)(uintptr_t)h);
    }
    if (strstr(name, "libasound")) return sysv_ret(c, (uint64_t)(uintptr_t)bg3_alsa_dlopen());
    if (strstr(name, "libpulse"))  return sysv_ret(c, (uint64_t)(uintptr_t)bg3_pulse_dlopen());
    if (strstr(name, "libOsiris")) return sysv_ret(c, (uint64_t)(uintptr_t)DLHANDLE_OSIRIS);
    if (strstr(name, "libBink"))   return sysv_ret(c, (uint64_t)(uintptr_t)DLHANDLE_BINK);
    if (strstr(name, "libSDL2"))   return sysv_ret(c, (uint64_t)(uintptr_t)DLHANDLE_SDL2);
    tls_dlerror_msg = "library not found";
    return sysv_ret(c, 0);
}

static int32_t shim_dlsym(SeCpu *c) {
    void *h = (void *)(uintptr_t)SYSV_ARG0(c);
    const char *sym = (const char *)(uintptr_t)SYSV_ARG1(c);
    tls_dlerror_msg = NULL;
    if (!sym) { tls_dlerror_msg = "null symbol"; return sysv_ret(c, 0); }
    uint64_t res = 0;
    if (h == DLHANDLE_VULKAN) res = bg3_vk_dlsym(sym);
    else if (h == DLHANDLE_ALSA) res = bg3_alsa_dlsym(sym);
    else if (h == DLHANDLE_PULSE) res = bg3_pulse_dlsym(sym);
    else if (h == (void *)-1 /* RTLD_NEXT */) {
        res = bg3_find_registered_import(sym);
    } else if (h == DLHANDLE_OSIRIS || h == DLHANDLE_BINK || h == DLHANDLE_SELF || h == NULL) {
        res = bg3_elf_find_export(sym);
        if (!res) res = bg3_find_registered_import(sym);
    }
    if (!res && (h == DLHANDLE_SDL2 || strncmp(sym, "SDL_", 4) == 0)) {
        res = bg3_lookup_or_register_import(sym);
    }
    if (!res) {
        LOGW("dlsym(h=%p, \"%s\") -> NULL", h, sym);
        tls_dlerror_msg = "symbol not found";
    }
    return sysv_ret(c, res);
}
static int32_t shim_dlclose(SeCpu *c) { tls_dlerror_msg = NULL; return sysv_ret(c, 0); }
static int32_t shim_dlerror(SeCpu *c) {
    const char *m = tls_dlerror_msg;
    tls_dlerror_msg = NULL;
    return sysv_ret(c, (uint64_t)(uintptr_t)m);
}

/* ============================================================================
 * SysV Variadic printf / vsnprintf / sscanf Engine (works on x86-64 AND ARM64!)
 * ============================================================================ */

typedef struct X86VaList {
    uint32_t gp_offset;
    uint32_t fp_offset;
    uint8_t *overflow_arg_area;
    uint8_t *reg_save_area;
} X86VaList;

typedef struct ArgStream {
    int from_valist;
    /* Direct call mode */
    const SeCpu *cpu;
    int gp_idx;
    int fp_idx;
    int stk_idx;
    /* va_list mode */
    X86VaList va;
} ArgStream;

static uint64_t arg_next_gp(ArgStream *s) {
    if (!s->from_valist) {
        static const int gp_map[6] = { R_RDI, R_RSI, R_RDX, R_RCX, R_R8, R_R9 };
        if (s->gp_idx < 6) return s->cpu->r[gp_map[s->gp_idx++]];
        return sysv_stack_arg(s->cpu, s->stk_idx++);
    }
    if (s->va.gp_offset <= 40 && s->va.reg_save_area) {
        uint64_t v;
        memcpy(&v, s->va.reg_save_area + s->va.gp_offset, 8);
        s->va.gp_offset += 8;
        return v;
    }
    uint64_t v = 0;
    if (s->va.overflow_arg_area) {
        memcpy(&v, s->va.overflow_arg_area, 8);
        s->va.overflow_arg_area += 8;
    }
    return v;
}

static double arg_next_fp(ArgStream *s) {
    if (!s->from_valist) {
        if (s->fp_idx < 8) return sysv_farg_d(s->cpu, s->fp_idx++);
        uint64_t bits = sysv_stack_arg(s->cpu, s->stk_idx++);
        double d; memcpy(&d, &bits, 8);
        return d;
    }
    if (s->va.fp_offset <= 160 && s->va.reg_save_area) {
        double d;
        memcpy(&d, s->va.reg_save_area + s->va.fp_offset, 8);
        s->va.fp_offset += 16;
        return d;
    }
    double d = 0.0;
    if (s->va.overflow_arg_area) {
        memcpy(&d, s->va.overflow_arg_area, 8);
        s->va.overflow_arg_area += 8;
    }
    return d;
}

static int bg3_format_impl(char *out, size_t cap, const char *fmt, ArgStream *as) {
    size_t pos = 0;
    if (!fmt) fmt = "";
    const char *p = fmt;
    while (*p) {
        if (*p != '%') {
            if (pos + 1 < cap) out[pos] = *p;
            pos++;
            p++;
            continue;
        }
        const char *start = p++;
        if (*p == '%') {
            if (pos + 1 < cap) out[pos] = '%';
            pos++;
            p++;
            continue;
        }
        char spec[64];
        size_t slen = 0;
        spec[slen++] = '%';
        /* Flags */
        while (*p && strchr("-+ #0'", *p) && slen < 48) spec[slen++] = *p++;
        /* Width */
        int width = -1;
        if (*p == '*') {
            width = (int)arg_next_gp(as);
            slen += (size_t)snprintf(spec + slen, sizeof(spec) - slen, "%d", width);
            p++;
        } else {
            while (*p >= '0' && *p <= '9' && slen < 48) spec[slen++] = *p++;
        }
        /* Precision */
        if (*p == '.') {
            spec[slen++] = *p++;
            if (*p == '*') {
                int prec = (int)arg_next_gp(as);
                slen += (size_t)snprintf(spec + slen, sizeof(spec) - slen, "%d", prec);
                p++;
            } else {
                while (*p >= '0' && *p <= '9' && slen < 52) spec[slen++] = *p++;
            }
        }
        /* Length modifier */
        int is_l = 0, is_ll = 0, is_h = 0, is_hh = 0, is_z = 0, is_L = 0;
        if (*p == 'l') {
            spec[slen++] = *p++;
            if (*p == 'l') { spec[slen++] = *p++; is_ll = 1; } else is_l = 1;
        } else if (*p == 'h') {
            spec[slen++] = *p++;
            if (*p == 'h') { spec[slen++] = *p++; is_hh = 1; } else is_h = 1;
        } else if (*p == 'z' || *p == 't' || *p == 'j') {
            spec[slen++] = *p++; is_z = 1;
        } else if (*p == 'L') {
            p++; is_L = 1; /* Print as double */
        }
        char conv = *p;
        if (!conv) break;
        p++;
        spec[slen++] = conv;
        spec[slen] = '\0';

        char tmp[1024];
        int n = 0;
        switch (conv) {
            case 'd': case 'i': {
                uint64_t v = arg_next_gp(as);
                if (is_ll) n = snprintf(tmp, sizeof(tmp), spec, (long long)v);
                else if (is_l || is_z) n = snprintf(tmp, sizeof(tmp), spec, (long)v);
                else if (is_hh) n = snprintf(tmp, sizeof(tmp), spec, (int)(signed char)v);
                else if (is_h) n = snprintf(tmp, sizeof(tmp), spec, (int)(short)v);
                else n = snprintf(tmp, sizeof(tmp), spec, (int)v);
                break;
            }
            case 'u': case 'x': case 'X': case 'o': {
                uint64_t v = arg_next_gp(as);
                if (is_ll) n = snprintf(tmp, sizeof(tmp), spec, (unsigned long long)v);
                else if (is_l || is_z) n = snprintf(tmp, sizeof(tmp), spec, (unsigned long)v);
                else n = snprintf(tmp, sizeof(tmp), spec, (unsigned int)v);
                break;
            }
            case 'p': {
                void *ptr = (void *)(uintptr_t)arg_next_gp(as);
                n = snprintf(tmp, sizeof(tmp), spec, ptr);
                break;
            }
            case 'c': {
                int ch = (int)arg_next_gp(as);
                n = snprintf(tmp, sizeof(tmp), spec, ch);
                break;
            }
            case 's': {
                const char *s = (const char *)(uintptr_t)arg_next_gp(as);
                if (!s) s = "(null)";
                /* Avoid truncating long strings in 1024B tmp buffer. */
                if (slen == 2) {
                    size_t sl = strlen(s);
                    if (out && pos < cap) {
                        size_t avail = cap - 1 - pos;
                        size_t cp = sl < avail ? sl : avail;
                        memcpy(out + pos, s, cp);
                    }
                    pos += sl;
                    continue;
                }
                n = snprintf(tmp, sizeof(tmp), spec, s);
                break;
            }
            case 'f': case 'F': case 'e': case 'E': case 'g': case 'G': case 'a': case 'A': {
                double d = is_L ? 0.0 : arg_next_fp(as);
                n = snprintf(tmp, sizeof(tmp), spec, d);
                break;
            }
            case 'n': {
                int *np = (int *)(uintptr_t)arg_next_gp(as);
                if (np) *np = (int)pos;
                continue;
            }
            default:
                n = snprintf(tmp, sizeof(tmp), "%.*s", (int)(p - start), start);
                break;
        }
        if (n > 0) {
            if (out && pos < cap) {
                size_t avail = cap - 1 - pos;
                size_t cp = (size_t)n < avail ? (size_t)n : avail;
                memcpy(out + pos, tmp, cp);
            }
            pos += (size_t)n;
        }
    }
    if (out && cap > 0) {
        out[pos < cap ? pos : cap - 1] = '\0';
    }
    return (int)pos;
}

static int32_t shim_snprintf(SeCpu *c) {
    char *dst = (char *)(uintptr_t)SYSV_ARG0(c);
    size_t cap = (size_t)SYSV_ARG1(c);
    const char *fmt = (const char *)(uintptr_t)SYSV_ARG2(c);
    ArgStream as = { .from_valist = 0, .cpu = c, .gp_idx = 3, .fp_idx = 0, .stk_idx = 0 };
    return sysv_ret(c, (uint64_t)(int64_t)bg3_format_impl(dst, cap, fmt, &as));
}
static int32_t shim_sprintf(SeCpu *c) {
    char *dst = (char *)(uintptr_t)SYSV_ARG0(c);
    const char *fmt = (const char *)(uintptr_t)SYSV_ARG1(c);
    ArgStream as = { .from_valist = 0, .cpu = c, .gp_idx = 2, .fp_idx = 0, .stk_idx = 0 };
    return sysv_ret(c, (uint64_t)(int64_t)bg3_format_impl(dst, 65536, fmt, &as));
}
static int32_t shim_vsnprintf(SeCpu *c) {
    char *dst = (char *)(uintptr_t)SYSV_ARG0(c);
    size_t cap = (size_t)SYSV_ARG1(c);
    const char *fmt = (const char *)(uintptr_t)SYSV_ARG2(c);
    const X86VaList *va = (const X86VaList *)(uintptr_t)SYSV_ARG3(c);
    ArgStream as;
    memset(&as, 0, sizeof(as));
    as.from_valist = 1;
    if (va) as.va = *va;
    return sysv_ret(c, (uint64_t)(int64_t)bg3_format_impl(dst, cap, fmt, &as));
}
static int32_t shim_fprintf(SeCpu *c) {
    FILE *f = (FILE *)(uintptr_t)SYSV_ARG0(c);
    const char *fmt = (const char *)(uintptr_t)SYSV_ARG1(c);
    ArgStream as = { .from_valist = 0, .cpu = c, .gp_idx = 2, .fp_idx = 0, .stk_idx = 0 };
    char buf[4096];
    int n = bg3_format_impl(buf, sizeof(buf), fmt, &as);
    if (f && n > 0) fwrite(buf, 1, (size_t)(n < (int)sizeof(buf) ? n : (int)sizeof(buf) - 1), f);
    return sysv_ret(c, (uint64_t)(int64_t)n);
}
static int32_t shim_vfprintf(SeCpu *c) {
    FILE *f = (FILE *)(uintptr_t)SYSV_ARG0(c);
    const char *fmt = (const char *)(uintptr_t)SYSV_ARG1(c);
    const X86VaList *va = (const X86VaList *)(uintptr_t)SYSV_ARG2(c);
    ArgStream as;
    memset(&as, 0, sizeof(as));
    as.from_valist = 1;
    if (va) as.va = *va;
    char buf[4096];
    int n = bg3_format_impl(buf, sizeof(buf), fmt, &as);
    if (f && n > 0) fwrite(buf, 1, (size_t)(n < (int)sizeof(buf) ? n : (int)sizeof(buf) - 1), f);
    return sysv_ret(c, (uint64_t)(int64_t)n);
}
static int32_t shim_vswprintf(SeCpu *c) {
    wchar_t *dst = (wchar_t *)(uintptr_t)SYSV_ARG0(c);
    size_t cap = (size_t)SYSV_ARG1(c);
    const wchar_t *wfmt = (const wchar_t *)(uintptr_t)SYSV_ARG2(c);
    const X86VaList *va = (const X86VaList *)(uintptr_t)SYSV_ARG3(c);
    if (!dst || cap == 0 || !wfmt) return sysv_ret(c, (uint64_t)-1);
    /* Convert simple wide format string to UTF-8, format via bg3_format_impl, widen back. */
    char nfmt[1024];
    size_t fl = 0;
    while (wfmt[fl] && fl + 1 < sizeof(nfmt)) {
        nfmt[fl] = (wfmt[fl] < 128) ? (char)wfmt[fl] : '?';
        fl++;
    }
    nfmt[fl] = '\0';
    ArgStream as;
    memset(&as, 0, sizeof(as));
    as.from_valist = 1;
    if (va) as.va = *va;
    char tmp[2048];
    int n = bg3_format_impl(tmp, sizeof(tmp), nfmt, &as);
    size_t out_n = 0;
    for (int i = 0; i < n && tmp[i] && out_n + 1 < cap; i++) {
        dst[out_n++] = (wchar_t)(unsigned char)tmp[i];
    }
    dst[out_n] = 0;
    return sysv_ret(c, (uint64_t)(int64_t)out_n);
}
static int32_t shim_vasprintf(SeCpu *c) {
    char **out = (char **)(uintptr_t)SYSV_ARG0(c);
    const char *fmt = (const char *)(uintptr_t)SYSV_ARG1(c);
    const X86VaList *va = (const X86VaList *)(uintptr_t)SYSV_ARG2(c);
    ArgStream as;
    memset(&as, 0, sizeof(as));
    as.from_valist = 1;
    if (va) as.va = *va;
    char *buf = (char *)malloc(4096);
    int n = bg3_format_impl(buf, 4096, fmt, &as);
    if (out) *out = buf;
    return sysv_ret(c, (uint64_t)(int64_t)n);
}
static int32_t shim_fscanf(SeCpu *c) {
    FILE *f = (FILE *)(uintptr_t)SYSV_ARG0(c);
    const char *fmt = (const char *)(uintptr_t)SYSV_ARG1(c);
    if (!f || !fmt) return sysv_ret(c, (uint64_t)-1);
    int n = fscanf(f, fmt,
                   (void *)(uintptr_t)SYSV_ARG2(c),
                   (void *)(uintptr_t)SYSV_ARG3(c),
                   (void *)(uintptr_t)SYSV_ARG4(c),
                   (void *)(uintptr_t)SYSV_ARG5(c),
                   (void *)(uintptr_t)sysv_stack_arg(c, 0),
                   (void *)(uintptr_t)sysv_stack_arg(c, 1),
                   (void *)(uintptr_t)sysv_stack_arg(c, 2),
                   (void *)(uintptr_t)sysv_stack_arg(c, 3));
    return sysv_ret(c, (uint64_t)(int64_t)n);
}
static int32_t shim_sscanf(SeCpu *c) {
    const char *str = (const char *)(uintptr_t)SYSV_ARG0(c);
    const char *fmt = (const char *)(uintptr_t)SYSV_ARG1(c);
    /* Forward up to 8 pointer arguments cleanly (all sscanf args are pointers!). */
    int n = sscanf(str ? str : "", fmt ? fmt : "",
                   (void *)(uintptr_t)SYSV_ARG2(c),
                   (void *)(uintptr_t)SYSV_ARG3(c),
                   (void *)(uintptr_t)SYSV_ARG4(c),
                   (void *)(uintptr_t)SYSV_ARG5(c),
                   (void *)(uintptr_t)sysv_stack_arg(c, 0),
                   (void *)(uintptr_t)sysv_stack_arg(c, 1),
                   (void *)(uintptr_t)sysv_stack_arg(c, 2),
                   (void *)(uintptr_t)sysv_stack_arg(c, 3));
    return sysv_ret(c, (uint64_t)(int64_t)n);
}
static int32_t shim_vsscanf(SeCpu *c) {
    const char *str = (const char *)(uintptr_t)SYSV_ARG0(c);
    const char *fmt = (const char *)(uintptr_t)SYSV_ARG1(c);
    const X86VaList *va = (const X86VaList *)(uintptr_t)SYSV_ARG2(c);
    ArgStream as;
    memset(&as, 0, sizeof(as));
    as.from_valist = 1;
    if (va) as.va = *va;
    void *ptrs[8] = {0};
    for (int i = 0; i < 8; i++) ptrs[i] = (void *)(uintptr_t)arg_next_gp(&as);
    int n = sscanf(str ? str : "", fmt ? fmt : "",
                   ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5], ptrs[6], ptrs[7]);
    return sysv_ret(c, (uint64_t)(int64_t)n);
}

/* ============================================================================
 * Memory Allocation & Mapping
 * ============================================================================ */

static int32_t shim_malloc(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)malloc((size_t)SYSV_ARG0(c))); }
static int32_t shim_calloc(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)calloc((size_t)SYSV_ARG0(c), (size_t)SYSV_ARG1(c))); }
static int32_t shim_realloc(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)realloc((void *)(uintptr_t)SYSV_ARG0(c), (size_t)SYSV_ARG1(c))); }
static int32_t shim_free(SeCpu *c) { free((void *)(uintptr_t)SYSV_ARG0(c)); return sysv_ret_void(c); }
static int32_t shim_posix_memalign(SeCpu *c) {
    void **out = (void **)(uintptr_t)SYSV_ARG0(c);
    size_t align = (size_t)SYSV_ARG1(c);
    size_t sz = (size_t)SYSV_ARG2(c);
    return sysv_ret(c, (uint64_t)posix_memalign(out, align, sz));
}
static int32_t shim_aligned_alloc(SeCpu *c) {
    size_t align = (size_t)SYSV_ARG0(c);
    size_t sz = (size_t)SYSV_ARG1(c);
    void *p = NULL;
    if (align < sizeof(void *)) align = sizeof(void *);
    if (posix_memalign(&p, align, sz) != 0) p = NULL;
    return sysv_ret(c, (uint64_t)(uintptr_t)p);
}
static int32_t shim_memalign(SeCpu *c) { return shim_aligned_alloc(c); }
static int32_t shim_malloc_usable_size(SeCpu *c) {
    return sysv_ret(c, (uint64_t)malloc_usable_size((void *)(uintptr_t)SYSV_ARG0(c)));
}
static int32_t shim_mmap64(SeCpu *c) {
    void *orig_addr = (void *)(uintptr_t)SYSV_ARG0(c);
    void *addr = orig_addr;
    size_t len = (size_t)SYSV_ARG1(c);
    int prot = (int)SYSV_ARG2(c);
    int flags = (int)SYSV_ARG3(c);
    int fd = (int)SYSV_ARG4(c);
    off_t off = (off_t)SYSV_ARG5(c);
    int orig_flags = flags;
    flags &= ~0x40000; /* strip MAP_HUGETLB */
    flags &= ~0x00040; /* strip MAP_32BIT */
#ifdef __ANDROID__
    /* Android ARM64 uses 39-bit user VA (< 512 GiB): drop x86-64 high-VA allocator hints. */
    if ((uintptr_t)addr >= 0x0000007000000000ULL) {
        addr = NULL;
        flags &= ~(MAP_FIXED | 0x100000 /* MAP_FIXED_NOREPLACE */);
    }
#endif
    void *p = mmap(addr, len, prot, flags, fd, off);
    if (p == MAP_FAILED && (addr != NULL || (flags & 0x100000))) {
        int f2 = flags & ~(MAP_FIXED | 0x100000);
        p = mmap(NULL, len, prot, f2, fd, off);
    }
    if (p == MAP_FAILED) {
        LOGE("mmap64(orig=%p len=0x%zx prot=0x%x orig_flags=0x%x fd=%d) FAILED: %s",
             orig_addr, len, prot, orig_flags, fd, strerror(errno));
        sync_errno();
    }
    return sysv_ret(c, (uint64_t)(uintptr_t)p);
}
static int32_t shim_munmap(SeCpu *c) {
    int r = munmap((void *)(uintptr_t)SYSV_ARG0(c), (size_t)SYSV_ARG1(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_mprotect(SeCpu *c) {
    int r = mprotect((void *)(uintptr_t)SYSV_ARG0(c), (size_t)SYSV_ARG1(c), (int)SYSV_ARG2(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_madvise(SeCpu *c) {
    int adv = (int)SYSV_ARG2(c);
#ifdef __ANDROID__
    /* Translate MADV_FREE (8) -> MADV_DONTNEED (4) so Android lmkd immediately sees freed PSS! */
    if (adv == 8) adv = MADV_DONTNEED;
#endif
    int r = madvise((void *)(uintptr_t)SYSV_ARG0(c), (size_t)SYSV_ARG1(c), adv);
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

/* ============================================================================
 * String / Memory / Conversion
 * ============================================================================ */

static int32_t shim_memcpy(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)memcpy((void *)(uintptr_t)SYSV_ARG0(c), (const void *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_memmove(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)memmove((void *)(uintptr_t)SYSV_ARG0(c), (const void *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_memset(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)memset((void *)(uintptr_t)SYSV_ARG0(c), (int)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_memcmp(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)memcmp((const void *)(uintptr_t)SYSV_ARG0(c), (const void *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_memchr(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)memchr((const void *)(uintptr_t)SYSV_ARG0(c), (int)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_strlen(SeCpu *c) { return sysv_ret(c, (uint64_t)strlen((const char *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_strnlen(SeCpu *c) { return sysv_ret(c, (uint64_t)strnlen((const char *)(uintptr_t)SYSV_ARG0(c), (size_t)SYSV_ARG1(c))); }
static int32_t shim_strcmp(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)strcmp((const char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_strncmp(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)strncmp((const char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_strcasecmp(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)strcasecmp((const char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_strncasecmp(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)strncasecmp((const char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_strcpy(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strcpy((char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_strncpy(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strncpy((char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_stpcpy(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)stpcpy((char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_strcat(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strcat((char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_strncat(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strncat((char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_strchr(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strchr((const char *)(uintptr_t)SYSV_ARG0(c), (int)SYSV_ARG1(c))); }
static int32_t shim_strrchr(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strrchr((const char *)(uintptr_t)SYSV_ARG0(c), (int)SYSV_ARG1(c))); }
static int32_t shim_strstr(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strstr((const char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_strpbrk(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strpbrk((const char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_strspn(SeCpu *c) { return sysv_ret(c, (uint64_t)strspn((const char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_strcspn(SeCpu *c) { return sysv_ret(c, (uint64_t)strcspn((const char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_strdup(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strdup((const char *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_strtok(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strtok((char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_strtok_r(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strtok_r((char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c), (char **)(uintptr_t)SYSV_ARG2(c))); }
static int32_t shim_strerror(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strerror((int)SYSV_ARG0(c))); }
static int32_t shim___xpg_strerror_r(SeCpu *c) {
    int errnum = (int)SYSV_ARG0(c);
    char *buf = (char *)(uintptr_t)SYSV_ARG1(c);
    size_t len = (size_t)SYSV_ARG2(c);
    if (buf && len > 0) snprintf(buf, len, "%s", strerror(errnum));
    return sysv_ret(c, 0);
}
static int32_t shim_strsignal(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)strsignal((int)SYSV_ARG0(c))); }
static int32_t shim_strtol(SeCpu *c) { return sysv_ret(c, (uint64_t)strtol((const char *)(uintptr_t)SYSV_ARG0(c), (char **)(uintptr_t)SYSV_ARG1(c), (int)SYSV_ARG2(c))); }
static int32_t shim_strtoul(SeCpu *c) { return sysv_ret(c, (uint64_t)strtoul((const char *)(uintptr_t)SYSV_ARG0(c), (char **)(uintptr_t)SYSV_ARG1(c), (int)SYSV_ARG2(c))); }
static int32_t shim_strtoll(SeCpu *c) { return sysv_ret(c, (uint64_t)strtoll((const char *)(uintptr_t)SYSV_ARG0(c), (char **)(uintptr_t)SYSV_ARG1(c), (int)SYSV_ARG2(c))); }
static int32_t shim_strtoull(SeCpu *c) { return sysv_ret(c, (uint64_t)strtoull((const char *)(uintptr_t)SYSV_ARG0(c), (char **)(uintptr_t)SYSV_ARG1(c), (int)SYSV_ARG2(c))); }
static int32_t shim_strtod(SeCpu *c) {
    double v = strtod((const char *)(uintptr_t)SYSV_ARG0(c), (char **)(uintptr_t)SYSV_ARG1(c));
    sysv_fret_d(c, v);
    return sysv_ret_void(c);
}
static int32_t shim_strtof(SeCpu *c) {
    float v = strtof((const char *)(uintptr_t)SYSV_ARG0(c), (char **)(uintptr_t)SYSV_ARG1(c));
    sysv_fret_f(c, v);
    return sysv_ret_void(c);
}

/* qsort with guest comparator */
static __thread SeCpu *tls_qsort_cpu = NULL;
static __thread uint64_t tls_qsort_cmp = 0;
static int host_qsort_tramp(const void *a, const void *b) {
    return (int)bg3_call_guest(tls_qsort_cpu, tls_qsort_cmp,
                               (uint64_t)(uintptr_t)a, (uint64_t)(uintptr_t)b, 0, 0, 0, 0);
}
static int32_t shim_qsort(SeCpu *c) {
    void *base = (void *)(uintptr_t)SYSV_ARG0(c);
    size_t nmemb = (size_t)SYSV_ARG1(c);
    size_t sz = (size_t)SYSV_ARG2(c);
    uint64_t cmp = SYSV_ARG3(c);
    SeCpu *prev_cpu = tls_qsort_cpu;
    uint64_t prev_cmp = tls_qsort_cmp;
    tls_qsort_cpu = c;
    tls_qsort_cmp = cmp;
    if (base && nmemb > 1 && sz > 0 && cmp) qsort(base, nmemb, sz, host_qsort_tramp);
    tls_qsort_cpu = prev_cpu;
    tls_qsort_cmp = prev_cmp;
    return sysv_ret_void(c);
}

/* ============================================================================
 * File, Directory & STDIO Shims
 * ============================================================================ */

static int32_t shim_open(SeCpu *c) {
    const char *path = (const char *)(uintptr_t)SYSV_ARG0(c);
    int hf = x86_to_host_oflags((int)SYSV_ARG1(c));
    mode_t mode = (mode_t)SYSV_ARG2(c);
    int fd = open(path, hf, mode);
    if (fd < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)fd);
}
static int32_t shim_creat64(SeCpu *c) {
    int fd = creat((const char *)(uintptr_t)SYSV_ARG0(c), (mode_t)SYSV_ARG1(c));
    if (fd < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)fd);
}
static int32_t shim_close(SeCpu *c) {
    int r = close((int)SYSV_ARG0(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_read(SeCpu *c) {
    ssize_t r = read((int)SYSV_ARG0(c), (void *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)r);
}
static int32_t shim_pread64(SeCpu *c) {
    ssize_t r = pread((int)SYSV_ARG0(c), (void *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c), (off_t)SYSV_ARG3(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)r);
}
static int32_t shim_write(SeCpu *c) {
    int fd = (int)SYSV_ARG0(c);
    const void *buf = (const void *)(uintptr_t)SYSV_ARG1(c);
    size_t len = (size_t)SYSV_ARG2(c);
#ifdef __ANDROID__
    if ((fd == 1 || fd == 2) && buf && len > 0) {
        __android_log_print(ANDROID_LOG_INFO, "BG3OUT", "%.*s", (int)(len > 512 ? 512 : len), (const char *)buf);
        return sysv_ret(c, (uint64_t)len);
    }
#endif
    ssize_t r = write(fd, buf, len);
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)r);
}
static int32_t shim_writev(SeCpu *c) {
    ssize_t r = writev((int)SYSV_ARG0(c), (const struct iovec *)(uintptr_t)SYSV_ARG1(c), (int)SYSV_ARG2(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)r);
}
static int32_t shim_lseek64(SeCpu *c) {
    off_t r = lseek((int)SYSV_ARG0(c), (off_t)SYSV_ARG1(c), (int)SYSV_ARG2(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)r);
}
static int32_t shim_ftruncate64(SeCpu *c) {
    int r = ftruncate((int)SYSV_ARG0(c), (off_t)SYSV_ARG1(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_fdatasync(SeCpu *c) {
    int r = fdatasync((int)SYSV_ARG0(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_flock(SeCpu *c) {
    int r = flock((int)SYSV_ARG0(c), (int)SYSV_ARG1(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_fcntl64(SeCpu *c) {
    int fd = (int)SYSV_ARG0(c), cmd = (int)SYSV_ARG1(c);
    uint64_t arg = SYSV_ARG2(c);
    int r = fcntl(fd, cmd, arg);
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_ioctl(SeCpu *c) {
    int r = ioctl((int)SYSV_ARG0(c), (unsigned long)SYSV_ARG1(c), (void *)(uintptr_t)SYSV_ARG2(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_isatty(SeCpu *c) { return sysv_ret(c, (uint64_t)isatty((int)SYSV_ARG0(c))); }
static int32_t shim_access(SeCpu *c) {
    int r = access((const char *)(uintptr_t)SYSV_ARG0(c), (int)SYSV_ARG1(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim___xstat64(SeCpu *c) {
    /* __xstat64(int ver, const char *path, struct stat64 *buf) */
    const char *path = (const char *)(uintptr_t)SYSV_ARG1(c);
    X86Stat64 *dst = (X86Stat64 *)(uintptr_t)SYSV_ARG2(c);
    struct stat st;
    int r = stat(path, &st);
    if (r == 0 && dst) fill_x86_stat64(dst, &st);
    else if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim___lxstat64(SeCpu *c) {
    const char *path = (const char *)(uintptr_t)SYSV_ARG1(c);
    X86Stat64 *dst = (X86Stat64 *)(uintptr_t)SYSV_ARG2(c);
    struct stat st;
    int r = lstat(path, &st);
    if (r == 0 && dst) fill_x86_stat64(dst, &st);
    else if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim___fxstat64(SeCpu *c) {
    int fd = (int)SYSV_ARG1(c);
    X86Stat64 *dst = (X86Stat64 *)(uintptr_t)SYSV_ARG2(c);
    struct stat st;
    int r = fstat(fd, &st);
    if (r == 0 && dst) fill_x86_stat64(dst, &st);
    else if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_mkdir(SeCpu *c) {
    int r = mkdir((const char *)(uintptr_t)SYSV_ARG0(c), (mode_t)SYSV_ARG1(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_rmdir(SeCpu *c) {
    int r = rmdir((const char *)(uintptr_t)SYSV_ARG0(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_unlink(SeCpu *c) {
    int r = unlink((const char *)(uintptr_t)SYSV_ARG0(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_remove(SeCpu *c) {
    int r = remove((const char *)(uintptr_t)SYSV_ARG0(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_rename(SeCpu *c) {
    int r = rename((const char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_chmod(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)chmod((const char *)(uintptr_t)SYSV_ARG0(c), (mode_t)SYSV_ARG1(c))); }
static int32_t shim_fchmod(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)fchmod((int)SYSV_ARG0(c), (mode_t)SYSV_ARG1(c))); }
static int32_t shim_chown(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_readlink(SeCpu *c) {
    const char *path = (const char *)(uintptr_t)SYSV_ARG0(c);
    char *buf = (char *)(uintptr_t)SYSV_ARG1(c);
    size_t sz = (size_t)SYSV_ARG2(c);
    /* CRITICAL: /proc/self/exe MUST point to <bin_dir>/bg3 so BG3 finds ../Data/! */
    if (path && (strcmp(path, "/proc/self/exe") == 0 || strcmp(path, "/proc/curproc/file") == 0)) {
        char exe[640];
        snprintf(exe, sizeof(exe), "%s/bg3", g_bg3_bin_dir);
        size_t len = strlen(exe);
        if (len > sz) len = sz;
        if (buf && len > 0) memcpy(buf, exe, len);
        return sysv_ret(c, (uint64_t)len);
    }
    ssize_t r = readlink(path, buf, sz);
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)r);
}
static int32_t shim_getcwd(SeCpu *c) {
    char *r = getcwd((char *)(uintptr_t)SYSV_ARG0(c), (size_t)SYSV_ARG1(c));
    if (!r) sync_errno();
    return sysv_ret(c, (uint64_t)(uintptr_t)r);
}
static int32_t shim_opendir(SeCpu *c) {
    DIR *d = opendir((const char *)(uintptr_t)SYSV_ARG0(c));
    if (!d) sync_errno();
    return sysv_ret(c, (uint64_t)(uintptr_t)d);
}
static int32_t shim_closedir(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)closedir((DIR *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_dirfd(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)dirfd((DIR *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_readdir64(SeCpu *c) {
    struct dirent *e = readdir((DIR *)(uintptr_t)SYSV_ARG0(c));
    if (!e) sync_errno();
    return sysv_ret(c, (uint64_t)(uintptr_t)e);
}
static int32_t shim_sendfile64(SeCpu *c) {
    ssize_t r = sendfile((int)SYSV_ARG0(c), (int)SYSV_ARG1(c), (off_t *)(uintptr_t)SYSV_ARG2(c), (size_t)SYSV_ARG3(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)r);
}
static int32_t shim_utimes(SeCpu *c) {
    int r = utimes((const char *)(uintptr_t)SYSV_ARG0(c), (const struct timeval *)(uintptr_t)SYSV_ARG1(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

/* STDIO */
static int32_t shim_fopen(SeCpu *c) {
    const char *path = (const char *)(uintptr_t)SYSV_ARG0(c);
    const char *mode = (const char *)(uintptr_t)SYSV_ARG1(c);
    FILE *f = fopen(path, mode);
    if (!f) {
        sync_errno();
        if (path && (strncmp(path, "/proc/", 6) == 0 || strncmp(path, "/sys/", 5) == 0)) {
            LOGW("fopen(\"%s\", \"%s\") FAILED: %s", path, mode ? mode : "", strerror(errno));
        }
    }
    return sysv_ret(c, (uint64_t)(uintptr_t)f);
}
static int32_t shim_fdopen(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)fdopen((int)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_freopen64(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)freopen((const char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c), (FILE *)(uintptr_t)SYSV_ARG2(c))); }
static int32_t shim_fclose(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)fclose((FILE *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_fread(SeCpu *c) { return sysv_ret(c, (uint64_t)fread((void *)(uintptr_t)SYSV_ARG0(c), (size_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c), (FILE *)(uintptr_t)SYSV_ARG3(c))); }
static int32_t shim_fwrite(SeCpu *c) {
    const void *ptr = (const void *)(uintptr_t)SYSV_ARG0(c);
    size_t sz = (size_t)SYSV_ARG1(c);
    size_t n = (size_t)SYSV_ARG2(c);
    FILE *f = (FILE *)(uintptr_t)SYSV_ARG3(c);
#ifdef __ANDROID__
    if ((f == stdout || f == stderr) && ptr && sz * n > 0) {
        size_t tot = sz * n;
        __android_log_print(ANDROID_LOG_INFO, "BG3OUT", "%.*s", (int)(tot > 512 ? 512 : tot), (const char *)ptr);
        return sysv_ret(c, (uint64_t)n);
    }
#endif
    return sysv_ret(c, (uint64_t)fwrite(ptr, sz, n, f));
}
static int32_t shim_fflush(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)fflush((FILE *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_fseek(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)fseeko((FILE *)(uintptr_t)SYSV_ARG0(c), (off_t)SYSV_ARG1(c), (int)SYSV_ARG2(c))); }
static int32_t shim_ftell(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)ftello((FILE *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_rewind(SeCpu *c) { rewind((FILE *)(uintptr_t)SYSV_ARG0(c)); return sysv_ret_void(c); }
static int32_t shim_feof(SeCpu *c) { return sysv_ret(c, (uint64_t)feof((FILE *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_ferror(SeCpu *c) { return sysv_ret(c, (uint64_t)ferror((FILE *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_clearerr(SeCpu *c) { clearerr((FILE *)(uintptr_t)SYSV_ARG0(c)); return sysv_ret_void(c); }
static int32_t shim_fileno(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)fileno((FILE *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_fgetc(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)fgetc((FILE *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_ungetc(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)ungetc((int)SYSV_ARG0(c), (FILE *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_fgets(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)fgets((char *)(uintptr_t)SYSV_ARG0(c), (int)SYSV_ARG1(c), (FILE *)(uintptr_t)SYSV_ARG2(c))); }
static int32_t shim_fputc(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)fputc((int)SYSV_ARG0(c), (FILE *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_fputs(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)fputs((const char *)(uintptr_t)SYSV_ARG0(c), (FILE *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_puts(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)puts((const char *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_setvbuf(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)setvbuf((FILE *)(uintptr_t)SYSV_ARG0(c), (char *)(uintptr_t)SYSV_ARG1(c), (int)SYSV_ARG2(c), (size_t)SYSV_ARG3(c))); }
static int32_t shim_perror(SeCpu *c) { perror((const char *)(uintptr_t)SYSV_ARG0(c)); return sysv_ret_void(c); }

/* ============================================================================
 * System Info, Time, Env, Signals, Process, Sockets, Polling
 * ============================================================================ */

static int32_t shim_getenv(SeCpu *c) {
    const char *k = (const char *)(uintptr_t)SYSV_ARG0(c);
    return sysv_ret(c, k ? (uint64_t)(uintptr_t)getenv(k) : 0);
}
uint64_t bg3_phys_ram_mb(void) {
    static uint64_t cached_mb = 0;
    if (cached_mb == 0) {
        long pages = sysconf(_SC_PHYS_PAGES);
        long psz = sysconf(_SC_PAGESIZE);
        if (pages > 0 && psz > 0) {
            cached_mb = ((uint64_t)pages * (uint64_t)psz) / (1024ULL * 1024ULL);
        } else {
            cached_mb = 8192;
        }
    }
    return cached_mb;
}

int bg3_is_low_ram(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("BG3_LOW_RAM");
        if (e && e[0]) {
            cached = (atoi(e) != 0) ? 1 : 0;
        } else {
#ifdef __ANDROID__
            cached = (bg3_phys_ram_mb() <= 9500ULL) ? 1 : 0;
#else
            cached = 0;
#endif
        }
    }
    return cached;
}

void bg3_reclaim_memory(int aggressive) {
#ifdef __ANDROID__
#ifdef M_PURGE
    mallopt(M_PURGE, 0);
#endif
    bg3_elf_evict_text();
    if (aggressive) {
#ifdef M_PURGE_ALL
        mallopt(M_PURGE_ALL, 0);
#endif
    }
#else
    (void)aggressive;
    bg3_elf_evict_text();
#endif
}

static void bg3_get_ram_caps_bytes(uint64_t *out_total, uint64_t *out_free) {
    uint64_t phys_mb = bg3_phys_ram_mb();
    uint64_t cap_mb = 10240ULL;
    uint64_t free_mb = 8192ULL;
    if (bg3_is_low_ram()) {
        /* 8 GB Android device profile: leave ~3.5 GiB headroom for Android OS + SurfaceFlinger + GPU. */
        cap_mb = 4096ULL;
        free_mb = 2048ULL;
    } else if (phys_mb <= 13500ULL) {
        /* 12 GB Android device profile. */
        cap_mb = 7168ULL;
        free_mb = 4608ULL;
    }
    const char *e = getenv("BG3_RAM_CAP_MB");
    if (e && e[0]) {
        uint64_t v = (uint64_t)strtoull(e, NULL, 10);
        if (v >= 2048ULL && v <= 16384ULL) {
            cap_mb = v;
            if (free_mb > (v * 3ULL) / 4ULL) free_mb = (v * 3ULL) / 4ULL;
        }
    }
    static int logged = 0;
    if (!logged) {
        logged = 1;
        LOGI("BG3MEM: phys=%llu MiB low_ram=%d ram_cap=%llu MiB free_cap=%llu MiB",
             (unsigned long long)phys_mb, bg3_is_low_ram(),
             (unsigned long long)cap_mb, (unsigned long long)free_mb);
    }
    if (out_total) *out_total = cap_mb * 1024ULL * 1024ULL;
    if (out_free) *out_free = free_mb * 1024ULL * 1024ULL;
}

static int32_t shim_sysconf(SeCpu *c) {
    int name = (int)SYSV_ARG0(c);
    long r = -1;
    /* x86-64 glibc _SC_* numbers -> portable values */
    switch (name) {
        case 2:  r = sysconf(_SC_CLK_TCK); break;
        case 4:  r = sysconf(_SC_OPEN_MAX); break;
        case 30: r = 4096; break; /* _SC_PAGESIZE */
        case 33: r = 128; break;  /* _SC_MQ_OPEN_MAX */
        case 75: r = 16384; break; /* _SC_THREAD_STACK_MIN */
        case 83: /* _SC_NPROCESSORS_CONF */
        case 84: /* _SC_NPROCESSORS_ONLN */
            r = sysconf(_SC_NPROCESSORS_ONLN);
            if (r <= 0) r = 8;
            break;
        case 85: {
            r = sysconf(_SC_PHYS_PAGES);
#ifdef __ANDROID__
            uint64_t max_b = 0;
            bg3_get_ram_caps_bytes(&max_b, NULL);
            const long max_pages = (long)(max_b / 4096ULL);
            if (r > max_pages) r = max_pages;
#endif
            break;
        }
        case 86: {
            r = sysconf(_SC_AVPHYS_PAGES);
#ifdef __ANDROID__
            uint64_t max_fb = 0;
            bg3_get_ram_caps_bytes(NULL, &max_fb);
            const long max_av = (long)(max_fb / 4096ULL);
            if (r > max_av) r = max_av;
#endif
            break;
        }
        case 190: r = 64; break; /* _SC_LEVEL1_DCACHE_LINESIZE */
        default:
            r = sysconf(name);
            LOGW("sysconf(glibc_name=%d) -> %ld", name, r);
            break;
    }
    return sysv_ret(c, (uint64_t)r);
}
static int32_t shim_getpagesize(SeCpu *c) { return sysv_ret(c, 4096); }
static int32_t shim_getdtablesize(SeCpu *c) { return sysv_ret(c, 1024); }
static int32_t shim_sysinfo(SeCpu *c) {
    struct sysinfo *si = (struct sysinfo *)(uintptr_t)SYSV_ARG0(c);
    int r = sysinfo(si);
#ifdef __ANDROID__
    if (r == 0 && si) {
        uint64_t max_tb = 0, max_fb = 0;
        bg3_get_ram_caps_bytes(&max_tb, &max_fb);
        unsigned long unit = si->mem_unit ? si->mem_unit : 1;
        unsigned long max_total = (unsigned long)(max_tb / unit);
        unsigned long max_free = (unsigned long)(max_fb / unit);
        if (si->totalram > max_total) si->totalram = max_total;
        if (si->freeram > max_free) si->freeram = max_free;
    }
#endif
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_uname(SeCpu *c) {
    struct utsname u;
    char *dst = (char *)(uintptr_t)SYSV_ARG0(c);
    if (!dst || uname(&u) != 0) return sysv_ret(c, (uint64_t)-1);
    memset(dst, 0, 390);
    snprintf(dst + 0,   65, "Linux");
    snprintf(dst + 65,  65, "%s", u.nodename);
    snprintf(dst + 130, 65, "%s", u.release);
    snprintf(dst + 195, 65, "%s", u.version);
    snprintf(dst + 260, 65, "x86_64");
    return sysv_ret(c, 0);
}
static int32_t shim_getpid(SeCpu *c) { return sysv_ret(c, (uint64_t)getpid()); }
static int32_t shim_getppid(SeCpu *c) { return sysv_ret(c, (uint64_t)getppid()); }
static int32_t shim_getuid(SeCpu *c) { return sysv_ret(c, (uint64_t)getuid()); }
static int32_t shim_geteuid(SeCpu *c) { return sysv_ret(c, (uint64_t)geteuid()); }
static int32_t shim_gethostname(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)gethostname((char *)(uintptr_t)SYSV_ARG0(c), (size_t)SYSV_ARG1(c))); }
static int32_t shim_getrandom(SeCpu *c) {
    ssize_t r = getrandom((void *)(uintptr_t)SYSV_ARG0(c), (size_t)SYSV_ARG1(c), (unsigned int)SYSV_ARG2(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)r);
}
static int32_t shim_getrlimit64(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)getrlimit((int)SYSV_ARG0(c), (struct rlimit *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_setrlimit64(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_getrusage(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)getrusage((int)SYSV_ARG0(c), (struct rusage *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_getpriority(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)getpriority((int)SYSV_ARG0(c), (id_t)SYSV_ARG1(c))); }
static int32_t shim_setpriority(SeCpu *c) { return sysv_ret(c, 0); }
extern uint64_t g_bg3_yield_cnt;
extern uint64_t g_bg3_futex_cnt;
static int32_t shim_sched_yield(SeCpu *c) {
    bg3_smart_yield();
    return sysv_ret(c, 0);
}
static int32_t shim_sched_get_priority_max(SeCpu *c) { return sysv_ret(c, (uint64_t)sched_get_priority_max((int)SYSV_ARG0(c))); }
static int32_t shim_sched_get_priority_min(SeCpu *c) { return sysv_ret(c, (uint64_t)sched_get_priority_min((int)SYSV_ARG0(c))); }
static int32_t shim_sched_getscheduler(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_sched_setaffinity(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim___sched_cpualloc(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)calloc(1, 128)); }
static int32_t shim___sched_cpufree(SeCpu *c) { free((void *)(uintptr_t)SYSV_ARG0(c)); return sysv_ret_void(c); }
static int32_t shim_prctl(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_syscall_fn(SeCpu *c) {
    /* glibc syscall(long number, arg0, arg1, arg2, arg3, arg4, arg5) */
    uint64_t nr = SYSV_ARG0(c);
    uint64_t a0 = SYSV_ARG1(c), a1 = SYSV_ARG2(c), a2 = SYSV_ARG3(c);
    uint64_t a3 = SYSV_ARG4(c), a4 = SYSV_ARG5(c), a5 = sysv_stack_arg(c, 0);
    if (nr == 0) { /* SYS_read */
        ssize_t r = read((int)a0, (void *)(uintptr_t)a1, (size_t)a2);
        if (r < 0) sync_errno();
        return sysv_ret(c, (uint64_t)r);
    }
    if (nr == 1) { /* SYS_write */
        ssize_t r = write((int)a0, (const void *)(uintptr_t)a1, (size_t)a2);
        if (r < 0) sync_errno();
        return sysv_ret(c, (uint64_t)r);
    }
    if (nr == 2) { /* SYS_open */
        int fd = open((const char *)(uintptr_t)a0, x86_to_host_oflags((int)a1), (mode_t)a2);
        if (fd < 0) sync_errno();
        return sysv_ret(c, (uint64_t)(int64_t)fd);
    }
    if (nr == 3) { /* SYS_close */
        int r = close((int)a0);
        if (r < 0) sync_errno();
        return sysv_ret(c, (uint64_t)(int64_t)r);
    }
    if (nr == 4) { /* SYS_stat */
        struct stat st;
        int r = stat((const char *)(uintptr_t)a0, &st);
        if (r == 0 && a1) fill_x86_stat64((X86Stat64 *)(uintptr_t)a1, &st);
        else if (r < 0) sync_errno();
        return sysv_ret(c, (uint64_t)(int64_t)r);
    }
    if (nr == 5) { /* SYS_fstat */
        struct stat st;
        int r = fstat((int)a0, &st);
        if (r == 0 && a1) fill_x86_stat64((X86Stat64 *)(uintptr_t)a1, &st);
        else if (r < 0) sync_errno();
        return sysv_ret(c, (uint64_t)(int64_t)r);
    }
    if (nr == 21) { /* SYS_access */
        int r = access((const char *)(uintptr_t)a0, (int)a1);
        if (r < 0) sync_errno();
        return sysv_ret(c, (uint64_t)(int64_t)r);
    }
    if (nr == 186) {
        Bg3ThreadState *ts = bg3_current_thread();
        return sysv_ret(c, (uint64_t)(ts ? ts->tid : (int)syscall(SYS_gettid)));
    }
    if (nr == 202) {
        __atomic_fetch_add(&g_bg3_futex_cnt, 1, __ATOMIC_RELAXED);
        long r = syscall(SYS_futex, (uint32_t *)(uintptr_t)a0, (int)a1, (uint32_t)a2,
                         (const struct timespec *)(uintptr_t)a3, (uint32_t *)(uintptr_t)a4, (uint32_t)a5);
        if (r < 0) sync_errno();
        return sysv_ret(c, (uint64_t)r);
    }
    if (nr == 217) { /* SYS_getdents64 (identical linux_dirent64 layout on x86-64 & arm64!) */
        long r = syscall(SYS_getdents64, (unsigned int)a0, (void *)(uintptr_t)a1, (unsigned int)a2);
        if (r < 0) sync_errno();
        return sysv_ret(c, (uint64_t)r);
    }
    if (nr == 257) { /* SYS_openat */
        int fd = openat((int)a0, (const char *)(uintptr_t)a1, x86_to_host_oflags((int)a2), (mode_t)a3);
        if (fd < 0) sync_errno();
        return sysv_ret(c, (uint64_t)(int64_t)fd);
    }
    if (nr == 318) {
        ssize_t r = getrandom((void *)(uintptr_t)a0, (size_t)a1, (unsigned int)a2);
        if (r < 0) sync_errno();
        return sysv_ret(c, (uint64_t)r);
    }
    if (nr != 425) { /* suppress noisy io_uring_setup (-ENOSYS) */
        LOGW("glibc syscall(nr=%llu) -> -1 ENOSYS", (unsigned long long)nr);
    }
    if (bg3_current_thread()) bg3_current_thread()->guest_errno = ENOSYS;
    return sysv_ret(c, (uint64_t)-1);
}

/* Time */
static int32_t shim_clock_gettime(SeCpu *c) {
    int r = clock_gettime((clockid_t)SYSV_ARG0(c), (struct timespec *)(uintptr_t)SYSV_ARG1(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_gettimeofday(SeCpu *c) {
    int r = gettimeofday((struct timeval *)(uintptr_t)SYSV_ARG0(c), (void *)(uintptr_t)SYSV_ARG1(c));
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_time(SeCpu *c) { return sysv_ret(c, (uint64_t)time((time_t *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_clock(SeCpu *c) { return sysv_ret(c, (uint64_t)clock()); }
extern int g_bg3_present_tid;
extern uint64_t g_bg3_present_sleep_ns;
static int32_t shim_nanosleep(SeCpu *c) {
    struct timespec t0, t1;
    int track = 0;
#ifdef __ANDROID__
    int ptid = __atomic_load_n(&g_bg3_present_tid, __ATOMIC_RELAXED);
    if (ptid != 0 && (int)gettid() == ptid) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        track = 1;
    }
#endif
    int r = nanosleep((const struct timespec *)(uintptr_t)SYSV_ARG0(c), (struct timespec *)(uintptr_t)SYSV_ARG1(c));
    if (track) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        uint64_t dt = (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ULL + (uint64_t)(t1.tv_nsec - t0.tv_nsec);
        __atomic_fetch_add(&g_bg3_present_sleep_ns, dt, __ATOMIC_RELAXED);
    }
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_usleep(SeCpu *c) {
    struct timespec t0, t1;
    int track = 0;
#ifdef __ANDROID__
    int ptid = __atomic_load_n(&g_bg3_present_tid, __ATOMIC_RELAXED);
    if (ptid != 0 && (int)gettid() == ptid) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        track = 1;
    }
#endif
    int r = usleep((useconds_t)SYSV_ARG0(c));
    if (track) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        uint64_t dt = (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ULL + (uint64_t)(t1.tv_nsec - t0.tv_nsec);
        __atomic_fetch_add(&g_bg3_present_sleep_ns, dt, __ATOMIC_RELAXED);
    }
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_sleep(SeCpu *c) { return sysv_ret(c, (uint64_t)sleep((unsigned int)SYSV_ARG0(c))); }
static int32_t shim_localtime(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)localtime((const time_t *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_localtime_r(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)localtime_r((const time_t *)(uintptr_t)SYSV_ARG0(c), (struct tm *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_gmtime(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)gmtime((const time_t *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_gmtime_r(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)gmtime_r((const time_t *)(uintptr_t)SYSV_ARG0(c), (struct tm *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_mktime(SeCpu *c) { return sysv_ret(c, (uint64_t)mktime((struct tm *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_timegm(SeCpu *c) { return sysv_ret(c, (uint64_t)timegm((struct tm *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_strftime(SeCpu *c) { return sysv_ret(c, (uint64_t)strftime((char *)(uintptr_t)SYSV_ARG0(c), (size_t)SYSV_ARG1(c), (const char *)(uintptr_t)SYSV_ARG2(c), (const struct tm *)(uintptr_t)SYSV_ARG3(c))); }
static int32_t shim_tzset(SeCpu *c) { tzset(); return sysv_ret_void(c); }
static int32_t shim_difftime(SeCpu *c) { sysv_fret_d(c, difftime((time_t)SYSV_ARG0(c), (time_t)SYSV_ARG1(c))); return sysv_ret_void(c); }

/* Random / Exit / Signals */
static int32_t shim_rand(SeCpu *c) { return sysv_ret(c, (uint64_t)rand()); }
static int32_t shim_srand(SeCpu *c) { srand((unsigned int)SYSV_ARG0(c)); return sysv_ret_void(c); }
static int32_t shim_exit(SeCpu *c) {
    LOGI("guest exit(%d)", (int)SYSV_ARG0(c));
    c->r[R_RAX] = SYSV_ARG0(c);
    c->error = SE_TRAP;
    return SE_TRAP;
}
static int32_t shim_abort(SeCpu *c) {
    LOGE("guest abort() called at rip=0x%llx", (unsigned long long)c->rip);
    c->error = SE_TRAP;
    return SE_TRAP;
}
static int32_t shim_noop0(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_noop_neg1(SeCpu *c) { return sysv_ret(c, (uint64_t)-1); }

/* Locale & Widechar
 * Exact x86-64 glibc `struct __locale_struct` (232 bytes):
 *   0x00: void *__locales[13]       (104 bytes)
 *   0x68: const uint16_t *__ctype_b (8 bytes)
 *   0x70: const int32_t *__ctype_tolower (8 bytes)
 *   0x78: const int32_t *__ctype_toupper (8 bytes)
 *   0x80: const char *__names[13]   (104 bytes)
 */
typedef struct X86GlibcLocale {
    void *locales[13];
    const uint16_t *ctype_b;
    const int32_t *ctype_tolower;
    const int32_t *ctype_toupper;
    const char *names[13];
} X86GlibcLocale;

static X86GlibcLocale g_c_locale;
static uint64_t g_c_locale_data_dummy[64];
static int g_c_locale_init = 0;

static X86GlibcLocale *get_glibc_c_locale(void) {
    init_glibc_ctype_tables();
    if (!g_c_locale_init) {
        memset(&g_c_locale, 0, sizeof(g_c_locale));
        for (int i = 0; i < 13; i++) {
            g_c_locale.locales[i] = g_c_locale_data_dummy;
            g_c_locale.names[i] = "C";
        }
        g_c_locale.ctype_b = g_ctype_b_ptr;
        g_c_locale.ctype_tolower = g_ctype_tolower_ptr;
        g_c_locale.ctype_toupper = g_ctype_toupper_ptr;
        g_c_locale_init = 1;
    }
    return &g_c_locale;
}

static int32_t shim_setlocale(SeCpu *c) {
    const char *loc = (const char *)(uintptr_t)SYSV_ARG1(c);
    const char *r = setlocale((int)SYSV_ARG0(c), loc);
    return sysv_ret(c, (uint64_t)(uintptr_t)(r ? r : "C"));
}
static int32_t shim_newlocale(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)get_glibc_c_locale()); }
static int32_t shim_uselocale(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)get_glibc_c_locale()); }
static int32_t shim_freelocale(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_localeconv(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)localeconv()); }
static int32_t shim_wcslen(SeCpu *c) { return sysv_ret(c, (uint64_t)wcslen((const wchar_t *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_wcscmp(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)wcscmp((const wchar_t *)(uintptr_t)SYSV_ARG0(c), (const wchar_t *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_wcschr(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)wcschr((const wchar_t *)(uintptr_t)SYSV_ARG0(c), (wchar_t)SYSV_ARG1(c))); }
static int32_t shim_wmemchr(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)wmemchr((const wchar_t *)(uintptr_t)SYSV_ARG0(c), (wchar_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_btowc(SeCpu *c) { return sysv_ret(c, (uint64_t)btowc((int)SYSV_ARG0(c))); }
static int32_t shim_wctob(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)wctob((wint_t)SYSV_ARG0(c))); }
static int32_t shim_mbrtowc(SeCpu *c) { return sysv_ret(c, (uint64_t)mbrtowc((wchar_t *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c), (mbstate_t *)(uintptr_t)SYSV_ARG3(c))); }
static int32_t shim_wcrtomb(SeCpu *c) { return sysv_ret(c, (uint64_t)wcrtomb((char *)(uintptr_t)SYSV_ARG0(c), (wchar_t)SYSV_ARG1(c), (mbstate_t *)(uintptr_t)SYSV_ARG2(c))); }
static int32_t shim_mbtowc(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)mbtowc((wchar_t *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_mbsrtowcs(SeCpu *c) { return sysv_ret(c, (uint64_t)mbsrtowcs((wchar_t *)(uintptr_t)SYSV_ARG0(c), (const char **)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c), (mbstate_t *)(uintptr_t)SYSV_ARG3(c))); }
static int32_t shim_mbsnrtowcs(SeCpu *c) { return sysv_ret(c, (uint64_t)mbsnrtowcs((wchar_t *)(uintptr_t)SYSV_ARG0(c), (const char **)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c), (size_t)SYSV_ARG3(c), (mbstate_t *)(uintptr_t)SYSV_ARG4(c))); }
static int32_t shim_wcsnrtombs(SeCpu *c) { return sysv_ret(c, (uint64_t)wcsnrtombs((char *)(uintptr_t)SYSV_ARG0(c), (const wchar_t **)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c), (size_t)SYSV_ARG3(c), (mbstate_t *)(uintptr_t)SYSV_ARG4(c))); }
static int32_t shim_wcstombs(SeCpu *c) { return sysv_ret(c, (uint64_t)wcstombs((char *)(uintptr_t)SYSV_ARG0(c), (const wchar_t *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_tolower_l(SeCpu *c) { return sysv_ret(c, (uint64_t)tolower((int)SYSV_ARG0(c))); }
static int32_t shim_toupper_l(SeCpu *c) { return sysv_ret(c, (uint64_t)toupper((int)SYSV_ARG0(c))); }
static int32_t shim_towlower_l(SeCpu *c) { return sysv_ret(c, (uint64_t)towlower((wint_t)SYSV_ARG0(c))); }
static int32_t shim_towupper_l(SeCpu *c) { return sysv_ret(c, (uint64_t)towupper((wint_t)SYSV_ARG0(c))); }
static int32_t shim_iswalpha_l(SeCpu *c) { return sysv_ret(c, (uint64_t)iswalpha((wint_t)SYSV_ARG0(c))); }
static int32_t shim_iswblank_l(SeCpu *c) { return sysv_ret(c, (uint64_t)iswblank((wint_t)SYSV_ARG0(c))); }
static int32_t shim_iswcntrl_l(SeCpu *c) { return sysv_ret(c, (uint64_t)iswcntrl((wint_t)SYSV_ARG0(c))); }
static int32_t shim_iswdigit_l(SeCpu *c) { return sysv_ret(c, (uint64_t)iswdigit((wint_t)SYSV_ARG0(c))); }
static int32_t shim_iswlower_l(SeCpu *c) { return sysv_ret(c, (uint64_t)iswlower((wint_t)SYSV_ARG0(c))); }
static int32_t shim_iswprint_l(SeCpu *c) { return sysv_ret(c, (uint64_t)iswprint((wint_t)SYSV_ARG0(c))); }
static int32_t shim_iswpunct_l(SeCpu *c) { return sysv_ret(c, (uint64_t)iswpunct((wint_t)SYSV_ARG0(c))); }
static int32_t shim_iswspace_l(SeCpu *c) { return sysv_ret(c, (uint64_t)iswspace((wint_t)SYSV_ARG0(c))); }
static int32_t shim_iswupper_l(SeCpu *c) { return sysv_ret(c, (uint64_t)iswupper((wint_t)SYSV_ARG0(c))); }
static int32_t shim_iswxdigit_l(SeCpu *c) { return sysv_ret(c, (uint64_t)iswxdigit((wint_t)SYSV_ARG0(c))); }
static int32_t shim_strcoll_l(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)strcmp((const char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_wcscoll_l(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)wcscmp((const wchar_t *)(uintptr_t)SYSV_ARG0(c), (const wchar_t *)(uintptr_t)SYSV_ARG1(c))); }
static int32_t shim_strxfrm_l(SeCpu *c) { return sysv_ret(c, (uint64_t)strxfrm((char *)(uintptr_t)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }
static int32_t shim_wcsxfrm_l(SeCpu *c) { return sysv_ret(c, (uint64_t)wcsxfrm((wchar_t *)(uintptr_t)SYSV_ARG0(c), (const wchar_t *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c))); }

/* Sockets, Pipes, Eventfd, Epoll, Poll */
static int32_t shim_pipe(SeCpu *c) {
    int r = pipe((int *)(uintptr_t)SYSV_ARG0(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_eventfd(SeCpu *c) {
    int r = eventfd((unsigned int)SYSV_ARG0(c), (int)SYSV_ARG1(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_eventfd_read(SeCpu *c) {
    eventfd_t val = 0;
    int r = (read((int)SYSV_ARG0(c), &val, sizeof(val)) == sizeof(val)) ? 0 : -1;
    if (r == 0 && SYSV_ARG1(c)) *(uint64_t *)(uintptr_t)SYSV_ARG1(c) = val;
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_eventfd_write(SeCpu *c) {
    eventfd_t val = SYSV_ARG1(c);
    int r = (write((int)SYSV_ARG0(c), &val, sizeof(val)) == sizeof(val)) ? 0 : -1;
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_timerfd_create(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)timerfd_create((int)SYSV_ARG0(c), (int)SYSV_ARG1(c))); }
static int32_t shim_timerfd_settime(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)timerfd_settime((int)SYSV_ARG0(c), (int)SYSV_ARG1(c), (const struct itimerspec *)(uintptr_t)SYSV_ARG2(c), (struct itimerspec *)(uintptr_t)SYSV_ARG3(c))); }
static int32_t shim_epoll_create(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)epoll_create((int)SYSV_ARG0(c))); }
static int32_t shim_epoll_create1(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)epoll_create1((int)SYSV_ARG0(c))); }
static int32_t shim_epoll_ctl(SeCpu *c) {
    /* x86-64 struct epoll_event is PACKED (12 bytes: u32 events, u64 data)!
     * On ARM64 Linux struct epoll_event is 16 bytes (4 bytes pad). Convert cleanly! */
    const uint8_t *gev = (const uint8_t *)(uintptr_t)SYSV_ARG3(c);
    struct epoll_event hev;
    struct epoll_event *hevp = NULL;
    if (gev) {
        memcpy(&hev.events, gev, 4);
        memcpy(&hev.data.u64, gev + 4, 8);
        hevp = &hev;
    }
    int r = epoll_ctl((int)SYSV_ARG0(c), (int)SYSV_ARG1(c), (int)SYSV_ARG2(c), hevp);
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_epoll_wait(SeCpu *c) {
    int fd = (int)SYSV_ARG0(c);
    uint8_t *gevs = (uint8_t *)(uintptr_t)SYSV_ARG1(c);
    int maxev = (int)SYSV_ARG2(c);
    int timeout = (int)SYSV_ARG3(c);
    if (maxev <= 0) return sysv_ret(c, 0);
    if (maxev > 256) maxev = 256;
    struct epoll_event hevs[256];
    int n = epoll_wait(fd, hevs, maxev, timeout);
    if (n > 0 && gevs) {
        for (int i = 0; i < n; i++) {
            memcpy(gevs + i * 12, &hevs[i].events, 4);
            memcpy(gevs + i * 12 + 4, &hevs[i].data.u64, 8);
        }
    } else if (n < 0) {
        sync_errno();
    }
    return sysv_ret(c, (uint64_t)(int64_t)n);
}
static int32_t shim_poll(SeCpu *c) {
    int r = poll((struct pollfd *)(uintptr_t)SYSV_ARG0(c), (nfds_t)SYSV_ARG1(c), (int)SYSV_ARG2(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_select(SeCpu *c) {
    int r = select((int)SYSV_ARG0(c), (fd_set *)(uintptr_t)SYSV_ARG1(c),
                   (fd_set *)(uintptr_t)SYSV_ARG2(c), (fd_set *)(uintptr_t)SYSV_ARG3(c),
                   (struct timeval *)(uintptr_t)SYSV_ARG4(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_socket(SeCpu *c) {
    int r = socket((int)SYSV_ARG0(c), (int)SYSV_ARG1(c), (int)SYSV_ARG2(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_socketpair(SeCpu *c) {
    int r = socketpair((int)SYSV_ARG0(c), (int)SYSV_ARG1(c), (int)SYSV_ARG2(c), (int *)(uintptr_t)SYSV_ARG3(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_bind(SeCpu *c) { int r = bind((int)SYSV_ARG0(c), (const struct sockaddr *)(uintptr_t)SYSV_ARG1(c), (socklen_t)SYSV_ARG2(c)); if (r < 0) sync_errno(); return sysv_ret(c, (uint64_t)(int64_t)r); }
static int32_t shim_connect(SeCpu *c) { int r = connect((int)SYSV_ARG0(c), (const struct sockaddr *)(uintptr_t)SYSV_ARG1(c), (socklen_t)SYSV_ARG2(c)); if (r < 0) sync_errno(); return sysv_ret(c, (uint64_t)(int64_t)r); }
static int32_t shim_shutdown(SeCpu *c) { int r = shutdown((int)SYSV_ARG0(c), (int)SYSV_ARG1(c)); if (r < 0) sync_errno(); return sysv_ret(c, (uint64_t)(int64_t)r); }
static int32_t shim_send(SeCpu *c) { ssize_t r = send((int)SYSV_ARG0(c), (const void *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c), (int)SYSV_ARG3(c)); if (r < 0) sync_errno(); return sysv_ret(c, (uint64_t)r); }
static int32_t shim_recv(SeCpu *c) { ssize_t r = recv((int)SYSV_ARG0(c), (void *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c), (int)SYSV_ARG3(c)); if (r < 0) sync_errno(); return sysv_ret(c, (uint64_t)r); }
static int32_t shim_sendto(SeCpu *c) { ssize_t r = sendto((int)SYSV_ARG0(c), (const void *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c), (int)SYSV_ARG3(c), (const struct sockaddr *)(uintptr_t)SYSV_ARG4(c), (socklen_t)SYSV_ARG5(c)); if (r < 0) sync_errno(); return sysv_ret(c, (uint64_t)r); }
static int32_t shim_recvfrom(SeCpu *c) { ssize_t r = recvfrom((int)SYSV_ARG0(c), (void *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c), (int)SYSV_ARG3(c), (struct sockaddr *)(uintptr_t)SYSV_ARG4(c), (socklen_t *)(uintptr_t)SYSV_ARG5(c)); if (r < 0) sync_errno(); return sysv_ret(c, (uint64_t)r); }
static int32_t shim_setsockopt(SeCpu *c) { int r = setsockopt((int)SYSV_ARG0(c), (int)SYSV_ARG1(c), (int)SYSV_ARG2(c), (const void *)(uintptr_t)SYSV_ARG3(c), (socklen_t)SYSV_ARG4(c)); if (r < 0) sync_errno(); return sysv_ret(c, (uint64_t)(int64_t)r); }
static int32_t shim_getsockopt(SeCpu *c) { int r = getsockopt((int)SYSV_ARG0(c), (int)SYSV_ARG1(c), (int)SYSV_ARG2(c), (void *)(uintptr_t)SYSV_ARG3(c), (socklen_t *)(uintptr_t)SYSV_ARG4(c)); if (r < 0) sync_errno(); return sysv_ret(c, (uint64_t)(int64_t)r); }
static int32_t shim_getsockname(SeCpu *c) { int r = getsockname((int)SYSV_ARG0(c), (struct sockaddr *)(uintptr_t)SYSV_ARG1(c), (socklen_t *)(uintptr_t)SYSV_ARG2(c)); if (r < 0) sync_errno(); return sysv_ret(c, (uint64_t)(int64_t)r); }
static int32_t shim_getpeername(SeCpu *c) { int r = getpeername((int)SYSV_ARG0(c), (struct sockaddr *)(uintptr_t)SYSV_ARG1(c), (socklen_t *)(uintptr_t)SYSV_ARG2(c)); if (r < 0) sync_errno(); return sysv_ret(c, (uint64_t)(int64_t)r); }
static int32_t shim_inet_pton(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)inet_pton((int)SYSV_ARG0(c), (const char *)(uintptr_t)SYSV_ARG1(c), (void *)(uintptr_t)SYSV_ARG2(c))); }
static int32_t shim_inet_ntop(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)inet_ntop((int)SYSV_ARG0(c), (const void *)(uintptr_t)SYSV_ARG1(c), (char *)(uintptr_t)SYSV_ARG2(c), (socklen_t)SYSV_ARG3(c))); }
static int32_t shim_inet_addr(SeCpu *c) { return sysv_ret(c, (uint64_t)inet_addr((const char *)(uintptr_t)SYSV_ARG0(c))); }
static int32_t shim_inet_ntoa(SeCpu *c) {
    struct in_addr in;
    in.s_addr = (in_addr_t)(uint32_t)SYSV_ARG0(c);
    static __thread char ntoa_buf[32];
    const char *s = inet_ntop(AF_INET, &in, ntoa_buf, sizeof(ntoa_buf));
    return sysv_ret(c, (uint64_t)(uintptr_t)(s ? s : "0.0.0.0"));
}
static int32_t shim_getifaddrs(SeCpu *c) {
    struct ifaddrs **out = (struct ifaddrs **)(uintptr_t)SYSV_ARG0(c);
    int r = getifaddrs(out);
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_freeifaddrs(SeCpu *c) {
    freeifaddrs((struct ifaddrs *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret_void(c);
}
static int32_t shim_getnameinfo(SeCpu *c) {
    int r = getnameinfo((const struct sockaddr *)(uintptr_t)SYSV_ARG0(c),
                        (socklen_t)SYSV_ARG1(c),
                        (char *)(uintptr_t)SYSV_ARG2(c), (socklen_t)SYSV_ARG3(c),
                        (char *)(uintptr_t)SYSV_ARG4(c), (socklen_t)SYSV_ARG5(c),
                        (int)sysv_stack_arg(c, 0));
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_pselect(SeCpu *c) {
    int r = pselect((int)SYSV_ARG0(c), (fd_set *)(uintptr_t)SYSV_ARG1(c),
                    (fd_set *)(uintptr_t)SYSV_ARG2(c), (fd_set *)(uintptr_t)SYSV_ARG3(c),
                    (const struct timespec *)(uintptr_t)SYSV_ARG4(c),
                    (const sigset_t *)(uintptr_t)SYSV_ARG5(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)(int64_t)r);
}
static int32_t shim_recvmsg(SeCpu *c) {
    ssize_t r = recvmsg((int)SYSV_ARG0(c), (struct msghdr *)(uintptr_t)SYSV_ARG1(c), (int)SYSV_ARG2(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)r);
}
static int32_t shim_sendmsg(SeCpu *c) {
    ssize_t r = sendmsg((int)SYSV_ARG0(c), (const struct msghdr *)(uintptr_t)SYSV_ARG1(c), (int)SYSV_ARG2(c));
    if (r < 0) sync_errno();
    return sysv_ret(c, (uint64_t)r);
}
typedef struct X86Passwd {
    char *pw_name;
    char *pw_passwd;
    uint32_t pw_uid;
    uint32_t pw_gid;
    char *pw_gecos;
    char *pw_dir;
    char *pw_shell;
} X86Passwd;

static X86Passwd g_fake_pw = { "player", "x", 1000, 1000, "Player", "/tmp", "/bin/sh" };

static int32_t shim_getpwuid(SeCpu *c) {
    g_fake_pw.pw_dir = g_bg3_user_dir[0] ? g_bg3_user_dir : "/tmp";
    g_fake_pw.pw_uid = (uint32_t)getuid();
    g_fake_pw.pw_gid = (uint32_t)getgid();
    return sysv_ret(c, (uint64_t)(uintptr_t)&g_fake_pw);
}
static int32_t shim_getpwuid_r(SeCpu *c) {
    X86Passwd *pwd = (X86Passwd *)(uintptr_t)SYSV_ARG1(c);
    char *buf = (char *)(uintptr_t)SYSV_ARG2(c);
    size_t buflen = (size_t)SYSV_ARG3(c);
    X86Passwd **res = (X86Passwd **)(uintptr_t)SYSV_ARG4(c);
    const char *dir = g_bg3_user_dir[0] ? g_bg3_user_dir : "/tmp";
    if (!pwd || !buf || buflen < 64) {
        if (res) *res = NULL;
        return sysv_ret(c, ERANGE);
    }
    size_t off = 0;
    size_t l1 = (size_t)snprintf(buf + off, buflen - off, "player") + 1;
    pwd->pw_name = buf + off; off += l1;
    pwd->pw_passwd = "x";
    pwd->pw_uid = (uint32_t)getuid();
    pwd->pw_gid = (uint32_t)getgid();
    pwd->pw_gecos = "Player";
    if (off < buflen) {
        size_t l2 = (size_t)snprintf(buf + off, buflen - off, "%s", dir) + 1;
        pwd->pw_dir = buf + off; off += l2;
    } else {
        pwd->pw_dir = g_bg3_user_dir;
    }
    pwd->pw_shell = "/bin/sh";
    if (res) *res = pwd;
    return sysv_ret(c, 0);
}
static int32_t shim___xpg_basename(SeCpu *c) {
    char *p = (char *)(uintptr_t)SYSV_ARG0(c);
    if (!p || !*p) return sysv_ret(c, (uint64_t)(uintptr_t)".");
    char *s = strrchr(p, '/');
    return sysv_ret(c, (uint64_t)(uintptr_t)(s ? s + 1 : p));
}

/* ============================================================================
 * libm Math Shims (SysV passes double/float in xmm0, xmm1 and returns in xmm0!)
 * ============================================================================ */

#define DEF_MATH_D1(name) static int32_t shim_##name(SeCpu *c) { sysv_fret_d(c, name(sysv_farg_d(c, 0))); return sysv_ret_void(c); }
#define DEF_MATH_F1(name) static int32_t shim_##name(SeCpu *c) { sysv_fret_f(c, name(sysv_farg_f(c, 0))); return sysv_ret_void(c); }
#define DEF_MATH_D2(name) static int32_t shim_##name(SeCpu *c) { sysv_fret_d(c, name(sysv_farg_d(c, 0), sysv_farg_d(c, 1))); return sysv_ret_void(c); }
#define DEF_MATH_F2(name) static int32_t shim_##name(SeCpu *c) { sysv_fret_f(c, name(sysv_farg_f(c, 0), sysv_farg_f(c, 1))); return sysv_ret_void(c); }

DEF_MATH_D1(sin)   DEF_MATH_F1(sinf)
DEF_MATH_D1(cos)   DEF_MATH_F1(cosf)
DEF_MATH_D1(tan)   DEF_MATH_F1(tanf)
DEF_MATH_D1(asin)  DEF_MATH_F1(asinf)
DEF_MATH_D1(acos)  DEF_MATH_F1(acosf)
DEF_MATH_F1(atanf)
DEF_MATH_D2(atan2) DEF_MATH_F2(atan2f)
DEF_MATH_D1(exp)   DEF_MATH_F1(expf)
DEF_MATH_D1(exp2)  DEF_MATH_F1(exp2f)
DEF_MATH_D1(log)   DEF_MATH_F1(logf)
DEF_MATH_D1(log2)  DEF_MATH_F1(log2f)
DEF_MATH_D1(log10) DEF_MATH_F1(log10f)
DEF_MATH_D2(pow)   DEF_MATH_F2(powf)
DEF_MATH_D1(sqrt)  DEF_MATH_F1(sqrtf)
DEF_MATH_D1(ceil)  DEF_MATH_F1(ceilf)
DEF_MATH_F1(floorf)
DEF_MATH_D2(fmod)  DEF_MATH_F2(fmodf)
DEF_MATH_F1(cbrtf)

static int32_t shim_lround(SeCpu *c) { return sysv_ret(c, (uint64_t)lround(sysv_farg_d(c, 0))); }
static int32_t shim_lroundf(SeCpu *c) { return sysv_ret(c, (uint64_t)lroundf(sysv_farg_f(c, 0))); }
static int32_t shim_ilogb(SeCpu *c) { return sysv_ret(c, (uint64_t)(int64_t)ilogb(sysv_farg_d(c, 0))); }
static int32_t shim_frexp(SeCpu *c) {
    int *exp_out = (int *)(uintptr_t)SYSV_ARG0(c);
    sysv_fret_d(c, frexp(sysv_farg_d(c, 0), exp_out));
    return sysv_ret_void(c);
}
static int32_t shim_ldexp(SeCpu *c) {
    sysv_fret_d(c, ldexp(sysv_farg_d(c, 0), (int)SYSV_ARG0(c)));
    return sysv_ret_void(c);
}

/* setjmp / longjmp */
static int32_t shim__setjmp(SeCpu *c) {
    uint64_t *jb = (uint64_t *)(uintptr_t)SYSV_ARG0(c);
    if (jb) {
        jb[0] = c->r[R_RBX];
        jb[1] = c->r[R_RBP];
        jb[2] = c->r[R_R12];
        jb[3] = c->r[R_R13];
        jb[4] = c->r[R_R14];
        jb[5] = c->r[R_R15];
        jb[6] = c->r[R_RSP] + 8;
        jb[7] = *(const uint64_t *)(uintptr_t)c->r[R_RSP];
    }
    return sysv_ret(c, 0);
}
static int32_t shim_longjmp(SeCpu *c) {
    const uint64_t *jb = (const uint64_t *)(uintptr_t)SYSV_ARG0(c);
    int val = (int)SYSV_ARG1(c);
    if (val == 0) val = 1;
    if (jb) {
        c->r[R_RBX] = jb[0];
        c->r[R_RBP] = jb[1];
        c->r[R_R12] = jb[2];
        c->r[R_R13] = jb[3];
        c->r[R_R14] = jb[4];
        c->r[R_R15] = jb[5];
        c->r[R_RSP] = jb[6];
        c->rip = jb[7];
        c->r[R_RAX] = (uint64_t)(int64_t)val;
        return SE_TAIL_PENDING;
    }
    return sysv_ret(c, (uint64_t)(int64_t)val);
}

static uint64_t fast_errno_location(void) {
    Bg3ThreadState *ts = bg3_current_thread();
    static int fallback_errno = 0;
    return (uint64_t)(uintptr_t)(ts ? &ts->guest_errno : &fallback_errno);
}
static uint64_t fast_sched_yield(void) {
    bg3_smart_yield();
    return 0;
}
static uint64_t fast_clock_gettime(uint64_t clkid, uint64_t tp) {
    static __thread uint64_t tls_cg_last_ns = 0;
    static __thread uint32_t tls_cg_streak = 0;
    struct timespec *ts = (struct timespec *)(uintptr_t)tp;
    int r = clock_gettime((clockid_t)clkid, ts);
    if (__builtin_expect(r < 0, 0)) {
        sync_errno();
        return (uint64_t)(int64_t)r;
    }
    /* Detect busy-wait clock_gettime() spin-polling loops (e.g. BG3 WT/High/WT_0 polling
     * CLOCK_MONOTONIC millions of times/sec at 100% core load). Only triggers after 128+
     * consecutive calls spaced < 2 us apart — zero overhead on normal frame/AI timing! */
    if (__builtin_expect(
            ts != NULL && (clkid == CLOCK_MONOTONIC || clkid == CLOCK_MONOTONIC_RAW), 1)) {
        uint64_t ns = (uint64_t)ts->tv_sec * 1000000000ULL + (uint64_t)ts->tv_nsec;
        if (ns - tls_cg_last_ns < 2000ULL) {
            uint32_t s = ++tls_cg_streak;
            if (__builtin_expect(s >= 128u, 0)) {
                struct timespec req = { 0, 50000 }; /* 50 us cool WFI micro-nap */
                nanosleep(&req, NULL);
                clock_gettime((clockid_t)clkid, ts);
                ns = (uint64_t)ts->tv_sec * 1000000000ULL + (uint64_t)ts->tv_nsec;
                tls_cg_streak = 64u;
            }
        } else {
            tls_cg_streak = 0;
        }
        tls_cg_last_ns = ns;
    }
    return 0;
}
static uint64_t fast_aligned_alloc(uint64_t align, uint64_t sz) {
    void *p = NULL;
    if (align < sizeof(void *)) align = sizeof(void *);
    if (posix_memalign(&p, (size_t)align, (size_t)sz) != 0) p = NULL;
    return (uint64_t)(uintptr_t)p;
}

void bg3_register_libc_shims(void) {
    init_glibc_ctype_tables();

    /* CRT / TLS / DL */
    bg3_register_trampoline("__libc_start_main", shim___libc_start_main);
    bg3_register_fast_trampoline("__errno_location", shim___errno_location, (const void *)fast_errno_location);
    bg3_register_trampoline("__tls_get_addr", shim___tls_get_addr);
    bg3_register_trampoline("__cxa_atexit", shim___cxa_atexit);
    bg3_register_trampoline("__cxa_finalize", shim___cxa_finalize);
    bg3_register_trampoline("__cxa_thread_atexit_impl", shim___cxa_thread_atexit_impl);
    bg3_register_trampoline("__register_atfork", shim___register_atfork);
    bg3_register_trampoline("__assert_fail", shim___assert_fail);
    bg3_register_trampoline("dl_iterate_phdr", shim_dl_iterate_phdr);
    bg3_register_trampoline("dladdr", shim_dladdr);
    bg3_register_trampoline("dlopen", shim_dlopen);
    bg3_register_trampoline("dlsym", shim_dlsym);
    bg3_register_trampoline("dlclose", shim_dlclose);
    bg3_register_trampoline("dlerror", shim_dlerror);

    /* ctype */
    bg3_register_trampoline("__ctype_b_loc", shim___ctype_b_loc);
    bg3_register_trampoline("__ctype_tolower_loc", shim___ctype_tolower_loc);
    bg3_register_trampoline("__ctype_toupper_loc", shim___ctype_toupper_loc);
    bg3_register_trampoline("__ctype_get_mb_cur_max", shim___ctype_get_mb_cur_max);

    /* printf / scanf */
    bg3_register_trampoline("snprintf", shim_snprintf);
    bg3_register_trampoline("sprintf", shim_sprintf);
    bg3_register_trampoline("vsnprintf", shim_vsnprintf);
    bg3_register_trampoline("fprintf", shim_fprintf);
    bg3_register_trampoline("vfprintf", shim_vfprintf);
    bg3_register_trampoline("vasprintf", shim_vasprintf);
    bg3_register_trampoline("vswprintf", shim_vswprintf);
    bg3_register_trampoline("fwprintf", shim_noop0);
    bg3_register_trampoline("fscanf", shim_fscanf);
    bg3_register_trampoline("__isoc99_fscanf", shim_fscanf);
    bg3_register_trampoline("sscanf", shim_sscanf);
    bg3_register_trampoline("__isoc99_sscanf", shim_sscanf);
    bg3_register_trampoline("vsscanf", shim_vsscanf);

    /* Memory (zero-SeCpu fast-sysv for hot allocators!) */
    bg3_register_fast_trampoline("malloc", shim_malloc, (const void *)malloc);
    bg3_register_fast_trampoline("calloc", shim_calloc, (const void *)calloc);
    bg3_register_fast_trampoline("realloc", shim_realloc, (const void *)realloc);
    bg3_register_fast_trampoline("free", shim_free, (const void *)free);
    bg3_register_fast_trampoline("posix_memalign", shim_posix_memalign, (const void *)posix_memalign);
    bg3_register_fast_trampoline("aligned_alloc", shim_aligned_alloc, (const void *)fast_aligned_alloc);
    bg3_register_fast_trampoline("memalign", shim_memalign, (const void *)fast_aligned_alloc);
    bg3_register_fast_trampoline("malloc_usable_size", shim_malloc_usable_size, (const void *)malloc_usable_size);
    bg3_register_trampoline("mmap64", shim_mmap64);
    bg3_register_trampoline("mmap", shim_mmap64);
    bg3_register_trampoline("munmap", shim_munmap);
    bg3_register_trampoline("mprotect", shim_mprotect);
    bg3_register_trampoline("madvise", shim_madvise);

    /* Strings & Conversion (zero-SeCpu fast-sysv directly to Bionic NEON!) */
    bg3_register_fast_trampoline("memcpy", shim_memcpy, (const void *)memcpy);
    bg3_register_fast_trampoline("memmove", shim_memmove, (const void *)memmove);
    bg3_register_fast_trampoline("memset", shim_memset, (const void *)memset);
    bg3_register_fast_trampoline("memcmp", shim_memcmp, (const void *)memcmp);
    bg3_register_fast_trampoline("bcmp", shim_memcmp, (const void *)memcmp);
    bg3_register_fast_trampoline("memchr", shim_memchr, (const void *)memchr);
    bg3_register_fast_trampoline("strlen", shim_strlen, (const void *)strlen);
    bg3_register_fast_trampoline("strnlen", shim_strnlen, (const void *)strnlen);
    bg3_register_fast_trampoline("strcmp", shim_strcmp, (const void *)strcmp);
    bg3_register_fast_trampoline("strncmp", shim_strncmp, (const void *)strncmp);
    bg3_register_fast_trampoline("strcasecmp", shim_strcasecmp, (const void *)strcasecmp);
    bg3_register_fast_trampoline("strncasecmp", shim_strncasecmp, (const void *)strncasecmp);
    bg3_register_fast_trampoline("strcpy", shim_strcpy, (const void *)strcpy);
    bg3_register_fast_trampoline("strncpy", shim_strncpy, (const void *)strncpy);
    bg3_register_fast_trampoline("stpcpy", shim_stpcpy, (const void *)stpcpy);
    bg3_register_fast_trampoline("strcat", shim_strcat, (const void *)strcat);
    bg3_register_fast_trampoline("strncat", shim_strncat, (const void *)strncat);
    bg3_register_fast_trampoline("strchr", shim_strchr, (const void *)strchr);
    bg3_register_fast_trampoline("strrchr", shim_strrchr, (const void *)strrchr);
    bg3_register_fast_trampoline("strstr", shim_strstr, (const void *)strstr);
    bg3_register_trampoline("strpbrk", shim_strpbrk);
    bg3_register_trampoline("strspn", shim_strspn);
    bg3_register_trampoline("strcspn", shim_strcspn);
    bg3_register_trampoline("strdup", shim_strdup);
    bg3_register_trampoline("strtok", shim_strtok);
    bg3_register_trampoline("strtok_r", shim_strtok_r);
    bg3_register_trampoline("strerror", shim_strerror);
    bg3_register_trampoline("strerror_r", shim___xpg_strerror_r);
    bg3_register_trampoline("__xpg_strerror_r", shim___xpg_strerror_r);
    bg3_register_trampoline("strsignal", shim_strsignal);
    bg3_register_trampoline("strtol", shim_strtol);
    bg3_register_trampoline("strtoul", shim_strtoul);
    bg3_register_trampoline("strtoll", shim_strtoll);
    bg3_register_trampoline("strtoll_l", shim_strtoll);
    bg3_register_trampoline("strtoull", shim_strtoull);
    bg3_register_trampoline("strtoull_l", shim_strtoull);
    bg3_register_trampoline("strtod", shim_strtod);
    bg3_register_trampoline("strtod_l", shim_strtod);
    bg3_register_trampoline("strtold_l", shim_strtod);
    bg3_register_trampoline("strtof", shim_strtof);
    bg3_register_trampoline("qsort", shim_qsort);
    bg3_register_trampoline("__xpg_basename", shim___xpg_basename);

    /* Files / Dirs / STDIO */
    bg3_register_trampoline("open", shim_open);
    bg3_register_trampoline("open64", shim_open);
    bg3_register_trampoline("creat64", shim_creat64);
    bg3_register_trampoline("close", shim_close);
    bg3_register_trampoline("read", shim_read);
    bg3_register_trampoline("pread64", shim_pread64);
    bg3_register_trampoline("write", shim_write);
    bg3_register_trampoline("writev", shim_writev);
    bg3_register_trampoline("lseek64", shim_lseek64);
    bg3_register_trampoline("ftruncate64", shim_ftruncate64);
    bg3_register_trampoline("fdatasync", shim_fdatasync);
    bg3_register_trampoline("flock", shim_flock);
    bg3_register_trampoline("fcntl64", shim_fcntl64);
    bg3_register_trampoline("ioctl", shim_ioctl);
    bg3_register_trampoline("isatty", shim_isatty);
    bg3_register_trampoline("access", shim_access);
    bg3_register_trampoline("__xstat64", shim___xstat64);
    bg3_register_trampoline("__lxstat64", shim___lxstat64);
    bg3_register_trampoline("__fxstat64", shim___fxstat64);
    bg3_register_trampoline("mkdir", shim_mkdir);
    bg3_register_trampoline("rmdir", shim_rmdir);
    bg3_register_trampoline("unlink", shim_unlink);
    bg3_register_trampoline("remove", shim_remove);
    bg3_register_trampoline("rename", shim_rename);
    bg3_register_trampoline("chmod", shim_chmod);
    bg3_register_trampoline("fchmod", shim_fchmod);
    bg3_register_trampoline("chown", shim_chown);
    bg3_register_trampoline("readlink", shim_readlink);
    bg3_register_trampoline("getcwd", shim_getcwd);
    bg3_register_trampoline("opendir", shim_opendir);
    bg3_register_trampoline("closedir", shim_closedir);
    bg3_register_trampoline("dirfd", shim_dirfd);
    bg3_register_trampoline("readdir64", shim_readdir64);
    bg3_register_trampoline("sendfile64", shim_sendfile64);
    bg3_register_trampoline("utimes", shim_utimes);

    bg3_register_trampoline("fopen", shim_fopen);
    bg3_register_trampoline("fopen64", shim_fopen);
    bg3_register_trampoline("fdopen", shim_fdopen);
    bg3_register_trampoline("freopen64", shim_freopen64);
    bg3_register_trampoline("fclose", shim_fclose);
    bg3_register_trampoline("fread", shim_fread);
    bg3_register_trampoline("fwrite", shim_fwrite);
    bg3_register_trampoline("fflush", shim_fflush);
    bg3_register_trampoline("fseek", shim_fseek);
    bg3_register_trampoline("fseeko", shim_fseek);
    bg3_register_trampoline("fseeko64", shim_fseek);
    bg3_register_trampoline("ftell", shim_ftell);
    bg3_register_trampoline("ftello", shim_ftell);
    bg3_register_trampoline("rewind", shim_rewind);
    bg3_register_trampoline("feof", shim_feof);
    bg3_register_trampoline("ferror", shim_ferror);
    bg3_register_trampoline("clearerr", shim_clearerr);
    bg3_register_trampoline("fileno", shim_fileno);
    bg3_register_trampoline("fgetc", shim_fgetc);
    bg3_register_trampoline("getc", shim_fgetc);
    bg3_register_trampoline("ungetc", shim_ungetc);
    bg3_register_trampoline("fgets", shim_fgets);
    bg3_register_trampoline("fputc", shim_fputc);
    bg3_register_trampoline("fputs", shim_fputs);
    bg3_register_trampoline("puts", shim_puts);
    bg3_register_trampoline("setvbuf", shim_setvbuf);
    bg3_register_trampoline("perror", shim_perror);

    /* System / Env / Time / Process */
    bg3_register_trampoline("getenv", shim_getenv);
    bg3_register_trampoline("sysconf", shim_sysconf);
    bg3_register_trampoline("getpagesize", shim_getpagesize);
    bg3_register_trampoline("getdtablesize", shim_getdtablesize);
    bg3_register_trampoline("sysinfo", shim_sysinfo);
    bg3_register_trampoline("uname", shim_uname);
    bg3_register_trampoline("getpid", shim_getpid);
    bg3_register_trampoline("getppid", shim_getppid);
    bg3_register_trampoline("getuid", shim_getuid);
    bg3_register_trampoline("geteuid", shim_geteuid);
    bg3_register_trampoline("gethostname", shim_gethostname);
    bg3_register_trampoline("getrandom", shim_getrandom);
    bg3_register_trampoline("getrlimit64", shim_getrlimit64);
    bg3_register_trampoline("setrlimit64", shim_setrlimit64);
    bg3_register_trampoline("getrusage", shim_getrusage);
    bg3_register_trampoline("getpriority", shim_getpriority);
    bg3_register_trampoline("setpriority", shim_setpriority);
    bg3_register_fast_trampoline("sched_yield", shim_sched_yield, (const void *)fast_sched_yield);
    bg3_register_trampoline("sched_get_priority_max", shim_sched_get_priority_max);
    bg3_register_trampoline("sched_get_priority_min", shim_sched_get_priority_min);
    bg3_register_trampoline("sched_getscheduler", shim_sched_getscheduler);
    bg3_register_trampoline("sched_setaffinity", shim_sched_setaffinity);
    bg3_register_trampoline("__sched_cpualloc", shim___sched_cpualloc);
    bg3_register_trampoline("__sched_cpufree", shim___sched_cpufree);
    bg3_register_trampoline("prctl", shim_prctl);
    bg3_register_trampoline("syscall", shim_syscall_fn);
    bg3_register_trampoline("getpwuid", shim_getpwuid);
    bg3_register_trampoline("getpwuid_r", shim_getpwuid_r);
    bg3_register_trampoline("getpwnam", shim_getpwuid);

    bg3_register_fast_trampoline("clock_gettime", shim_clock_gettime, (const void *)fast_clock_gettime);
    bg3_register_fast_trampoline("gettimeofday", shim_gettimeofday, (const void *)gettimeofday);
    bg3_register_fast_trampoline("time", shim_time, (const void *)time);
    bg3_register_fast_trampoline("clock", shim_clock, (const void *)clock);
    bg3_register_trampoline("nanosleep", shim_nanosleep);
    bg3_register_trampoline("usleep", shim_usleep);
    bg3_register_trampoline("sleep", shim_sleep);
    bg3_register_trampoline("localtime", shim_localtime);
    bg3_register_trampoline("localtime_r", shim_localtime_r);
    bg3_register_trampoline("gmtime", shim_gmtime);
    bg3_register_trampoline("gmtime_r", shim_gmtime_r);
    bg3_register_trampoline("mktime", shim_mktime);
    bg3_register_trampoline("timegm", shim_timegm);
    bg3_register_trampoline("strftime", shim_strftime);
    bg3_register_trampoline("strftime_l", shim_strftime);
    bg3_register_trampoline("tzset", shim_tzset);
    bg3_register_trampoline("difftime", shim_difftime);

    bg3_register_trampoline("rand", shim_rand);
    bg3_register_trampoline("srand", shim_srand);
    bg3_register_trampoline("exit", shim_exit);
    bg3_register_trampoline("_exit", shim_exit);
    bg3_register_trampoline("_Exit", shim_exit);
    bg3_register_trampoline("abort", shim_abort);
    bg3_register_trampoline("signal", shim_noop0);
    bg3_register_trampoline("sigaction", shim_noop0);
    bg3_register_trampoline("sigaltstack", shim_noop0);
    bg3_register_trampoline("sigemptyset", shim_noop0);
    bg3_register_trampoline("fedisableexcept", shim_noop0);
    bg3_register_trampoline("fegetenv", shim_noop0);
    bg3_register_trampoline("fesetenv", shim_noop0);
    bg3_register_trampoline("ptrace", shim_noop_neg1);
    bg3_register_trampoline("fork", shim_noop_neg1);
    bg3_register_trampoline("posix_spawn", shim_noop_neg1);
    bg3_register_trampoline("posix_spawnp", shim_noop_neg1);
    bg3_register_trampoline("system", shim_noop_neg1);
    bg3_register_trampoline("popen", shim_noop0);
    bg3_register_trampoline("pclose", shim_noop_neg1);
    bg3_register_trampoline("shm_open", shim_noop_neg1);
    bg3_register_trampoline("shm_unlink", shim_noop_neg1);
    bg3_register_trampoline("catopen", shim_noop_neg1);
    bg3_register_trampoline("catclose", shim_noop0);

    /* Locale & Widechar */
    bg3_register_trampoline("setlocale", shim_setlocale);
    bg3_register_trampoline("newlocale", shim_newlocale);
    bg3_register_trampoline("uselocale", shim_uselocale);
    bg3_register_trampoline("freelocale", shim_freelocale);
    bg3_register_trampoline("localeconv", shim_localeconv);
    bg3_register_trampoline("wcslen", shim_wcslen);
    bg3_register_trampoline("wcscmp", shim_wcscmp);
    bg3_register_trampoline("wcschr", shim_wcschr);
    bg3_register_trampoline("wmemchr", shim_wmemchr);
    bg3_register_trampoline("btowc", shim_btowc);
    bg3_register_trampoline("wctob", shim_wctob);
    bg3_register_trampoline("mbrtowc", shim_mbrtowc);
    bg3_register_trampoline("wcrtomb", shim_wcrtomb);
    bg3_register_trampoline("mbtowc", shim_mbtowc);
    bg3_register_trampoline("mbsrtowcs", shim_mbsrtowcs);
    bg3_register_trampoline("mbsnrtowcs", shim_mbsnrtowcs);
    bg3_register_trampoline("wcsnrtombs", shim_wcsnrtombs);
    bg3_register_trampoline("wcstombs", shim_wcstombs);
    bg3_register_trampoline("tolower_l", shim_tolower_l);
    bg3_register_trampoline("toupper_l", shim_toupper_l);
    bg3_register_trampoline("towlower_l", shim_towlower_l);
    bg3_register_trampoline("towupper_l", shim_towupper_l);
    bg3_register_trampoline("iswalpha_l", shim_iswalpha_l);
    bg3_register_trampoline("iswblank_l", shim_iswblank_l);
    bg3_register_trampoline("iswcntrl_l", shim_iswcntrl_l);
    bg3_register_trampoline("iswdigit_l", shim_iswdigit_l);
    bg3_register_trampoline("iswlower_l", shim_iswlower_l);
    bg3_register_trampoline("iswprint_l", shim_iswprint_l);
    bg3_register_trampoline("iswpunct_l", shim_iswpunct_l);
    bg3_register_trampoline("iswspace_l", shim_iswspace_l);
    bg3_register_trampoline("iswupper_l", shim_iswupper_l);
    bg3_register_trampoline("iswxdigit_l", shim_iswxdigit_l);
    bg3_register_trampoline("strcoll", shim_strcoll_l);
    bg3_register_trampoline("strcoll_l", shim_strcoll_l);
    bg3_register_trampoline("wcscoll_l", shim_wcscoll_l);
    bg3_register_trampoline("strxfrm_l", shim_strxfrm_l);
    bg3_register_trampoline("wcsxfrm_l", shim_wcsxfrm_l);

    /* Polling & Sockets */
    bg3_register_trampoline("pipe", shim_pipe);
    bg3_register_trampoline("eventfd", shim_eventfd);
    bg3_register_trampoline("eventfd_read", shim_eventfd_read);
    bg3_register_trampoline("eventfd_write", shim_eventfd_write);
    bg3_register_trampoline("timerfd_create", shim_timerfd_create);
    bg3_register_trampoline("timerfd_settime", shim_timerfd_settime);
    bg3_register_trampoline("epoll_create", shim_epoll_create);
    bg3_register_trampoline("epoll_create1", shim_epoll_create1);
    bg3_register_trampoline("epoll_ctl", shim_epoll_ctl);
    bg3_register_trampoline("epoll_wait", shim_epoll_wait);
    bg3_register_trampoline("poll", shim_poll);
    bg3_register_trampoline("select", shim_select);
    bg3_register_trampoline("socket", shim_socket);
    bg3_register_trampoline("socketpair", shim_socketpair);
    bg3_register_trampoline("bind", shim_bind);
    bg3_register_trampoline("connect", shim_connect);
    bg3_register_trampoline("shutdown", shim_shutdown);
    bg3_register_trampoline("send", shim_send);
    bg3_register_trampoline("recv", shim_recv);
    bg3_register_trampoline("sendto", shim_sendto);
    bg3_register_trampoline("recvfrom", shim_recvfrom);
    bg3_register_trampoline("setsockopt", shim_setsockopt);
    bg3_register_trampoline("getsockopt", shim_getsockopt);
    bg3_register_trampoline("getsockname", shim_getsockname);
    bg3_register_trampoline("getpeername", shim_getpeername);
    bg3_register_trampoline("inet_pton", shim_inet_pton);
    bg3_register_trampoline("inet_ntop", shim_inet_ntop);
    bg3_register_trampoline("inet_addr", shim_inet_addr);
    bg3_register_trampoline("inet_ntoa", shim_inet_ntoa);
    bg3_register_trampoline("getifaddrs", shim_getifaddrs);
    bg3_register_trampoline("freeifaddrs", shim_freeifaddrs);
    bg3_register_trampoline("getnameinfo", shim_getnameinfo);
    bg3_register_trampoline("pselect", shim_pselect);
    bg3_register_trampoline("recvmsg", shim_recvmsg);
    bg3_register_trampoline("sendmsg", shim_sendmsg);

    /* Math (zero-SeCpu fast-sysv: SysV xmm0..xmm7 == AAPCS64 v0..v7, return in v0/x0!) */
    bg3_register_fast_trampoline("sin", shim_sin, (const void *)sin);
    bg3_register_fast_trampoline("sinf", shim_sinf, (const void *)sinf);
    bg3_register_fast_trampoline("cos", shim_cos, (const void *)cos);
    bg3_register_fast_trampoline("cosf", shim_cosf, (const void *)cosf);
    bg3_register_fast_trampoline("tan", shim_tan, (const void *)tan);
    bg3_register_fast_trampoline("tanf", shim_tanf, (const void *)tanf);
    bg3_register_fast_trampoline("asin", shim_asin, (const void *)asin);
    bg3_register_fast_trampoline("asinf", shim_asinf, (const void *)asinf);
    bg3_register_fast_trampoline("acos", shim_acos, (const void *)acos);
    bg3_register_fast_trampoline("acosf", shim_acosf, (const void *)acosf);
    bg3_register_fast_trampoline("atanf", shim_atanf, (const void *)atanf);
    bg3_register_fast_trampoline("atan2", shim_atan2, (const void *)atan2);
    bg3_register_fast_trampoline("atan2f", shim_atan2f, (const void *)atan2f);
    bg3_register_fast_trampoline("exp", shim_exp, (const void *)exp);
    bg3_register_fast_trampoline("expf", shim_expf, (const void *)expf);
    bg3_register_fast_trampoline("exp2", shim_exp2, (const void *)exp2);
    bg3_register_fast_trampoline("exp2f", shim_exp2f, (const void *)exp2f);
    bg3_register_fast_trampoline("log", shim_log, (const void *)log);
    bg3_register_fast_trampoline("logf", shim_logf, (const void *)logf);
    bg3_register_fast_trampoline("log2", shim_log2, (const void *)log2);
    bg3_register_fast_trampoline("log2f", shim_log2f, (const void *)log2f);
    bg3_register_fast_trampoline("log10", shim_log10, (const void *)log10);
    bg3_register_fast_trampoline("log10f", shim_log10f, (const void *)log10f);
    bg3_register_fast_trampoline("pow", shim_pow, (const void *)pow);
    bg3_register_fast_trampoline("powf", shim_powf, (const void *)powf);
    bg3_register_fast_trampoline("sqrt", shim_sqrt, (const void *)sqrt);
    bg3_register_fast_trampoline("sqrtf", shim_sqrtf, (const void *)sqrtf);
    bg3_register_fast_trampoline("ceil", shim_ceil, (const void *)ceil);
    bg3_register_fast_trampoline("ceilf", shim_ceilf, (const void *)ceilf);
    bg3_register_fast_trampoline("floorf", shim_floorf, (const void *)floorf);
    bg3_register_fast_trampoline("fmod", shim_fmod, (const void *)fmod);
    bg3_register_fast_trampoline("fmodf", shim_fmodf, (const void *)fmodf);
    bg3_register_fast_trampoline("cbrtf", shim_cbrtf, (const void *)cbrtf);
    bg3_register_fast_trampoline("lround", shim_lround, (const void *)lround);
    bg3_register_fast_trampoline("lroundf", shim_lroundf, (const void *)lroundf);
    bg3_register_fast_trampoline("ilogb", shim_ilogb, (const void *)ilogb);
    bg3_register_fast_trampoline("frexp", shim_frexp, (const void *)frexp);
    bg3_register_fast_trampoline("ldexp", shim_ldexp, (const void *)ldexp);

    /* setjmp / longjmp */
    bg3_register_trampoline("_setjmp", shim__setjmp);
    bg3_register_trampoline("setjmp", shim__setjmp);
    bg3_register_trampoline("longjmp", shim_longjmp);
}
