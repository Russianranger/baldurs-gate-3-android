#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BG3ELF", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "BG3ELF", __VA_ARGS__)
#else
#define LOGI(...) do { fprintf(stderr, "[elf] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define LOGE(...) do { fprintf(stderr, "[elf][ERR] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#endif

#define MAX_ELF_IMAGES 8
static Bg3ElfImage g_images[MAX_ELF_IMAGES];
static int g_image_count = 0;

typedef struct TextSegRange {
    void *addr;
    size_t len;
} TextSegRange;
#define MAX_TEXT_SEGS 16
static TextSegRange g_text_segs[MAX_TEXT_SEGS];
static int g_text_seg_count = 0;

void bg3_elf_evict_text(void) {
    for (int i = 0; i < g_text_seg_count; i++) {
        if (g_text_segs[i].addr && g_text_segs[i].len > 0) {
            madvise(g_text_segs[i].addr, g_text_segs[i].len, MADV_DONTNEED);
        }
    }
}

static uint64_t g_tls_src_va = 0;
static size_t g_tls_filesz = 0;
static size_t g_tls_memsz = 0;
static size_t g_tls_align = 16;

char g_bg3_game_dir[512] = "";
char g_bg3_user_dir[512] = "";
char g_bg3_bin_dir[512] = "";
int g_bg3_max_width = 1920;
int g_bg3_max_height = 1080;
volatile int g_bg3_should_quit = 0;

const Bg3ElfImage *bg3_elf_get_image(int index) {
    if (index < 0 || index >= g_image_count) return NULL;
    return &g_images[index];
}

int bg3_elf_get_image_count(void) {
    return g_image_count;
}

void bg3_tls_get_template(uint64_t *src_va, size_t *filesz, size_t *memsz, size_t *align) {
    if (src_va) *src_va = g_tls_src_va;
    if (filesz) *filesz = g_tls_filesz;
    if (memsz) *memsz = g_tls_memsz;
    if (align) *align = g_tls_align;
}

static size_t align_up_sz(size_t v, size_t a) {
    return (v + (a - 1)) & ~(a - 1);
}

static int load_one_elf(const char *path, const char *soname, uint64_t pref_base,
                        Bg3ElfImage *out, const char *cache_dir, int is_main) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        LOGE("open(%s) failed: %s", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -1;
    }

    Elf64_Ehdr eh;
    if (pread(fd, &eh, sizeof(eh), 0) != (ssize_t)sizeof(eh)) {
        close(fd);
        return -1;
    }
    if (memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 ||
        eh.e_ident[EI_CLASS] != ELFCLASS64 ||
        eh.e_machine != EM_X86_64) {
        LOGE("%s is not an x86-64 ELF64 binary", path);
        close(fd);
        return -1;
    }

    size_t ph_bytes = (size_t)eh.e_phnum * eh.e_phentsize;
    Elf64_Phdr *phdrs = (Elf64_Phdr *)malloc(ph_bytes);
    if (!phdrs || pread(fd, phdrs, ph_bytes, (off_t)eh.e_phoff) != (ssize_t)ph_bytes) {
        free(phdrs);
        close(fd);
        return -1;
    }

    uint64_t min_va = UINT64_MAX;
    uint64_t max_va = 0;
    for (int i = 0; i < eh.e_phnum; i++) {
        if (phdrs[i].p_type == PT_LOAD && phdrs[i].p_memsz > 0) {
            uint64_t lo = phdrs[i].p_vaddr & ~0xFFFULL;
            uint64_t hi = align_up_sz(phdrs[i].p_vaddr + phdrs[i].p_memsz, 4096);
            if (lo < min_va) min_va = lo;
            if (hi > max_va) max_va = hi;
        }
    }
    if (min_va >= max_va) {
        free(phdrs);
        close(fd);
        return -1;
    }
    size_t span = (size_t)(max_va - min_va);

    /* Reserve deterministic VA span as PROT_NONE (0 physical RAM until segments are mapped). */
    void *mem = mmap((void *)(uintptr_t)pref_base, span,
                     PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        mem = mmap(NULL, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) {
            LOGE("mmap(%s, %zu) failed: %s", path, span, strerror(errno));
            free(phdrs);
            close(fd);
            return -1;
        }
    }
    uint64_t base = (uint64_t)(uintptr_t)mem - min_va;
    int got_fixed = ((uint64_t)(uintptr_t)mem == pref_base);

    /* Map each PT_LOAD segment file-backed (MAP_PRIVATE | MAP_FIXED) whenever page-offset-aligned!
     * This keeps ~185 MiB of x86-64 .text/.rodata as CLEAN evictable file pages instead of Private Dirty RAM. */
    uint64_t prev_hi = 0;
    for (int i = 0; i < eh.e_phnum; i++) {
        if (phdrs[i].p_type != PT_LOAD || phdrs[i].p_memsz == 0) continue;
        uint64_t seg_lo = phdrs[i].p_vaddr & ~0xFFFULL;
        uint64_t seg_mem_hi = align_up_sz(phdrs[i].p_vaddr + phdrs[i].p_memsz, 4096);
        uint64_t seg_file_hi = (phdrs[i].p_filesz > 0)
            ? align_up_sz(phdrs[i].p_vaddr + phdrs[i].p_filesz, 4096) : seg_lo;
        int can_file_map = (phdrs[i].p_filesz > 0) &&
                           (seg_lo >= prev_hi) &&
                           ((phdrs[i].p_vaddr & 0xFFFULL) == (phdrs[i].p_offset & 0xFFFULL));
        if (seg_mem_hi > prev_hi) prev_hi = seg_mem_hi;
        if (can_file_map) {
            off_t file_off = (off_t)(phdrs[i].p_offset & ~0xFFFULL);
            size_t map_len = (size_t)(seg_file_hi - seg_lo);
            void *p = mmap((void *)(uintptr_t)(base + seg_lo), map_len,
                           PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, fd, file_off);
            if (p == MAP_FAILED) {
                LOGE("file mmap(%s, seg=%d, len=%zu) failed: %s", path, i, map_len, strerror(errno));
                munmap(mem, span);
                free(phdrs);
                close(fd);
                return -1;
            }
            /* Track clean read-only executable .text segments so we can MADV_DONTNEED them after JIT cache load. */
            if ((phdrs[i].p_flags & PF_X) && !(phdrs[i].p_flags & PF_W) && g_text_seg_count < MAX_TEXT_SEGS) {
                g_text_segs[g_text_seg_count].addr = p;
                g_text_segs[g_text_seg_count].len = map_len;
                g_text_seg_count++;
            }
            /* Zero any trailing BSS bytes inside the last file-backed page (only touches that 1 page!). */
            uint64_t file_end = phdrs[i].p_vaddr + phdrs[i].p_filesz;
            if (phdrs[i].p_memsz > phdrs[i].p_filesz && file_end < seg_file_hi) {
                uint64_t zend = phdrs[i].p_vaddr + phdrs[i].p_memsz;
                if (zend > seg_file_hi) zend = seg_file_hi;
                memset((void *)(uintptr_t)(base + file_end), 0, (size_t)(zend - file_end));
            }
            /* Map pure anonymous BSS tail beyond seg_file_hi. */
            if (seg_mem_hi > seg_file_hi) {
                void *bp = mmap((void *)(uintptr_t)(base + seg_file_hi),
                                (size_t)(seg_mem_hi - seg_file_hi),
                                PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
                if (bp == MAP_FAILED) {
                    LOGE("bss mmap(%s, seg=%d) failed: %s", path, i, strerror(errno));
                    munmap(mem, span);
                    free(phdrs);
                    close(fd);
                    return -1;
                }
            }
        } else {
            void *ap = mmap((void *)(uintptr_t)(base + seg_lo), (size_t)(seg_mem_hi - seg_lo),
                            PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
            if (ap == MAP_FAILED) {
                LOGE("anon mmap(%s, seg=%d) failed: %s", path, i, strerror(errno));
                munmap(mem, span);
                free(phdrs);
                close(fd);
                return -1;
            }
            uint8_t *dst = (uint8_t *)(uintptr_t)(base + phdrs[i].p_vaddr);
            size_t rem = (size_t)phdrs[i].p_filesz;
            off_t off = (off_t)phdrs[i].p_offset;
            while (rem > 0) {
                ssize_t n = pread(fd, dst, rem, off);
                if (n <= 0) {
                    LOGE("pread(%s) failed at off=0x%llx: %s", path, (unsigned long long)off, strerror(errno));
                    munmap(mem, span);
                    free(phdrs);
                    close(fd);
                    return -1;
                }
                dst += n;
                off += n;
                rem -= (size_t)n;
            }
        }
    }

    memset(out, 0, sizeof(*out));
    snprintf(out->name, sizeof(out->name), "%s", soname);
    snprintf(out->path, sizeof(out->path), "%s", path);
    out->base = base;
    out->map_size = span;
    out->entry = base + eh.e_entry;
    out->phdr_va = base + eh.e_phoff;
    out->phnum = eh.e_phnum;
    out->phentsize = eh.e_phentsize;

    Elf64_Dyn *dyn = NULL;
    for (int i = 0; i < eh.e_phnum; i++) {
        if (phdrs[i].p_type == PT_DYNAMIC) {
            dyn = (Elf64_Dyn *)(uintptr_t)(base + phdrs[i].p_vaddr);
        } else if (phdrs[i].p_type == PT_PHDR) {
            out->phdr_va = base + phdrs[i].p_vaddr;
        } else if (phdrs[i].p_type == PT_TLS && phdrs[i].p_memsz > 0) {
            out->tls_vaddr = base + phdrs[i].p_vaddr;
            out->tls_filesz = (size_t)phdrs[i].p_filesz;
            out->tls_memsz = (size_t)phdrs[i].p_memsz;
            out->tls_align = phdrs[i].p_align ? (size_t)phdrs[i].p_align : 16;
            if (is_main) {
                g_tls_src_va = out->tls_vaddr;
                g_tls_filesz = out->tls_filesz;
                g_tls_memsz = out->tls_memsz;
                g_tls_align = out->tls_align;
            }
        }
    }

    /* Parse PT_DYNAMIC for dynsym, dynstr, init_array, hash table (for dynsym count). */
    const Elf64_Sym *dynsym = NULL;
    const char *dynstr = NULL;
    size_t dynstr_sz = 0;
    const uint32_t *sysv_hash = NULL;
    const uint32_t *gnu_hash = NULL;

    if (dyn) {
        for (const Elf64_Dyn *d = dyn; d->d_tag != DT_NULL; d++) {
            uint64_t val = d->d_un.d_val;
            uint64_t ptr = (val < span) ? (base + val) : val;
            switch (d->d_tag) {
                case DT_SYMTAB: dynsym = (const Elf64_Sym *)(uintptr_t)ptr; break;
                case DT_STRTAB: dynstr = (const char *)(uintptr_t)ptr; break;
                case DT_STRSZ:  dynstr_sz = (size_t)val; break;
                case DT_HASH:   sysv_hash = (const uint32_t *)(uintptr_t)ptr; break;
                case DT_GNU_HASH: gnu_hash = (const uint32_t *)(uintptr_t)ptr; break;
                case DT_INIT:   out->init_va = base + val; break;
                case DT_INIT_ARRAY: out->init_array_va = base + val; break;
                case DT_INIT_ARRAYSZ: out->init_array_sz = (size_t)val; break;
                default: break;
            }
        }
    }

    /* Determine dynsym_count accurately via SysV hash or GNU hash. */
    size_t nsyms = 0;
    if (sysv_hash) {
        nsyms = sysv_hash[1];
    } else if (gnu_hash) {
        uint32_t nbuckets = gnu_hash[0];
        uint32_t symoffset = gnu_hash[1];
        uint32_t bloom_size = gnu_hash[2];
        const uint64_t *bloom = (const uint64_t *)(gnu_hash + 4);
        const uint32_t *buckets = (const uint32_t *)(bloom + bloom_size);
        const uint32_t *chains = buckets + nbuckets;
        uint32_t max_idx = symoffset;
        for (uint32_t b = 0; b < nbuckets; b++) {
            if (buckets[b] > max_idx) max_idx = buckets[b];
        }
        if (max_idx >= symoffset) {
            while ((chains[max_idx - symoffset] & 1u) == 0) {
                max_idx++;
            }
            nsyms = max_idx + 1;
        } else {
            nsyms = symoffset;
        }
    } else if (dynsym && dynstr && (uintptr_t)dynstr > (uintptr_t)dynsym) {
        nsyms = ((uintptr_t)dynstr - (uintptr_t)dynsym) / sizeof(Elf64_Sym);
    }
    (void)dynstr_sz;
    out->dynsym = dynsym;
    out->dynstr = dynstr;
    out->dynsym_count = nsyms;

    free(phdrs);
    close(fd);

    LOGI("Loaded %-16s base=0x%llx (fixed=%d) span=%zu MiB entry=0x%llx dynsyms=%zu tls=%zu/%zu init_arr=%zu",
         soname, (unsigned long long)base, got_fixed, span >> 20,
         (unsigned long long)out->entry, nsyms, out->tls_filesz, out->tls_memsz,
         out->init_array_sz / 8);

    static int g_main_got_fixed = 0;
    if (is_main) {
        g_main_got_fixed = got_fixed;
        /* Defer disk cache load until after relocate_image + bg3_sync_trampolines_to_jit
         * so Pass 2 can also direct-BL-patch ELF PLT calls to fast_sysv_wrapper stubs! */
        (void)cache_dir;
        w64_jit_init(base, (const uint8_t *)(uintptr_t)base, span, "");
    } else {
        w64_jit_add_image(base, (const uint8_t *)(uintptr_t)base, span);
    }
    (void)g_main_got_fixed;
    return 0;
}

uint64_t bg3_elf_find_export_in(const Bg3ElfImage *img, const char *sym_name) {
    if (!img || !img->dynsym || !img->dynstr || !sym_name) return 0;
    const Elf64_Sym *syms = (const Elf64_Sym *)img->dynsym;
    for (size_t i = 1; i < img->dynsym_count; i++) {
        if (syms[i].st_shndx == SHN_UNDEF) continue;
        unsigned bind = ELF64_ST_BIND(syms[i].st_info);
        if (bind != STB_GLOBAL && bind != STB_WEAK) continue;
        const char *nm = img->dynstr + syms[i].st_name;
        if (strcmp(nm, sym_name) == 0) {
            return img->base + syms[i].st_value;
        }
    }
    return 0;
}

uint64_t bg3_elf_find_export(const char *sym_name) {
    /* Search shared libs first (libOsiris.so, libBink2x64.so), then bg3. */
    for (int i = g_image_count - 1; i >= 0; i--) {
        uint64_t va = bg3_elf_find_export_in(&g_images[i], sym_name);
        if (va != 0) return va;
    }
    return 0;
}

static int is_weak_ignored_crt(const char *name) {
    return strcmp(name, "__gmon_start__") == 0 ||
           strcmp(name, "__register_frame_info") == 0 ||
           strcmp(name, "__deregister_frame_info") == 0 ||
           strcmp(name, "_ITM_registerTMCloneTable") == 0 ||
           strcmp(name, "_ITM_deregisterTMCloneTable") == 0 ||
           strcmp(name, "_Jv_RegisterClasses") == 0 ||
           strncmp(name, "ZSTD_trace_", 11) == 0;
}

static void apply_rela_table(const Bg3ElfImage *img, const Elf64_Rela *rela, size_t count,
                             const Elf64_Sym *dynsym, const char *dynstr,
                             int *rel_cnt, int *sym_cnt, int *host_cnt) {
    for (size_t i = 0; i < count; i++) {
        uint32_t rtype = ELF64_R_TYPE(rela[i].r_info);
        uint32_t sym_idx = ELF64_R_SYM(rela[i].r_info);
        uint64_t *slot = (uint64_t *)(uintptr_t)(img->base + rela[i].r_offset);

        if (rtype == R_X86_64_RELATIVE) {
            *slot = img->base + (uint64_t)rela[i].r_addend;
            (*rel_cnt)++;
            continue;
        }
        if (rtype == R_X86_64_NONE) continue;

        if (rtype == R_X86_64_GLOB_DAT || rtype == R_X86_64_JUMP_SLOT || rtype == R_X86_64_64) {
            const Elf64_Sym *sym = &dynsym[sym_idx];
            const char *name = dynstr + sym->st_name;
            uint64_t target = 0;

            if (sym->st_shndx != SHN_UNDEF) {
                target = img->base + sym->st_value;
                (*sym_cnt)++;
            } else if (is_weak_ignored_crt(name)) {
                target = 0;
            } else {
                /* 1. Data globals (stdin/stdout/stderr/environ). */
                uint64_t data_va = bg3_resolve_data_import(name);
                if (data_va != 0) {
                    target = data_va;
                    (*host_cnt)++;
                } else {
                    /* 2. Cross-module guest export (libOsiris.so / libBink2x64.so / bg3). */
                    uint64_t guest_va = bg3_elf_find_export(name);
                    if (guest_va != 0) {
                        target = guest_va;
                        (*sym_cnt)++;
                    } else {
                        /* 3. Host SysV shim trampoline. */
                        target = bg3_lookup_or_register_import(name);
                        (*host_cnt)++;
                    }
                }
            }
            if (rtype == R_X86_64_64) {
                *slot = target + (uint64_t)rela[i].r_addend;
            } else {
                *slot = target;
            }
        } else {
            LOGE("Unsupported relocation type %u in %s at off=0x%llx",
                 rtype, img->name, (unsigned long long)rela[i].r_offset);
        }
    }
}

static void relocate_image(const Bg3ElfImage *img) {
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)(uintptr_t)img->base;
    const Elf64_Phdr *phdrs = (const Elf64_Phdr *)(uintptr_t)(img->base + eh->e_phoff);
    const Elf64_Dyn *dyn = NULL;
    for (int i = 0; i < eh->e_phnum; i++) {
        if (phdrs[i].p_type == PT_DYNAMIC) {
            dyn = (const Elf64_Dyn *)(uintptr_t)(img->base + phdrs[i].p_vaddr);
            break;
        }
    }
    if (!dyn) return;

    const Elf64_Rela *rela = NULL;
    size_t relasz = 0;
    const Elf64_Rela *jmprel = NULL;
    size_t pltrelsz = 0;
    for (const Elf64_Dyn *d = dyn; d->d_tag != DT_NULL; d++) {
        uint64_t val = d->d_un.d_val;
        uint64_t ptr = (val < img->map_size) ? (img->base + val) : val;
        switch (d->d_tag) {
            case DT_RELA:     rela = (const Elf64_Rela *)(uintptr_t)ptr; break;
            case DT_RELASZ:   relasz = (size_t)val; break;
            case DT_JMPREL:   jmprel = (const Elf64_Rela *)(uintptr_t)ptr; break;
            case DT_PLTRELSZ: pltrelsz = (size_t)val; break;
            default: break;
        }
    }

    int rel_cnt = 0, sym_cnt = 0, host_cnt = 0;
    if (rela && relasz > 0) {
        apply_rela_table(img, rela, relasz / sizeof(Elf64_Rela),
                         (const Elf64_Sym *)img->dynsym, img->dynstr,
                         &rel_cnt, &sym_cnt, &host_cnt);
    }
    if (jmprel && pltrelsz > 0) {
        apply_rela_table(img, jmprel, pltrelsz / sizeof(Elf64_Rela),
                         (const Elf64_Sym *)img->dynsym, img->dynstr,
                         &rel_cnt, &sym_cnt, &host_cnt);
    }
    LOGI("Relocated %-16s RELATIVE=%d guest_sym=%d host_shim=%d",
         img->name, rel_cnt, sym_cnt, host_cnt);
}

int bg3_elf_load_all(const char *bin_dir, const char *cache_dir) {
    snprintf(g_bg3_bin_dir, sizeof(g_bg3_bin_dir), "%s", bin_dir);

    /* Register all host SysV shims before applying relocations. */
    bg3_register_libc_shims();
    bg3_register_pthread_shims();
    bg3_register_sdl2_shims();
    bg3_register_vk_shims();
    bg3_register_alsa_shims();
    bg3_register_stubs_shims();

    char p_bg3[640], p_osi[640], p_bnk[640];
    snprintf(p_bg3, sizeof(p_bg3), "%s/bg3", bin_dir);
    snprintf(p_osi, sizeof(p_osi), "%s/libOsiris.so", bin_dir);
    snprintf(p_bnk, sizeof(p_bnk), "%s/libBink2x64.so", bin_dir);

    g_image_count = 0;
    if (load_one_elf(p_bg3, "bg3", 0x140000000ULL, &g_images[g_image_count], cache_dir, 1) != 0)
        return -1;
    g_image_count++;

    if (access(p_osi, R_OK) == 0) {
        if (load_one_elf(p_osi, "libOsiris.so", 0x150000000ULL, &g_images[g_image_count], cache_dir, 0) == 0)
            g_image_count++;
    }
    if (access(p_bnk, R_OK) == 0) {
        if (load_one_elf(p_bnk, "libBink2x64.so", 0x158000000ULL, &g_images[g_image_count], cache_dir, 0) == 0)
            g_image_count++;
    }

    for (int i = 0; i < g_image_count; i++) {
        relocate_image(&g_images[i]);
    }
    bg3_sync_trampolines_to_jit();
    {
        extern const uint8_t bg3_aot_bundle_start[] __attribute__((weak));
        extern const uint8_t bg3_aot_bundle_end[]   __attribute__((weak));
        int has_aot = 0;
        if (bg3_aot_bundle_start && bg3_aot_bundle_end && bg3_aot_bundle_end > bg3_aot_bundle_start) {
            size_t aot_len = (size_t)(bg3_aot_bundle_end - bg3_aot_bundle_start);
            w64_jit_set_aot_bundle(bg3_aot_bundle_start, aot_len);
            has_aot = 1;
            LOGI("Linked ARM64 AOT bundle detected (%.1f MiB) with Lazy-JIT fallback",
                 aot_len / (1024.0 * 1024.0));
        }
        if (((cache_dir && cache_dir[0]) || has_aot) && g_images[0].base == 0x140000000ULL) {
            w64_jit_open_cache(cache_dir ? cache_dir : "");
        }
        /* Drop file-backed x86-64 .text pages from RSS now that cached ARM64 code is loaded.
         * Cold functions still fault in cleanly on demand from bin/bg3 if Lazy-JIT ever compiles them. */
        bg3_elf_evict_text();
        LOGI("Evicted %d file-backed x86-64 .text segment(s) from RSS (low_ram=%d phys=%llu MiB)",
             g_text_seg_count, bg3_is_low_ram(), (unsigned long long)bg3_phys_ram_mb());
    }
    return 0;
}

static void run_image_inits(SeCpu *cpu, const Bg3ElfImage *img, int argc, char **argv, char **envp) {
    if (img->init_va != 0) {
        LOGI("Running DT_INIT for %s at 0x%llx", img->name, (unsigned long long)img->init_va);
        bg3_call_guest(cpu, img->init_va, (uint64_t)argc, (uint64_t)(uintptr_t)argv,
                       (uint64_t)(uintptr_t)envp, 0, 0, 0);
    }
    if (img->init_array_va != 0 && img->init_array_sz > 0) {
        size_t n = img->init_array_sz / 8;
        const uint64_t *arr = (const uint64_t *)(uintptr_t)img->init_array_va;
        LOGI("Running %zu .init_array ctors for %s...", n, img->name);
        for (size_t i = 0; i < n; i++) {
            uint64_t fn = arr[i];
            if (fn == 0 || fn == UINT64_MAX) continue;
            bg3_call_guest(cpu, fn, (uint64_t)argc, (uint64_t)(uintptr_t)argv,
                           (uint64_t)(uintptr_t)envp, 0, 0, 0);
            if (cpu->error != SE_OK) {
                LOGE("Ctor #%zu (0x%llx) in %s stopped with cpu->error=%d rip=0x%llx",
                     i, (unsigned long long)fn, img->name, cpu->error, (unsigned long long)cpu->rip);
                return;
            }
        }
        LOGI("Completed %zu .init_array ctors for %s", n, img->name);
    }
}

extern char **environ;

int bg3_elf_run_main(const char *game_dir, const char *user_dir, int argc, char **argv) {
    snprintf(g_bg3_game_dir, sizeof(g_bg3_game_dir), "%s", game_dir);
    snprintf(g_bg3_user_dir, sizeof(g_bg3_user_dir), "%s", user_dir);

    /* Ensure user_dir exists and set XDG_DATA_HOME / HOME for BG3 profile & shader caches. */
    mkdir(user_dir, 0755);
    setenv("XDG_DATA_HOME", user_dir, 1);
    setenv("XDG_STATE_HOME", user_dir, 1);
    setenv("HOME", user_dir, 1);
#ifdef __ANDROID__
    /* Activate BG3's native handheld/Steam Deck memory & controller defaults unless explicitly overridden. */
    {
        const char *sd = getenv("BG3_STEAMDECK");
        if (!sd || strcmp(sd, "0") != 0) {
            setenv("SteamDeck", "1", 1);
        } else {
            unsetenv("SteamDeck");
        }
    }
#endif

    /* Change working directory to bin_dir (or game_dir) as expected by Steam Deck Linux bg3. */
    if (g_bg3_bin_dir[0]) {
        if (chdir(g_bg3_bin_dir) != 0) {
            LOGE("chdir(%s) failed: %s", g_bg3_bin_dir, strerror(errno));
        }
    }

    Bg3ThreadState *ts = bg3_thread_create_state(16 * 1024 * 1024);
    if (!ts) {
        LOGE("Failed to allocate main thread state");
        return -1;
    }
    bg3_pin_render_thread();

    /* Run shared library initializers (libBink2x64.so, libOsiris.so).
     * Note: bg3's own DT_INIT and .init_array are run once by __libc_csu_init inside __libc_start_main! */
    for (int i = g_image_count - 1; i >= 1; i--) {
        run_image_inits(&ts->cpu, &g_images[i], argc, argv, environ);
        if (ts->cpu.error != SE_OK) return -2;
    }

    /* Find main() from bg3 _start via __libc_start_main: invoke _start with glibc stack layout!
     * On x86-64 Linux, _start loads rdi = main_va, pops argc into rsi, rdx = argv, and calls __libc_start_main.
     * Calling _start directly guarantees we find main() even if bg3 is stripped or varies across updates! */
    uint64_t sp = ts->cpu.r[R_RSP];
    /* Count envp */
    int envc = 0;
    while (environ && environ[envc]) envc++;
    /* Push NULL, envp[..], NULL, argv[..], argc (16-byte aligned at _start). */
    size_t slots = 1 + (size_t)argc + 1 + (size_t)envc + 1 + 2;
    if (slots & 1) slots++;
    sp = (sp - slots * 8) & ~15ULL;
    uint64_t *stk = (uint64_t *)(uintptr_t)sp;
    size_t k = 0;
    stk[k++] = (uint64_t)argc;
    for (int i = 0; i < argc; i++) stk[k++] = (uint64_t)(uintptr_t)argv[i];
    stk[k++] = 0;
    for (int i = 0; i < envc; i++) stk[k++] = (uint64_t)(uintptr_t)environ[i];
    stk[k++] = 0;
    /* Minimal auxv (AT_NULL) */
    stk[k++] = 0;
    stk[k++] = 0;

    ts->cpu.r[R_RSP] = sp;
    ts->cpu.r[R_RDX] = 0; /* rtld_fini */
    ts->cpu.rip = g_images[0].entry;

    LOGI("Entering bg3 _start at 0x%llx (argc=%d, rsp=0x%llx, fs_base=0x%llx)",
         (unsigned long long)g_images[0].entry, argc,
         (unsigned long long)sp, (unsigned long long)ts->fs_base);

    int32_t rc = w64_jit_call(&ts->cpu, g_images[0].entry);
    uint64_t compiled = 0, cached = 0;
    w64_jit_stats(&compiled, &cached);
    LOGI("bg3 exited: rc=%d cpu.error=%d rax=%lld rip=0x%llx compiled=%llu cached=%llu",
         rc, ts->cpu.error, (long long)ts->cpu.r[R_RAX],
         (unsigned long long)ts->cpu.rip,
         (unsigned long long)compiled, (unsigned long long)cached);
    return (int)ts->cpu.r[R_RAX];
}
