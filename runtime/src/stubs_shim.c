#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>

/* ============================================================================
 * Clean-room offline SteamAPI + NVSDK NGX + OpenSSL 1.1 stubs
 * ============================================================================ */

static int32_t ret0(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t ret1(SeCpu *c) { return sysv_ret(c, 1); }

/* --- SteamAPI offline stubs (AppID 1086940, single-player offline) --- */

static uint64_t g_steam_dummy_vtable[128];
static struct { uint64_t *vtable; } g_steam_iface = { g_steam_dummy_vtable };

static int32_t steam_iface_stub(SeCpu *c) {
    /* Safe default: return 0/false/NULL for any Steam interface method. */
    return sysv_ret(c, 0);
}

static int32_t shim_SteamAPI_Init(SeCpu *c) {
    /* Return 0 (offline/no Steam client) so BG3 skips Steam overlay & runs cleanly offline! */
    return sysv_ret(c, 0);
}
static int32_t shim_SteamAPI_RestartAppIfNecessary(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SteamAPI_IsSteamRunning(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SteamAPI_GetHSteamUser(SeCpu *c) { return sysv_ret(c, 0); }
static int32_t shim_SteamInternal_CreateInterface(SeCpu *c) {
    return sysv_ret(c, (uint64_t)(uintptr_t)&g_steam_iface);
}
static int32_t shim_SteamInternal_ContextInit(SeCpu *c) {
    uint64_t *ctx = (uint64_t *)(uintptr_t)SYSV_ARG0(c);
    if (ctx) {
        /* ctx[0] = callback fn, ctx[1] = counter, ctx[2..] = pointers */
        return sysv_ret(c, (uint64_t)(uintptr_t)(ctx + 2));
    }
    return sysv_ret(c, (uint64_t)(uintptr_t)&g_steam_iface);
}

/* --- NVSDK NGX (DLSS) stubs: report DLSS unavailable cleanly --- */
static int32_t shim_ngx_unsupported(SeCpu *c) {
    /* NVSDK_NGX_Result_FAIL_FeatureNotSupported = 0xBAD00001 */
    return sysv_ret(c, 0xBAD00001ULL);
}
static int32_t shim_ngx_req_ext(SeCpu *c) {
    uint32_t *ic = (uint32_t *)(uintptr_t)SYSV_ARG0(c);
    uint32_t *dc = (uint32_t *)(uintptr_t)SYSV_ARG2(c);
    if (ic) *ic = 0;
    if (dc) *dc = 0;
    return sysv_ret(c, 0xBAD00001ULL);
}

/* --- OpenSSL 1.1 minimal stubs (libcurl HTTPS disabled offline + RAND_bytes works) --- */
static int32_t shim_RAND_bytes(SeCpu *c) {
    void *buf = (void *)(uintptr_t)SYSV_ARG0(c);
    int num = (int)SYSV_ARG1(c);
    if (buf && num > 0) {
        ssize_t n = getrandom(buf, (size_t)num, 0);
        if (n == num) return sysv_ret(c, 1);
    }
    return sysv_ret(c, 1);
}
static int32_t shim_OpenSSL_version_num(SeCpu *c) { return sysv_ret(c, 0x101010ffULL); }
static int32_t shim_CRYPTO_malloc(SeCpu *c) {
    return sysv_ret(c, (uint64_t)(uintptr_t)malloc((size_t)SYSV_ARG0(c)));
}
static int32_t shim_CRYPTO_free(SeCpu *c) {
    free((void *)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret_void(c);
}

static int32_t shim_X509_default_cert_dir_env(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)"SSL_CERT_DIR"); }
static int32_t shim_X509_default_cert_file_env(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)"SSL_CERT_FILE"); }
static int32_t shim_X509_default_cert_dir(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)"/etc/ssl/certs"); }
static int32_t shim_X509_default_cert_file(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)"/etc/ssl/cert.pem"); }
/* --- Minimal clean-room SHA-256 + HMAC-SHA256 for BG3 local hashing --- */
static const uint32_t k_sha256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};
typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t blen; } Sha256Ctx;
static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static void sha256_block(Sha256Ctx *s, const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)b[i*4]<<24)|((uint32_t)b[i*4+1]<<16)|((uint32_t)b[i*4+2]<<8)|b[i*4+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15],7)^rotr32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1 = rotr32(w[i-2],17)^rotr32(w[i-2],19)^(w[i-2]>>10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=s->h[0],bb=s->h[1],cc=s->h[2],d=s->h[3],e=s->h[4],f=s->h[5],g=s->h[6],hh=s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e,6)^rotr32(e,11)^rotr32(e,25);
        uint32_t ch = (e&f)^((~e)&g);
        uint32_t t1 = hh + S1 + ch + k_sha256[i] + w[i];
        uint32_t S0 = rotr32(a,2)^rotr32(a,13)^rotr32(a,22);
        uint32_t maj = (a&bb)^(a&cc)^(bb&cc);
        uint32_t t2 = S0 + maj;
        hh=g; g=f; f=e; e=d+t1; d=cc; cc=bb; bb=a; a=t1+t2;
    }
    s->h[0]+=a; s->h[1]+=bb; s->h[2]+=cc; s->h[3]+=d;
    s->h[4]+=e; s->h[5]+=f; s->h[6]+=g; s->h[7]+=hh;
}
static void sha256_init(Sha256Ctx *s) {
    s->h[0]=0x6a09e667; s->h[1]=0xbb67ae85; s->h[2]=0x3c6ef372; s->h[3]=0xa54ff53a;
    s->h[4]=0x510e527f; s->h[5]=0x9b05688c; s->h[6]=0x1f83d9ab; s->h[7]=0x5be0cd19;
    s->len = 0; s->blen = 0;
}
static void sha256_update(Sha256Ctx *s, const uint8_t *p, size_t n) {
    s->len += n;
    while (n > 0) {
        size_t cp = 64 - s->blen;
        if (cp > n) cp = n;
        memcpy(s->buf + s->blen, p, cp);
        s->blen += cp; p += cp; n -= cp;
        if (s->blen == 64) { sha256_block(s, s->buf); s->blen = 0; }
    }
}
static void sha256_final(Sha256Ctx *s, uint8_t out[32]) {
    uint64_t bits = s->len * 8;
    uint8_t pad = 0x80;
    sha256_update(s, &pad, 1);
    uint8_t zero = 0;
    while (s->blen != 56) sha256_update(s, &zero, 1);
    uint8_t lb[8];
    for (int i = 0; i < 8; i++) lb[i] = (uint8_t)(bits >> (56 - i * 8));
    sha256_update(s, lb, 8);
    for (int i = 0; i < 8; i++) {
        out[i*4+0] = (uint8_t)(s->h[i]>>24); out[i*4+1] = (uint8_t)(s->h[i]>>16);
        out[i*4+2] = (uint8_t)(s->h[i]>>8);  out[i*4+3] = (uint8_t)(s->h[i]);
    }
}
static void hmac_sha256(const uint8_t *key, size_t klen, const uint8_t *msg, size_t mlen, uint8_t out[32]) {
    uint8_t k[64]; memset(k, 0, 64);
    if (klen > 64) { Sha256Ctx t; sha256_init(&t); sha256_update(&t, key, klen); sha256_final(&t, k); }
    else if (key && klen > 0) memcpy(k, key, klen);
    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; i++) { ipad[i] = k[i] ^ 0x36; opad[i] = k[i] ^ 0x5c; }
    uint8_t inner[32];
    Sha256Ctx s; sha256_init(&s); sha256_update(&s, ipad, 64);
    if (msg && mlen) sha256_update(&s, msg, mlen);
    sha256_final(&s, inner);
    sha256_init(&s); sha256_update(&s, opad, 64); sha256_update(&s, inner, 32);
    sha256_final(&s, out);
}

static int g_evp_sha256_tag = 256;
static int32_t shim_EVP_sha256(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)&g_evp_sha256_tag); }
static int32_t shim_EVP_MD_CTX_new(SeCpu *c) { return sysv_ret(c, (uint64_t)(uintptr_t)calloc(1, sizeof(Sha256Ctx))); }
static int32_t shim_EVP_MD_CTX_free(SeCpu *c) { free((void *)(uintptr_t)SYSV_ARG0(c)); return sysv_ret_void(c); }
static int32_t shim_EVP_DigestInit(SeCpu *c) {
    Sha256Ctx *ctx = (Sha256Ctx *)(uintptr_t)SYSV_ARG0(c);
    if (ctx) sha256_init(ctx);
    return sysv_ret(c, 1);
}
static int32_t shim_EVP_DigestUpdate(SeCpu *c) {
    Sha256Ctx *ctx = (Sha256Ctx *)(uintptr_t)SYSV_ARG0(c);
    if (ctx && SYSV_ARG1(c)) sha256_update(ctx, (const uint8_t *)(uintptr_t)SYSV_ARG1(c), (size_t)SYSV_ARG2(c));
    return sysv_ret(c, 1);
}
static int32_t shim_EVP_DigestFinal_ex(SeCpu *c) {
    Sha256Ctx *ctx = (Sha256Ctx *)(uintptr_t)SYSV_ARG0(c);
    uint8_t *md = (uint8_t *)(uintptr_t)SYSV_ARG1(c);
    unsigned int *sz = (unsigned int *)(uintptr_t)SYSV_ARG2(c);
    if (ctx && md) sha256_final(ctx, md);
    if (sz) *sz = 32;
    return sysv_ret(c, 1);
}
static int32_t shim_HMAC(SeCpu *c) {
    /* HMAC(const EVP_MD *evp_md, const void *key, int key_len, const unsigned char *d, size_t n, unsigned char *md, unsigned int *md_len) */
    const uint8_t *key = (const uint8_t *)(uintptr_t)SYSV_ARG1(c);
    int klen = (int)SYSV_ARG2(c);
    const uint8_t *d = (const uint8_t *)(uintptr_t)SYSV_ARG3(c);
    size_t n = (size_t)SYSV_ARG4(c);
    uint8_t *md = (uint8_t *)(uintptr_t)SYSV_ARG5(c);
    unsigned int *md_len = (unsigned int *)(uintptr_t)sysv_stack_arg(c, 0);
    static uint8_t static_md[32];
    if (!md) md = static_md;
    hmac_sha256(key, klen > 0 ? (size_t)klen : 0, d, n, md);
    if (md_len) *md_len = 32;
    return sysv_ret(c, (uint64_t)(uintptr_t)md);
}

static int32_t shim_ERR_error_string_n(SeCpu *c) {
    char *buf = (char *)(uintptr_t)SYSV_ARG1(c);
    size_t len = (size_t)SYSV_ARG2(c);
    if (buf && len > 0) snprintf(buf, len, "offline");
    return sysv_ret_void(c);
}
static int32_t shim_ERR_error_string(SeCpu *c) {
    return sysv_ret(c, (uint64_t)(uintptr_t)"offline");
}
static int32_t shim_getaddrinfo(SeCpu *c) {
    void **res = (void **)(uintptr_t)SYSV_ARG3(c);
    if (res) *res = NULL;
    return sysv_ret(c, (uint64_t)(int64_t)-2); /* EAI_NONAME */
}
static int32_t shim_freeaddrinfo(SeCpu *c) { return sysv_ret_void(c); }
static int32_t shim_gai_strerror(SeCpu *c) {
    return sysv_ret(c, (uint64_t)(uintptr_t)"Name or service not known (offline)");
}
static int32_t shim_gethostbyname(SeCpu *c) { return sysv_ret(c, 0); }

void bg3_register_stubs_shims(void) {
    uint64_t stub_va = bg3_register_trampoline("__steam_iface_stub", steam_iface_stub);
    for (int i = 0; i < 128; i++) g_steam_dummy_vtable[i] = stub_va;

    /* SteamAPI */
    bg3_register_trampoline("SteamAPI_Init", shim_SteamAPI_Init);
    bg3_register_trampoline("SteamAPI_Shutdown", ret0);
    bg3_register_trampoline("SteamAPI_RestartAppIfNecessary", shim_SteamAPI_RestartAppIfNecessary);
    bg3_register_trampoline("SteamAPI_IsSteamRunning", shim_SteamAPI_IsSteamRunning);
    bg3_register_trampoline("SteamAPI_RunCallbacks", ret0);
    bg3_register_trampoline("SteamAPI_GetHSteamUser", shim_SteamAPI_GetHSteamUser);
    bg3_register_trampoline("SteamAPI_RegisterCallback", ret0);
    bg3_register_trampoline("SteamAPI_UnregisterCallback", ret0);
    bg3_register_trampoline("SteamAPI_RegisterCallResult", ret0);
    bg3_register_trampoline("SteamAPI_UnregisterCallResult", ret0);
    bg3_register_trampoline("SteamInternal_CreateInterface", shim_SteamInternal_CreateInterface);
    bg3_register_trampoline("SteamInternal_FindOrCreateUserInterface", shim_SteamInternal_CreateInterface);
    bg3_register_trampoline("SteamInternal_ContextInit", shim_SteamInternal_ContextInit);

    /* NVSDK NGX */
    bg3_register_trampoline("NVSDK_NGX_VULKAN_Init", shim_ngx_unsupported);
    bg3_register_trampoline("NVSDK_NGX_VULKAN_Shutdown1", ret1);
    bg3_register_trampoline("NVSDK_NGX_VULKAN_GetParameters", shim_ngx_unsupported);
    bg3_register_trampoline("NVSDK_NGX_VULKAN_CreateFeature", shim_ngx_unsupported);
    bg3_register_trampoline("NVSDK_NGX_VULKAN_ReleaseFeature", ret1);
    bg3_register_trampoline("NVSDK_NGX_VULKAN_EvaluateFeature_C", shim_ngx_unsupported);
    bg3_register_trampoline("NVSDK_NGX_VULKAN_RequiredExtensions", shim_ngx_req_ext);
    bg3_register_trampoline("NVSDK_NGX_Parameter_GetF", shim_ngx_unsupported);
    bg3_register_trampoline("NVSDK_NGX_Parameter_GetI", shim_ngx_unsupported);
    bg3_register_trampoline("NVSDK_NGX_Parameter_GetUI", shim_ngx_unsupported);
    bg3_register_trampoline("NVSDK_NGX_Parameter_GetVoidPointer", shim_ngx_unsupported);
    bg3_register_trampoline("NVSDK_NGX_Parameter_SetF", ret1);
    bg3_register_trampoline("NVSDK_NGX_Parameter_SetI", ret1);
    bg3_register_trampoline("NVSDK_NGX_Parameter_SetUI", ret1);
    bg3_register_trampoline("NVSDK_NGX_Parameter_SetVoidPointer", ret1);

    /* Key OpenSSL helpers (all other SSL/X509 symbols gracefully fall through to default 0 stub). */
    bg3_register_trampoline("RAND_bytes", shim_RAND_bytes);
    bg3_register_trampoline("RAND_status", ret1);
    bg3_register_trampoline("OpenSSL_version_num", shim_OpenSSL_version_num);
    bg3_register_trampoline("OPENSSL_init_ssl", ret1);
    bg3_register_trampoline("OPENSSL_init_crypto", ret1);
    bg3_register_trampoline("CRYPTO_malloc", shim_CRYPTO_malloc);
    bg3_register_trampoline("CRYPTO_free", shim_CRYPTO_free);
    bg3_register_trampoline("ERR_get_error", ret0);
    bg3_register_trampoline("ERR_peek_error", ret0);
    bg3_register_trampoline("ERR_peek_last_error", ret0);
    bg3_register_trampoline("ERR_clear_error", ret0);
    bg3_register_trampoline("ERR_error_string", shim_ERR_error_string);
    bg3_register_trampoline("ERR_error_string_n", shim_ERR_error_string_n);
    bg3_register_trampoline("ERR_reason_error_string", shim_ERR_error_string);
    bg3_register_trampoline("X509_get_default_cert_dir_env", shim_X509_default_cert_dir_env);
    bg3_register_trampoline("X509_get_default_cert_file_env", shim_X509_default_cert_file_env);
    bg3_register_trampoline("X509_get_default_cert_dir", shim_X509_default_cert_dir);
    bg3_register_trampoline("X509_get_default_cert_file", shim_X509_default_cert_file);
    bg3_register_trampoline("EVP_sha256", shim_EVP_sha256);
    bg3_register_trampoline("EVP_sha1", shim_EVP_sha256);
    bg3_register_trampoline("EVP_MD_CTX_new", shim_EVP_MD_CTX_new);
    bg3_register_trampoline("EVP_MD_CTX_free", shim_EVP_MD_CTX_free);
    bg3_register_trampoline("EVP_DigestInit", shim_EVP_DigestInit);
    bg3_register_trampoline("EVP_DigestInit_ex", shim_EVP_DigestInit);
    bg3_register_trampoline("EVP_DigestUpdate", shim_EVP_DigestUpdate);
    bg3_register_trampoline("EVP_DigestFinal_ex", shim_EVP_DigestFinal_ex);
    bg3_register_trampoline("HMAC", shim_HMAC);
    bg3_register_trampoline("SSL_CTX_new", ret0);
    bg3_register_trampoline("CRYPTO_get_ex_new_index", ret0);
    bg3_register_trampoline("TLS_client_method", ret0);
    bg3_register_trampoline("SSLv23_client_method", ret0);

    /* Clean offline DNS stubs (no telemetry network hangs or warnings). */
    bg3_register_trampoline("getaddrinfo", shim_getaddrinfo);
    bg3_register_trampoline("freeaddrinfo", shim_freeaddrinfo);
    bg3_register_trampoline("gai_strerror", shim_gai_strerror);
    bg3_register_trampoline("gethostbyname", shim_gethostbyname);
    bg3_register_trampoline("gethostbyname_r", shim_getaddrinfo);
}
