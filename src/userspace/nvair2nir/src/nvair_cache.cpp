//
// nvair_cache.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvair_internal.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#if defined(_WIN32)
#  include <direct.h>
#  include <io.h>
#  include <process.h>
#  include <sys/stat.h>
#else
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace nvair {

namespace {

constexpr uint32_t kCacheMagic = 0x4E565343u; // "NVSC"
constexpr uint32_t kCacheFormatVersion = 1u;

struct Sha256Ctx {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t buffer[64];
};

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_init(Sha256Ctx &ctx) {
    ctx.state[0] = 0x6a09e667u;
    ctx.state[1] = 0xbb67ae85u;
    ctx.state[2] = 0x3c6ef372u;
    ctx.state[3] = 0xa54ff53au;
    ctx.state[4] = 0x510e527fu;
    ctx.state[5] = 0x9b05688cu;
    ctx.state[6] = 0x1f83d9abu;
    ctx.state[7] = 0x5be0cd19u;
    ctx.bitcount = 0;
}

void sha256_transform(Sha256Ctx &ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx.state[0];
    uint32_t b = ctx.state[1];
    uint32_t c = ctx.state[2];
    uint32_t d = ctx.state[3];
    uint32_t e = ctx.state[4];
    uint32_t f = ctx.state[5];
    uint32_t g = ctx.state[6];
    uint32_t h = ctx.state[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    ctx.state[0] += a;
    ctx.state[1] += b;
    ctx.state[2] += c;
    ctx.state[3] += d;
    ctx.state[4] += e;
    ctx.state[5] += f;
    ctx.state[6] += g;
    ctx.state[7] += h;
}

void sha256_update(Sha256Ctx &ctx, const void *data, size_t len) {
    const auto *p = static_cast<const uint8_t *>(data);
    size_t idx = static_cast<size_t>((ctx.bitcount >> 3) & 63u);
    ctx.bitcount += static_cast<uint64_t>(len) << 3;

    if (idx > 0 && idx + len >= 64) {
        const size_t fill = 64 - idx;
        std::memcpy(ctx.buffer + idx, p, fill);
        sha256_transform(ctx, ctx.buffer);
        p += fill;
        len -= fill;
        idx = 0;
    }
    while (len >= 64) {
        sha256_transform(ctx, p);
        p += 64;
        len -= 64;
    }
    if (len > 0) {
        std::memcpy(ctx.buffer + idx, p, len);
    }
}

void sha256_final(Sha256Ctx &ctx, uint8_t out[32]) {
    uint8_t pad[64] = {};
    pad[0] = 0x80u;
    const uint64_t bits = ctx.bitcount;
    const size_t idx = static_cast<size_t>((bits >> 3) & 63u);
    const size_t pad_len = (idx < 56) ? (56 - idx) : (120 - idx);
    sha256_update(ctx, pad, pad_len);

    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) {
        len_be[i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xFFu);
    }
    sha256_update(ctx, len_be, 8);

    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((ctx.state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((ctx.state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((ctx.state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(ctx.state[i] & 0xFFu);
    }
}

std::string hex_key(const uint8_t key[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[static_cast<size_t>(i * 2 + 0)] = kHex[(key[i] >> 4) & 0xFu];
        s[static_cast<size_t>(i * 2 + 1)] = kHex[key[i] & 0xFu];
    }
    return s;
}

void make_dir_if_needed(const std::string &path) {
#if defined(_WIN32)
    _mkdir(path.c_str());
#else
    mkdir(path.c_str(), 0755);
#endif
}

struct DiskHeader {
    uint32_t magic;
    uint32_t version;
    uint8_t key[32];
    uint8_t sm;
    uint8_t stage;
    uint8_t num_gprs;
    uint8_t num_control_barriers;
    uint32_t max_warps_per_sm;
    uint32_t num_instrs;
    uint64_t num_static_cycles;
    uint32_t slm_size;
    uint32_t crs_size;
    uint32_t smem_size;
    uint16_t local_size[3];
    uint8_t flags;
    uint8_t pad0;
    uint32_t sph[32];
    uint32_t code_size;
    uint32_t asm_size;
    NVAirReflection reflection;
};

}

void compute_compile_cache_key(
    uint8_t sm,
    const uint8_t *bitcode,
    size_t bitcode_size,
    const NVAirCompileOptions *opts,
    uint8_t out_key[32]) {
    Sha256Ctx ctx;
    sha256_init(ctx);
    const uint32_t ver = kCacheFormatVersion;
    sha256_update(ctx, &ver, sizeof(ver));
    sha256_update(ctx, &sm, sizeof(sm));
    if (bitcode && bitcode_size > 0) {
        sha256_update(ctx, bitcode, bitcode_size);
    }
    if (opts) {
        if (opts->entry_name) {
            sha256_update(ctx, opts->entry_name, std::strlen(opts->entry_name) + 1);
        }
        sha256_update(ctx, opts->workgroup_size_override, sizeof(opts->workgroup_size_override));
        const uint8_t flags = (opts->force_sample_shading ? 1u : 0u) |
                              (opts->has_object_shader ? 2u : 0u) |
                              (opts->dump_asm ? 4u : 0u);
        sha256_update(ctx, &flags, sizeof(flags));
        sha256_update(ctx, &opts->num_function_constants, sizeof(opts->num_function_constants));
        if (opts->function_constants && opts->num_function_constants > 0) {
            sha256_update(
                ctx,
                opts->function_constants,
                sizeof(NVAirFunctionConstant) * opts->num_function_constants);
        }
    }
    sha256_final(ctx, out_key);
}

bool cache_load_record(
    const char *cache_dir,
    const uint8_t key[32],
    CacheRecord &out_rec) {
    if (!cache_dir || !cache_dir[0]) {
        return false;
    }
    const std::string path = std::string(cache_dir) + "/" + hex_key(key) + ".nvsass";
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }

    DiskHeader hdr = {};
    if (!in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr))) {
        return false;
    }
    if (hdr.magic != kCacheMagic || hdr.version != kCacheFormatVersion) {
        return false;
    }
    if (std::memcmp(hdr.key, key, 32) != 0) {
        return false;
    }
    if (hdr.code_size == 0 || hdr.code_size > (64u * 1024u * 1024u) ||
        hdr.asm_size > (64u * 1024u * 1024u)) {
        return false;
    }

    out_rec.sm = hdr.sm;
    out_rec.stage = hdr.stage;
    out_rec.num_gprs = hdr.num_gprs;
    out_rec.num_control_barriers = hdr.num_control_barriers;
    out_rec.max_warps_per_sm = hdr.max_warps_per_sm;
    out_rec.num_instrs = hdr.num_instrs;
    out_rec.num_static_cycles = hdr.num_static_cycles;
    out_rec.slm_size = hdr.slm_size;
    out_rec.crs_size = hdr.crs_size;
    out_rec.smem_size = hdr.smem_size;
    std::memcpy(out_rec.local_size, hdr.local_size, sizeof(out_rec.local_size));
    out_rec.writes_depth = (hdr.flags & 1u) != 0;
    out_rec.early_fragment_tests = (hdr.flags & 2u) != 0;
    out_rec.writes_layer = (hdr.flags & 4u) != 0;
    out_rec.writes_point_size = (hdr.flags & 8u) != 0;
    std::memcpy(out_rec.sph, hdr.sph, sizeof(out_rec.sph));
    out_rec.reflection = hdr.reflection;

    out_rec.code.resize(hdr.code_size);
    if (!in.read(reinterpret_cast<char *>(out_rec.code.data()), hdr.code_size)) {
        return false;
    }
    out_rec.asm_str.resize(hdr.asm_size);
    if (hdr.asm_size > 0 &&
        !in.read(&out_rec.asm_str[0], hdr.asm_size)) {
        return false;
    }
    return true;
}

bool cache_store_record(
    const char *cache_dir,
    const uint8_t key[32],
    const CacheRecord &rec) {
    if (!cache_dir || !cache_dir[0]) {
        return false;
    }
    make_dir_if_needed(cache_dir);

    const std::string base = std::string(cache_dir) + "/" + hex_key(key);
    const std::string final_path = base + ".nvsass";
#if defined(_WIN32)
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    const std::string tmp_path = base + ".tmp." + std::to_string(pid);

    DiskHeader hdr = {};
    hdr.magic = kCacheMagic;
    hdr.version = kCacheFormatVersion;
    std::memcpy(hdr.key, key, 32);
    hdr.sm = rec.sm;
    hdr.stage = rec.stage;
    hdr.num_gprs = rec.num_gprs;
    hdr.num_control_barriers = rec.num_control_barriers;
    hdr.max_warps_per_sm = rec.max_warps_per_sm;
    hdr.num_instrs = rec.num_instrs;
    hdr.num_static_cycles = rec.num_static_cycles;
    hdr.slm_size = rec.slm_size;
    hdr.crs_size = rec.crs_size;
    hdr.smem_size = rec.smem_size;
    std::memcpy(hdr.local_size, rec.local_size, sizeof(hdr.local_size));
    hdr.flags = (rec.writes_depth ? 1u : 0u) |
                (rec.early_fragment_tests ? 2u : 0u) |
                (rec.writes_layer ? 4u : 0u) |
                (rec.writes_point_size ? 8u : 0u);
    std::memcpy(hdr.sph, rec.sph, sizeof(hdr.sph));
    hdr.code_size = static_cast<uint32_t>(rec.code.size());
    hdr.asm_size = static_cast<uint32_t>(rec.asm_str.size());
    hdr.reflection = rec.reflection;

    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            return false;
        }
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        if (!rec.code.empty()) {
            out.write(reinterpret_cast<const char *>(rec.code.data()),
                      static_cast<std::streamsize>(rec.code.size()));
        }
        if (!rec.asm_str.empty()) {
            out.write(rec.asm_str.data(), static_cast<std::streamsize>(rec.asm_str.size()));
        }
        if (!out.good()) {
            std::remove(tmp_path.c_str());
            return false;
        }
    }

#if defined(_WIN32)
    std::remove(final_path.c_str());
#endif
    if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

}

extern "C" void nvair_sha256(const void *data, size_t size, uint8_t out_hash[32]) {
    nvair::Sha256Ctx ctx;
    nvair::sha256_init(ctx);
    if (data && size > 0) {
        nvair::sha256_update(ctx, data, size);
    }
    nvair::sha256_final(ctx, out_hash);
}
