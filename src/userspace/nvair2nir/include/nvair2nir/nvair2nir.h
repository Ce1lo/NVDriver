//
// nvair2nir.h
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVAIR2NIR_NVAIR2NIR_H
#define NVAIR2NIR_NVAIR2NIR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(NVAIR2NAK_EXPORTS)
#    define NVAIR_API __declspec(dllexport)
#  elif defined(NVAIR2NAK_SHARED)
#    define NVAIR_API __declspec(dllimport)
#  else
#    define NVAIR_API
#  endif
#else
#  define NVAIR_API __attribute__((visibility("default")))
#endif

#define NV_ROOT_CBUF_INDEX               0u
#define NV_ROOT_CBUF_BUFFERS_OFFSET      0x000u
#define NV_ROOT_CBUF_MAX_BUFFERS         31u
#define NV_ROOT_CBUF_BUFFER_SIZES_OFFSET 0x100u
#define NV_ROOT_CBUF_TEXTURES_OFFSET     0x180u
#define NV_ROOT_CBUF_MAX_TEXTURES        128u
#define NV_ROOT_CBUF_SAMPLERS_OFFSET     0x380u
#define NV_ROOT_CBUF_MAX_SAMPLERS        16u
#define NV_ROOT_CBUF_TG_OFFSETS_OFFSET   0x3C0u
#define NV_ROOT_CBUF_MAX_TG_BUFFERS      31u
#define NV_ROOT_CBUF_GRID_THREADS_OFFSET 0x440u
#define NV_ROOT_CBUF_GRID_GROUPS_OFFSET  0x450u
#define NV_ROOT_CBUF_TG_THREADS_OFFSET   0x460u
#define NV_ROOT_CBUF_BASE_DRAW_OFFSET    0x470u
#define NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET  0x480u
#define NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET 0x490u
#define NV_ROOT_CBUF_PRINTF_BUF_OFFSET   0x4A0u
#define NV_ROOT_CBUF_TOTAL_SIZE          0x500u

#define NVAIR_MAX_BINDINGS               64u
#define NVAIR_MAX_STAGE_IOS              32u
#define NVAIR_MAX_QMD_SIZE               384u

typedef enum NVAirStatus {
    NVAIR_OK = 0,
    NVAIR_ERR_INVALID_ARG = -1,
    NVAIR_ERR_UNSUPPORTED_SM = -2,
    NVAIR_ERR_PARSE_METALLIB = -3,
    NVAIR_ERR_PARSE_BITCODE = -4,
    NVAIR_ERR_ENTRY_NOT_FOUND = -5,
    NVAIR_ERR_UNSUPPORTED_IR = -6,
    NVAIR_ERR_NIR_VALIDATION = -7,
    NVAIR_ERR_NAK_COMPILE = -8,
    NVAIR_ERR_OUT_OF_MEMORY = -9,
} NVAirStatus;

typedef enum NVAirStage {
    NVAIR_STAGE_VERTEX = 0,
    NVAIR_STAGE_FRAGMENT = 1,
    NVAIR_STAGE_COMPUTE = 2,
    NVAIR_STAGE_MESH = 3,
    NVAIR_STAGE_OBJECT = 4,
    NVAIR_STAGE_UNKNOWN = 0xFF,
} NVAirStage;

typedef enum NVAirBindingKind {
    NVAIR_BINDING_BUFFER = 0,
    NVAIR_BINDING_TEXTURE = 1,
    NVAIR_BINDING_SAMPLER = 2,
    NVAIR_BINDING_THREADGROUP = 3,
    NVAIR_BINDING_INDIRECT_BUFFER = 4,
} NVAirBindingKind;

typedef enum NVAirAccess {
    NVAIR_ACCESS_READ = 1,
    NVAIR_ACCESS_WRITE = 2,
    NVAIR_ACCESS_READ_WRITE = 3,
    NVAIR_ACCESS_SAMPLE = 4,
} NVAirAccess;

typedef enum NVAirInterpMode {
    NVAIR_INTERP_SMOOTH = 0,
    NVAIR_INTERP_NOPERSPECTIVE = 1,
    NVAIR_INTERP_FLAT = 2,
} NVAirInterpMode;

typedef struct NVAirFunctionConstant {
    uint32_t index;
    uint32_t byte_size;
    uint8_t data[16];
} NVAirFunctionConstant;

typedef struct NVAirCompileOptions {
    const char *entry_name;
    const NVAirFunctionConstant *function_constants;
    uint32_t num_function_constants;
    uint16_t workgroup_size_override[3];
    bool force_sample_shading;
    bool has_object_shader;
    bool dump_asm;
    bool dump_nir;
    bool skip_cache;
    const char *cache_dir;
} NVAirCompileOptions;

typedef struct NVAirBinding {
    NVAirBindingKind kind;
    NVAirAccess access;
    uint32_t slot;
    uint32_t array_size;
    uint32_t address_space;
    uint32_t elem_size;
    uint32_t arg_index;
    char name[64];
} NVAirBinding;

typedef struct NVAirStageIO {
    uint32_t semantic_slot;
    uint32_t user_location;
    uint32_t components;
    NVAirInterpMode interp;
    bool is_output;
    char name[64];
} NVAirStageIO;

typedef struct NVAirReflection {
    NVAirStage stage;
    uint16_t air_version[3];
    uint16_t metal_version[3];
    char entry_name[128];
    NVAirBinding bindings[NVAIR_MAX_BINDINGS];
    uint32_t num_bindings;
    NVAirStageIO stage_ios[NVAIR_MAX_STAGE_IOS];
    uint32_t num_stage_ios;
    uint16_t workgroup_size[3];
    bool has_fixed_workgroup_size;
    uint16_t max_vertices;
    uint16_t max_primitives;
    bool uses_discard;
    bool writes_depth;
} NVAirReflection;

typedef struct NVAirMetallibEntry {
    char name[128];
    NVAirStage stage;
    uint16_t air_version[2];
    uint16_t lang_version[2];
    uint64_t bitcode_offset;
    uint64_t bitcode_size;
    uint8_t sha256[32];
} NVAirMetallibEntry;

typedef struct NVAirShaderResult {
    NVAirStatus status;
    uint8_t sm;
    NVAirStage stage;
    uint8_t num_gprs;
    uint8_t num_control_barriers;
    uint32_t max_warps_per_sm;
    uint32_t num_instrs;
    uint64_t num_static_cycles;
    uint32_t slm_size;
    uint32_t crs_size;
    uint32_t smem_size;
    uint16_t local_size[3];
    bool writes_depth;
    bool early_fragment_tests;
    bool writes_layer;
    bool writes_point_size;
    uint32_t sph[32];
    const uint8_t *code;
    uint32_t code_size;
    const char *asm_str;
    const char *nir_str;
    uint8_t cache_key[32];
    bool cache_hit;
    NVAirReflection reflection;
    char error_msg[512];
} NVAirShaderResult;

typedef struct NVAirQmdCbuf {
    uint32_t index;
    uint32_t size;
    uint64_t addr;
} NVAirQmdCbuf;

typedef struct NVAirQmdDesc {
    uint64_t program_addr;
    uint32_t smem_size;
    uint32_t grid_size[3];
    uint32_t num_cbufs;
    NVAirQmdCbuf cbufs[8];
} NVAirQmdDesc;

typedef struct NVAirCompiler NVAirCompiler;

NVAIR_API NVAirCompiler *nvair_compiler_create(uint8_t sm);
NVAIR_API void nvair_compiler_destroy(NVAirCompiler *compiler);

NVAIR_API NVAirStatus nvair_metallib_list(
    const void *data,
    size_t size,
    NVAirMetallibEntry *out_entries,
    uint32_t max_entries,
    uint32_t *out_total_count);

NVAIR_API NVAirStatus nvair_compile_metallib(
    NVAirCompiler *compiler,
    const void *data,
    size_t size,
    const NVAirCompileOptions *options,
    NVAirShaderResult **out_result);

NVAIR_API NVAirStatus nvair_compile_bitcode(
    NVAirCompiler *compiler,
    const void *bitcode,
    size_t bitcode_size,
    const NVAirCompileOptions *options,
    NVAirShaderResult **out_result);

NVAIR_API void nvair_result_destroy(NVAirShaderResult *result);

NVAIR_API uint32_t nvair_qmd_size(const NVAirCompiler *compiler);
NVAIR_API NVAirStatus nvair_fill_qmd(
    const NVAirCompiler *compiler,
    const NVAirShaderResult *result,
    const NVAirQmdDesc *desc,
    void *qmd_out,
    size_t qmd_size);

NVAIR_API void nvair_sha256(const void *data, size_t size, uint8_t out_hash[32]);

#ifdef __cplusplus
}
#endif

#endif
