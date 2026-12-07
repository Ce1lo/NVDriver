//
// air_nir_bridge.hpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVAIR2NIR_AIR_NIR_BRIDGE_HPP
#define NVAIR2NIR_AIR_NIR_BRIDGE_HPP

#include "nvair_internal.hpp"

#include "compiler/nir/nir.h"
#include "nouveau/compiler/nak.h"
#include "nouveau/headers/nv_device_info.h"

namespace nvair {

NVAirStatus translate_air_to_nir(
    const AirModule &mod,
    const AirEntryPoint &ep,
    const struct nak_compiler *nak,
    const NVAirCompileOptions *opts,
    nir_shader **out_nir,
    NVAirReflection &out_reflection,
    std::string &out_err);

}

#endif
