// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>
#include <gtest/gtest.h>

#include "ck_tile/host/hip_check_error.hpp"
#include "ck_tile/host/stream_config.hpp"
#include "ck_tile/host/device_memory.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/core/arch/arch.hpp"
#include "ck_tile/core/utility/env.hpp"

#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_wmma.hpp"
#include "test/ck_tile/core/arch/mma/test_amdgcn_mma_layout_util.hpp"

#include "ck_tile/core/arch/mma/utility/tile_distribution_encoding_register_mapper.hpp"
#include "ck_tile/core/arch/mma/utility/tile_distribution_encoding_calculator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cstddef>
#include <string>
#include <tuple>

using namespace ck_tile;
using namespace ck_tile::core::arch;
using namespace mma;
using F16       = fp16_t;
using F32       = fp32_t;
using Target90a = decltype(make_amdgcn_gfx9_target<amdgcn_target_id::GFX90A>());
using Target11  = decltype(make_amdgcn_gfx11_target<amdgcn_target_id::GFX1100>());
using Target12  = decltype(make_amdgcn_gfx12_target<amdgcn_target_id::GFX1201>());

// TODO: add reference tile distribution encodings and test for logical correctness and "vector size
// correctness". Check how load and store tile are implemented for the latter.

template <typename MmaOp>
bool check_builtin_tile_distr_enc()
{
    // using AWarpDstrEncoding = RegisterMapTraits<MmaOp>::AWarpDstrEncoding;
    // using BWarpDstrEncoding = RegisterMapTraits<MmaOp>::BWarpDstrEncoding;
    // using CWarpDstrEncoding = RegisterMapTraits<MmaOp>::CWarpDstrEncoding;

    using AWarpDstrEncoding = TileDistrEncCalc<MmaOp>::AWarpDstrEncoding;
    using BWarpDstrEncoding = TileDistrEncCalc<MmaOp>::BWarpDstrEncoding;
    using CWarpDstrEncoding = TileDistrEncCalc<MmaOp>::CWarpDstrEncoding;

    TileDistrEncRegMap<AWarpDstrEncoding>::print();
    TileDistrEncRegMap<BWarpDstrEncoding>::print();
    TileDistrEncRegMap<CWarpDstrEncoding>::print();

    return true;
}

// List of builtins to test. TODO: add more.
// clang-format off
using mfma_f32_16x16x16f16            = amdgcn_mma<F16, F16, F32, 16u, 16u, 16u, DefaultMfmaCtrlFlags,                Target90a, MmaOpFamily::DENSE>;
using wmma_f32_16x16x16_f16_w32       = amdgcn_mma<F16, F16, F32, 16u, 16u, 16u, DefaultWmmaCtrlFlags<F16, F16, F32>, Target11,  MmaOpFamily::DENSE>;
using wmma_f32_16x16x16_f16_w32_gfx12 = amdgcn_mma<F16, F16, F32, 16u, 16u, 16u, DefaultWmmaCtrlFlags<F16, F16, F32>, Target12,  MmaOpFamily::DENSE>;
// clang-format on

using Builtins = ::testing::
    Types<mfma_f32_16x16x16f16, wmma_f32_16x16x16_f16_w32, wmma_f32_16x16x16_f16_w32_gfx12>;

template <typename MmaOp>
class TestTileDistrEncCalc : public ::testing::Test
{
};

TYPED_TEST_SUITE(TestTileDistrEncCalc, Builtins);

TYPED_TEST(TestTileDistrEncCalc, TestTileDistrEncCalc)
{
    EXPECT_TRUE(check_builtin_tile_distr_enc<TypeParam>());
}
