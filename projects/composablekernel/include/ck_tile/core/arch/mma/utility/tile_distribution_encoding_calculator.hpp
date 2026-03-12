// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file tile_distribution_encoding_calculator.hpp
 * @brief Generate TileDistributionEncodings describing register mappings for any MmaOp
 * @details Defines TileDistrEncCalc, which takes an amdgcn_mma type (MmaOp) and provides
 * ABC warp distribution encodings for mapping matrix fragment coordinates to register coordinates
 * (lane, vector item) and vice versa.
 */

#pragma once

#include "ck_tile/core/tensor/tensor_descriptor.hpp"
#include "ck_tile/core/tensor/tile_distribution.hpp"

namespace ck_tile::core::arch::mma {
template <typename MmaOp,
          bool CTranspose         = false,
          index_t SFactor_        = 1,
          index_t AttrNumAccessA_ = 1,
          index_t AttrNumAccessB_ = AttrNumAccessA_>
struct TileDistrEncCalc
{
    using AWarpDstrEncoding =
        tile_distribution_encoding<sequence<MmaOp::kARepeat>,
                                   tuple<sequence<MmaOp::kM>,
                                         sequence<MmaOp::kAKNumAccess,
                                                  MmaOp::kK / MmaOp::kABKPerLane,
                                                  MmaOp::kABKPerLane / MmaOp::kAKNumAccess>>,
                                   tuple<sequence<0, 2, 1>>,
                                   tuple<sequence<0, 1, 0>>,
                                   sequence<2, 2>,
                                   sequence<0, 2>>;

    using BWarpDstrEncoding =
        tile_distribution_encoding<sequence<MmaOp::kBRepeat>,
                                   tuple<sequence<MmaOp::kM>,
                                         sequence<MmaOp::kBKNumAccess,
                                                  MmaOp::kK / MmaOp::kABKPerLane,
                                                  MmaOp::kABKPerLane / MmaOp::kBKNumAccess>>,
                                   tuple<sequence<0, 2, 1>>,
                                   tuple<sequence<0, 1, 0>>,
                                   sequence<2, 2>,
                                   sequence<0, 2>>;

    static constexpr auto get_cwarp_dstr_encoding()
    {
        if constexpr(MmaOp::kCMNumAccess == MmaOp::kCMPerLane)
        {
            return tile_distribution_encoding<
                sequence<1>,
                tuple<sequence<MmaOp::kCMPerLane, MmaOp::kM / MmaOp::kCMPerLane>,
                      sequence<MmaOp::kN>>,
                tuple<sequence<1, 2>>,
                tuple<sequence<1, 0>>,
                sequence<1>,
                sequence<0>>{};
        }
        else
        {
            return tile_distribution_encoding<
                sequence<1>,
                tuple<sequence<MmaOp::kCMNumAccess,
                               MmaOp::kM / MmaOp::kCMPerLane,
                               MmaOp::kCMPerLane / MmaOp::kCMNumAccess>,
                      sequence<MmaOp::kN>>,
                tuple<sequence<1, 2>>,
                tuple<sequence<1, 0>>,
                sequence<1, 1>,
                sequence<0, 2>>{};
        }
    }

    using CWarpDstrEncoding = decltype(get_cwarp_dstr_encoding());
};
} // namespace ck_tile::core::arch::mma
