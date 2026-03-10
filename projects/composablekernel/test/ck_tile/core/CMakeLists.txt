# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

message("-- Adding: test/ck_tile/core/")

add_gtest_executable(test_coordinate_transform test_coordinate_transform.cpp)

add_subdirectory(arch)
