// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#pragma once

#include <hip/hip_runtime.h>

#include <iostream>

struct launch_params
{
    int blocks                = 0;
    int threads               = 0;
    int occupancy             = 0;
    int multiprocessors       = 0;
    int max_threads_per_block = 0;
};

/// Compute the launch bounds (block size and grid size). By default we'll
/// launch a benchmark with a provisioning factor of 1x the grid size that would
/// achieve the maximum active blocks. The launch bounds can be overwritten by
/// setting `threads`, `blocks` and `provision`.
template<typename T>
inline launch_params get_benchmark_launch_parameters(T                kernel,
                                                     std::string_view kernel_name,
                                                     int              user_threads,
                                                     int              user_blocks,
                                                     int              user_provision)
{
    launch_params params{};

    int dev_id;
    HIP_CHECK(hipGetDevice(&dev_id));

    HIP_CHECK(hipDeviceGetAttribute(&params.multiprocessors,
                                    hipDeviceAttributeMultiprocessorCount,
                                    dev_id));

    HIP_CHECK(hipDeviceGetAttribute(&params.max_threads_per_block,
                                    hipDeviceAttributeMaxThreadsPerBlock,
                                    dev_id));

    if(user_threads > 0)
    {
        // Sanity check for user threads not exceeding device limit
        if(user_threads > params.max_threads_per_block)
        {
            std::cerr << "[Error] User threads (" << user_threads << ") exceed device limit (" << params.max_threads_per_block << ") for the current GPU\n";
            exit(EXIT_FAILURE);
        }

        params.threads = user_threads;
        HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&params.occupancy,
                                                               kernel,
                                                               params.threads,
                                                               0));

        // Sanity check for zero occupancy with user provided threads
        if(params.occupancy == 0)
        {
            std::cerr << "[Error] Kernel " << kernel_name << " cannot be launched with " << params.threads << " threads due to zero occupancy.\n";
            exit(EXIT_FAILURE);
        }
    }
    else
    {
        // Heuristic that picks thread count that maximizes occupancy
        constexpr int thread_options[] = {32, 64, 128, 256, 512, 1024};
        for(int t : thread_options)
        {

            if(t > params.max_threads_per_block)
                continue;

            int current_occupancy = 0;
            HIP_CHECK(
                hipOccupancyMaxActiveBlocksPerMultiprocessor(&current_occupancy, kernel, t, 0));

            // Prefer configurations with higher occupancy.
            // If occupancy is equal, prefer larger block sizes to increase in-flight threads.
            if(current_occupancy > params.occupancy
               || (current_occupancy == params.occupancy && t > params.threads))
            {
                // Sanity check for threads not exceeding device limit
                if(t > params.max_threads_per_block)
                {
                    std::cerr << "[Error] Occupancy helper: computed threads (" << t << ") exceed device limit (" << params.max_threads_per_block << ") for the current GPU\n";
                    exit(EXIT_FAILURE);
                }

                params.threads   = t;
                params.occupancy = current_occupancy;
            }
        }
    }

    // Check if user specified blocks beyond default 0
    if(user_blocks > 0)
    {
        params.blocks = user_blocks;
    }
    else
    {
        // Multiplied by provision factor
        params.blocks = params.occupancy * params.multiprocessors * user_provision;
    }

    //Sanity check for zero occupancy and zero threads
    if(params.threads == 0 || params.occupancy == 0)
    {
        std::cerr << "[Error] Kernel " << kernel_name << ": No valid thread configuration found.\n";
        exit(EXIT_FAILURE);
    }

    return params;
}
