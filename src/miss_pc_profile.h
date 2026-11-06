/*
 * Copyright 2025 University of California Santa Cruz
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/***************************************************************************************
 * File         : miss_pc_profile.h
 * Author       : Litz Lab
 * Date         : 11/2026
 * Description  : Per-PC on-path demand-load miss profile for the dcache and the MLC:
 *                miss counts, MPKI, access pattern, instruction, and pointer chasing.
 *                Misses arrive through the prefetcher framework's miss hooks.
 *                Enabled with --miss_pc_profile 1 (needs --pref_framework_on 1).
 ***************************************************************************************/

#ifndef __MISS_PC_PROFILE_H__
#define __MISS_PC_PROFILE_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "globals/global_types.h"

struct Op_struct;

/**************************************************************************************/
/* External Methods */

void miss_pc_profile_dcache_miss(uns8 proc_id, Addr line_addr, Addr pc);
void miss_pc_profile_mlc_miss(uns8 proc_id, Addr line_addr, Addr pc);
void miss_pc_profile_retire_load(struct Op_struct* op);
void miss_pc_profile_reset(void);
void miss_pc_profile_dump(uns8 proc_id);

#ifdef __cplusplus
}
#endif

#endif /* #ifndef __MISS_PC_PROFILE_H__ */
