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
 * File         : prefetcher/pref_chase.h
 * Author       : Litz Lab
 * Date         : 11/2026
 * Description  : Pointer-chase-aware prefetcher, address-only (no data values, no
 *                future knowledge). Runs alongside the configured prefetchers; enabled
 *                with --pref_chase_on 1.
 *
 *                Chase-PC detection (at retire, on-path only): a load whose address
 *                register was written by an earlier load -- directly, or through
 *                single-source ALU ops such as mov/lea/add-immediate -- consumed a
 *                loaded pointer. A PC table counts, per load PC, how often that
 *                happens; a PC is a chase PC when at least half its retired
 *                instances do.
 *
 *                Chase stride (--pref_chase_stride_on): each chase PC also trains a
 *                line-granular stride (2-bit confidence) on its retired accesses,
 *                ignoring same-line repeats. On an on-path dcache miss by a confident
 *                chase PC, prefetch --pref_chase_degree lines along the stride into
 *                the MLC, starting --pref_chase_distance strides ahead, within the
 *                4KB page. This covers pointer chains whose nodes are laid out in
 *                order (e.g. gcc's lists), which a stride prefetcher not restricted to
 *                chase PCs dilutes across every load.
 *
 *                DCache fill (--pref_chase_dcache_lines N, with --pref_dl0_fill_dcache 1):
 *                the N nearest targets of each trigger go through the DL0 prefetch
 *                queue and fill the dcache; the remaining degree - N fill the MLC.
 *
 *                Temporal (--pref_chase_temporal_on): a correlation table maps (chase PC,
 *                line) to the next line that PC missed on (or first hit after a
 *                prefetch), learned in the order the dcache sees them. On each such
 *                event the table is walked up to --pref_chase_temporal_depth lines
 *                and the part of the chain not yet sent is prefetched (into the dcache
 *                with --pref_chase_temporal_dcache). Chains follow scattered node
 *                layouts that have no stride, as long as the program revisits them.
 *                When the stride path has a confident stride for a PC, it issues
 *                instead and the temporal path only trains.
 *                --pref_chase_temporal_issue 0 trains and scores predictions only.
 *                --pref_chase_temporal_offset_bits N stores the successor as an N-bit
 *                signed offset from the entry's line instead of a full line address;
 *                successors out of range are not recorded.
 ***************************************************************************************/

#ifndef __PREF_CHASE_H__
#define __PREF_CHASE_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "globals/global_types.h"

struct HWP_struct;
struct Op_struct;

void pref_chase_init(struct HWP_struct* hwp);
void pref_chase_retire(struct Op_struct* op);       // every retired op, in order
void pref_chase_dcache_miss(struct Op_struct* op);  // demand load miss in the dcache
void pref_chase_dcache_pref_hit(struct Op_struct* op);  // first demand hit on a prefetched dcache line

#ifdef __cplusplus
}
#endif

#endif /* #ifndef __PREF_CHASE_H__ */
