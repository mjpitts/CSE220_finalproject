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
 * File         : prefetcher/pref_chase_dmp.h
 * Author       : Litz Lab
 * Date         : 11/2026
 * Description  : Pointer-chase data-memory-dependent prefetcher (DMP). Runs alongside
 *                the configured prefetchers; enabled with --pref_chase_dmp_on 1.
 *
 *                Learning (at retire, on-path only): a load C whose address register was
 *                written by load P (directly, or through single-source ALU ops) is a link
 *                P -> C. The PC table counts how often each load PC produces / consumes
 *                such addresses. The pointer stored at P's address is recorded in a
 *                shadow memory as "the word at P.va leads to C.va".
 *
 *                Trigger: an on-path dcache miss by a chain-head PC (a confirmed producer
 *                that is not itself a consumer, or that chases itself, as in p = p->next).
 *
 *                Walk: once the line holding the current word is in the dcache or MLC,
 *                read the pointer it holds and prefetch the next node's line into the MLC;
 *                repeat up to --pref_chase_dmp_depth hops. Each hop waits for the previous
 *                line to arrive, as a real DMP must.
 *
 *                Modeling note: drmemtrace traces carry addresses, not loaded values, so the
 *                pointer values come from the shadow memory, which only knows pointers the
 *                program has already dereferenced. The model therefore follows previously
 *                traversed pointers only (an underestimate for first traversals) and never
 *                prefetches through a non-pointer value (an overestimate of accuracy).
 ***************************************************************************************/

#ifndef __PREF_CHASE_DMP_H__
#define __PREF_CHASE_DMP_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "globals/global_types.h"

struct HWP_struct;
struct Op_struct;

void pref_chase_dmp_init(struct HWP_struct* hwp);
void pref_chase_dmp_retire(struct Op_struct* op);       // every retired op, in order
void pref_chase_dmp_dcache_miss(struct Op_struct* op);  // on-path demand load miss in the dcache
void pref_chase_dmp_update(uns proc_id);                // once per cycle, from pref_update

#ifdef __cplusplus
}
#endif

#endif /* #ifndef __PREF_CHASE_DMP_H__ */
