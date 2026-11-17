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
 * File         : prefetcher/pref_chase.c
 * Author       : Litz Lab
 * Date         : 11/2026
 * Description  : Pointer-chase-aware prefetcher, address-only. See pref_chase.h.
 ***************************************************************************************/

#include "prefetcher/pref_chase.h"

#include <stdlib.h>
#include <string.h>

#include "globals/assert.h"
#include "globals/global_defs.h"
#include "globals/global_types.h"
#include "globals/global_vars.h"
#include "globals/utils.h"

#include "isa/isa_macros.h"
#include "memory/memory.param.h"
#include "prefetcher/pref.param.h"

#include "libs/cache_lib.h"
#include "memory/memory.h"
#include "prefetcher/pref_common.h"

#include "cmp_model.h"
#include "dcache_stage.h"
#include "op.h"
#include "statistics.h"

/**************************************************************************************/
/* Types */

/* Whether an architectural register currently holds a value loaded from memory. */
typedef struct {
  Flag from_load;
} Reg_Origin;

/* PC table entry (hardware state). */
typedef struct {
  Addr pc;
  uns16 loads;     // retired instances (halved with consumed when it saturates)
  uns16 consumed;  // instances whose address came from a loaded value
  Addr last_line;  // stride training, on retired accesses
  int64 delta;     // trained stride, in lines
  uns8 conf;       // 2-bit stride confidence
  Flag frontier_valid;
  Addr frontier;   // furthest line prefetched along delta
} Chase_PC_Entry;

typedef struct {
  Reg_Origin reg_origin[NUM_REG_IDS];
  Chase_PC_Entry* pc_table;
} Chase_Core;

/**************************************************************************************/
/* Globals */

static Chase_Core* chase_cores = NULL;
static uns8 chase_prefetcher_id = 0;

#define PC_COUNTER_MAX 1024
#define PC_MIN_LOADS 16
#define CONF_MAX 3
#define LINES_PER_PAGE_LOG2 6  // 4KB pages of 64B lines

/**************************************************************************************/
/* Helpers */

static inline uns pc_index(Addr pc) {
  return (uns)((pc ^ (pc >> 11) ^ (pc >> 23)) % PREF_CHASE_PC_TABLE_SIZE);
}

static Chase_PC_Entry* pc_lookup(Chase_Core* core, Addr pc, Flag alloc) {
  Chase_PC_Entry* e = &core->pc_table[pc_index(pc)];
  if (e->pc == pc)
    return e;
  if (!alloc)
    return NULL;
  memset(e, 0, sizeof(*e));
  e->pc = pc;
  return e;
}

static inline Flag pc_is_chase(const Chase_PC_Entry* e) {
  return e->loads >= PC_MIN_LOADS && 2 * e->consumed >= e->loads;
}

static inline Flag line_in_dcache(uns proc_id, Addr line) {
  Addr line_addr;
  return cache_access(&cmp_model.dcache_stage[proc_id].dcache, line << LOG2(DCACHE_LINE_SIZE), &line_addr, FALSE) !=
         NULL;
}

static inline Flag line_present(uns proc_id, Addr line) {
  if (line_in_dcache(proc_id, line))
    return TRUE;
  Addr line_addr;
  return MLC_PRESENT &&
         cache_access(&mem->uncores[proc_id].mlc->cache, line << LOG2(DCACHE_LINE_SIZE), &line_addr, FALSE) != NULL;
}

static void train_stride(Chase_PC_Entry* e, Addr line) {
  if (e->last_line && line != e->last_line) {  // same-line repeats carry no stride
    int64 d = (int64)line - (int64)e->last_line;
    if (d == e->delta) {
      if (e->conf < CONF_MAX)
        e->conf++;
    } else if (e->conf > 0) {
      e->conf--;
    } else {
      e->delta = d;
      e->frontier_valid = FALSE;
    }
  }
  e->last_line = line;
}

/**************************************************************************************/
/* Init */

void pref_chase_init(HWP* hwp) {
  if (!PREF_CHASE_ON)
    return;
  ASSERTM(0, PREF_FRAMEWORK_ON, "--pref_chase_on needs --pref_framework_on 1\n");
  ASSERTM(0, MLC_PRESENT, "--pref_chase_on fills the MLC; it needs --mlc_present 1\n");
  ASSERTM(0, PREF_CHASE_PC_TABLE_SIZE > 0 && PREF_CHASE_DEGREE > 0 && PREF_CHASE_DISTANCE > 0,
          "pref_chase table size, degree and distance must be > 0\n");
  ASSERTM(0, PREF_CHASE_DCACHE_LINES == 0 || PREF_DL0_FILL_DCACHE,
          "--pref_chase_dcache_lines needs --pref_dl0_fill_dcache 1, or dcache prefetches go to the LLC instead\n");

  /* Enabled so prefetches carry a valid prefetcher id. No training level is configured,
     so the framework's per-level hook loops skip this prefetcher; it is driven directly
     by pref_chase_retire and pref_chase_dcache_miss. */
  hwp->hwp_info->enabled = TRUE;
  chase_prefetcher_id = hwp->hwp_info->id;

  chase_cores = (Chase_Core*)calloc(NUM_CORES, sizeof(Chase_Core));
  for (uns i = 0; i < NUM_CORES; i++) {
    chase_cores[i].pc_table = (Chase_PC_Entry*)calloc(PREF_CHASE_PC_TABLE_SIZE, sizeof(Chase_PC_Entry));
    ASSERTM(0, chase_cores[i].pc_table, "pref_chase allocation failed\n");
  }
}

/**************************************************************************************/
/* Learning at retire (on-path, program order) */

void pref_chase_retire(Op* op) {
  if (!PREF_CHASE_ON || !chase_cores || op->off_path)
    return;
  Chase_Core* core = &chase_cores[op->proc_id];
  const Static_Op_Info* uop = op->uop;

  if (uop->mem_type == MEM_LD) {
    Flag addr_from_load = FALSE;
    for (uns i = 0; i < uop->num_src_regs && !addr_from_load; i++) {
      uns16 id = uop->srcs[i].id;
      addr_from_load = id < NUM_REG_IDS && core->reg_origin[id].from_load;
    }
    Chase_PC_Entry* e = pc_lookup(core, op->inst->addr, addr_from_load);
    if (e) {
      if (addr_from_load) {
        e->consumed++;
        STAT_EVENT(op->proc_id, CHASE_LINK_LEARNED);
      }
      e->loads++;
      if (e->loads >= PC_COUNTER_MAX) {
        e->loads >>= 1;
        e->consumed >>= 1;
      }
      if (op->oracle_info.va)
        train_stride(e, op->oracle_info.va >> LOG2(DCACHE_LINE_SIZE));
    }
    for (uns i = 0; i < uop->num_dest_regs; i++) {
      uns16 id = uop->dests[i].id;
      if (id < NUM_REG_IDS)
        core->reg_origin[id].from_load = TRUE;
    }
    return;
  }

  /* Non-load: a value derived from one loaded pointer (mov, lea, add imm) stays a
     loaded value; anything that mixes registers or makes a new value does not. */
  Flag carried = uop->num_src_regs == 1 && uop->srcs[0].id < NUM_REG_IDS &&
                 core->reg_origin[uop->srcs[0].id].from_load;
  for (uns i = 0; i < uop->num_dest_regs; i++) {
    uns16 id = uop->dests[i].id;
    if (id < NUM_REG_IDS)
      core->reg_origin[id].from_load = carried;
  }
}

/**************************************************************************************/
/* Trigger: dcache miss by a confident chase PC */

void pref_chase_dcache_miss(Op* op) {
  if (!PREF_CHASE_ON || !chase_cores || !PREF_CHASE_STRIDE_ON || op->off_path || op->uop->mem_type != MEM_LD)
    return;
  uns proc_id = op->proc_id;
  Chase_PC_Entry* e = pc_lookup(&chase_cores[proc_id], op->inst->addr, FALSE);
  if (!e || !pc_is_chase(e))
    return;
  STAT_EVENT(proc_id, CHASE_TRIGGER);
  if (e->conf < PREF_CHASE_CONF_THRESH || e->delta == 0) {
    STAT_EVENT(proc_id, CHASE_TRIGGER_NO_STRIDE);
    return;
  }

  Addr line = op->oracle_info.va >> LOG2(DCACHE_LINE_SIZE);
  int64 d = e->delta;
  /* Keep the frontier only while this miss is within reach of it along d. */
  if (e->frontier_valid) {
    int64 ahead = ((int64)e->frontier - (int64)line) / d;
    if (ahead < 0 || ahead > (int64)(PREF_CHASE_DISTANCE + PREF_CHASE_DEGREE))
      e->frontier_valid = FALSE;
  }

  for (uns k = PREF_CHASE_DISTANCE; k < PREF_CHASE_DISTANCE + PREF_CHASE_DEGREE; k++) {
    Addr target = (Addr)((int64)line + (int64)k * d);
    if (!PREF_CHASE_CROSS_PAGE && (target >> LINES_PER_PAGE_LOG2) != (line >> LINES_PER_PAGE_LOG2)) {
      STAT_EVENT(proc_id, CHASE_PF_PAGE_CROSS);
      break;
    }
    if (e->frontier_valid && (d > 0 ? target <= e->frontier : target >= e->frontier)) {
      STAT_EVENT(proc_id, CHASE_PF_ALREADY_SENT);
      continue;
    }
    /* The nearest --pref_chase_dcache_lines targets go to the dcache, the rest to the MLC. */
    Flag to_dcache = k - PREF_CHASE_DISTANCE < PREF_CHASE_DCACHE_LINES;
    if (to_dcache ? line_in_dcache(proc_id, target) : line_present(proc_id, target)) {
      STAT_EVENT(proc_id, CHASE_PF_PRESENT);
    } else if (to_dcache && pref_addto_dl0req_queue(proc_id, target, chase_prefetcher_id)) {
      STAT_EVENT(proc_id, CHASE_PF_ISSUED_DCACHE);
    } else if (!to_dcache && pref_addto_umlc_req_queue(proc_id, target, chase_prefetcher_id)) {
      STAT_EVENT(proc_id, CHASE_PF_ISSUED);
    } else {
      STAT_EVENT(proc_id, CHASE_PF_QUEUE_FULL);
      break;
    }
    e->frontier = target;
    e->frontier_valid = TRUE;
  }
}
