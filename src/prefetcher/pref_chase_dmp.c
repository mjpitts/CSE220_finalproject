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
 * File         : prefetcher/pref_chase_dmp.c
 * Author       : Litz Lab
 * Date         : 11/2026
 * Description  : Pointer-chase data-memory-dependent prefetcher. See pref_chase_dmp.h.
 ***************************************************************************************/

#include "prefetcher/pref_chase_dmp.h"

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

/* Which load an architectural register's value came from, if any. */
typedef struct {
  Flag valid;
  Addr pc;  // producing load's PC
  Addr va;  // address the producing load read (where the pointer lives)
} Reg_Origin;

/* PC table entry (hardware state). Counters are halved together when loads saturates. */
typedef struct {
  Addr pc;
  uns16 loads;     // retired instances
  uns16 produced;  // instances whose value became another load's address
  uns16 consumed;  // instances whose address came from a load
  uns16 self;      // produced for a later instance of the same PC (p = p->next)
} Chase_PC_Entry;

/* Shadow memory (stands in for memory contents, not hardware): the pointer stored at
   word address key leads to the load address target. Direct mapped; collisions overwrite. */
typedef struct {
  Addr key;
  Addr target;
} Shadow_Entry;

typedef struct {
  Flag valid;
  Addr wait_addr;     // word whose line must arrive before the next pointer can be read
  uns depth_left;     // hops still allowed
  Counter step_start; // cycle the current step began (for the timeout)
} Chase_Walker;

typedef struct {
  Reg_Origin reg_origin[NUM_REG_IDS];
  Chase_PC_Entry* pc_table;
  Shadow_Entry* shadow;
  Chase_Walker* walkers;
} Chase_DMP_Core;

/**************************************************************************************/
/* Globals */

static Chase_DMP_Core* chase_cores = NULL;
static uns8 chase_prefetcher_id = 0;
static Addr shadow_mask = 0;

#define PC_COUNTER_MAX 1024
#define PC_MIN_LOADS 16

/**************************************************************************************/
/* Helpers */

static inline uns pc_index(Addr pc) {
  return (uns)((pc ^ (pc >> 11) ^ (pc >> 23)) % PREF_CHASE_DMP_PC_TABLE_SIZE);
}

static Chase_PC_Entry* pc_lookup(Chase_DMP_Core* core, Addr pc, Flag alloc) {
  Chase_PC_Entry* e = &core->pc_table[pc_index(pc)];
  if (e->pc == pc)
    return e;
  if (!alloc)
    return NULL;
  memset(e, 0, sizeof(*e));
  e->pc = pc;
  return e;
}

static inline void pc_age(Chase_PC_Entry* e) {
  if (e->loads >= PC_COUNTER_MAX) {
    e->loads >>= 1;
    e->produced >>= 1;
    e->consumed >>= 1;
    e->self >>= 1;
  }
}

static inline Flag pc_is_producer(const Chase_PC_Entry* e) {
  return e->loads >= PC_MIN_LOADS && 2 * e->produced >= e->loads;
}

static inline Flag pc_is_head(const Chase_PC_Entry* e) {
  if (!pc_is_producer(e))
    return FALSE;
  if (!PREF_CHASE_DMP_HEADS_ONLY)
    return TRUE;
  Flag consumer = 2 * e->consumed >= e->loads;
  Flag self_chasing = 2 * e->self >= e->produced;
  return !consumer || self_chasing;
}

static inline Shadow_Entry* shadow_slot(Chase_DMP_Core* core, Addr va) {
  Addr w = va >> 3;
  return &core->shadow[(w ^ (w >> 22) ^ (w >> 41)) & shadow_mask];
}

static inline Addr shadow_get(Chase_DMP_Core* core, Addr va) {
  Shadow_Entry* s = shadow_slot(core, va);
  return s->key == va ? s->target : 0;
}

static inline Flag line_present(uns proc_id, Addr addr) {
  Addr line_addr;
  if (cache_access(&cmp_model.dcache_stage[proc_id].dcache, addr, &line_addr, FALSE))
    return TRUE;
  return MLC_PRESENT && cache_access(&mem->uncores[proc_id].mlc->cache, addr, &line_addr, FALSE) != NULL;
}

/**************************************************************************************/
/* Init */

void pref_chase_dmp_init(HWP* hwp) {
  if (!PREF_CHASE_DMP_ON)
    return;
  ASSERTM(0, PREF_FRAMEWORK_ON, "--pref_chase_dmp_on needs --pref_framework_on 1\n");
  ASSERTM(0, MLC_PRESENT, "--pref_chase_dmp_on fills the MLC; it needs --mlc_present 1\n");
  ASSERTM(0, PREF_CHASE_DMP_WALKERS > 0 && PREF_CHASE_DMP_PC_TABLE_SIZE > 0, "chase DMP table sizes must be > 0\n");
  ASSERTM(0, PREF_CHASE_DMP_SHADOW_LOG2 >= 10 && PREF_CHASE_DMP_SHADOW_LOG2 <= 30, "pref_chase_dmp_shadow_log2 in [10,30]\n");

  /* Enabled so prefetches carry a valid prefetcher id. No training level is configured,
     so the framework's per-level hook loops skip this prefetcher; it is driven directly
     by pref_chase_dmp_{retire,dcache_miss,update}. */
  hwp->hwp_info->enabled = TRUE;
  chase_prefetcher_id = hwp->hwp_info->id;

  shadow_mask = (((Addr)1) << PREF_CHASE_DMP_SHADOW_LOG2) - 1;
  chase_cores = (Chase_DMP_Core*)calloc(NUM_CORES, sizeof(Chase_DMP_Core));
  for (uns i = 0; i < NUM_CORES; i++) {
    chase_cores[i].pc_table = (Chase_PC_Entry*)calloc(PREF_CHASE_DMP_PC_TABLE_SIZE, sizeof(Chase_PC_Entry));
    chase_cores[i].shadow = (Shadow_Entry*)calloc(shadow_mask + 1, sizeof(Shadow_Entry));
    chase_cores[i].walkers = (Chase_Walker*)calloc(PREF_CHASE_DMP_WALKERS, sizeof(Chase_Walker));
    ASSERTM(0, chase_cores[i].pc_table && chase_cores[i].shadow && chase_cores[i].walkers,
            "chase DMP allocation failed\n");
  }
}

/**************************************************************************************/
/* Learning at retire */

void pref_chase_dmp_retire(Op* op) {
  if (!PREF_CHASE_DMP_ON || !chase_cores || op->off_path)
    return;
  Chase_DMP_Core* core = &chase_cores[op->proc_id];
  const Static_Op_Info* uop = op->uop;

  if (uop->mem_type == MEM_LD) {
    Addr pc = op->inst->addr;
    Addr va = op->oracle_info.va;
    Chase_PC_Entry* self = pc_lookup(core, pc, FALSE);

    /* Was this load's address produced by an earlier load? */
    const Reg_Origin* src = NULL;
    for (uns i = 0; i < uop->num_src_regs && !src; i++) {
      uns16 id = uop->srcs[i].id;
      if (id < NUM_REG_IDS && core->reg_origin[id].valid)
        src = &core->reg_origin[id];
    }
    if (src && va) {
      Shadow_Entry* s = shadow_slot(core, src->va);
      s->key = src->va;
      s->target = va;
      STAT_EVENT(op->proc_id, CHASE_DMP_LINK_LEARNED);

      Chase_PC_Entry* prod = pc_lookup(core, src->pc, TRUE);
      prod->produced++;
      if (src->pc == pc)
        prod->self++;
      self = pc_lookup(core, pc, TRUE);
      self->consumed++;
    }
    if (self) {
      self->loads++;
      pc_age(self);
    }

    for (uns i = 0; i < uop->num_dest_regs; i++) {
      uns16 id = uop->dests[i].id;
      if (id < NUM_REG_IDS) {
        core->reg_origin[id].valid = va != 0;
        core->reg_origin[id].pc = pc;
        core->reg_origin[id].va = va;
      }
    }
    return;
  }

  /* Non-load: a value derived from one loaded pointer (mov, lea, add imm) keeps its
     origin; anything that mixes registers or makes a new value drops it. */
  Reg_Origin carried = {0};
  if (uop->num_src_regs == 1 && uop->srcs[0].id < NUM_REG_IDS)
    carried = core->reg_origin[uop->srcs[0].id];
  for (uns i = 0; i < uop->num_dest_regs; i++) {
    uns16 id = uop->dests[i].id;
    if (id < NUM_REG_IDS)
      core->reg_origin[id] = carried;
  }
}

/**************************************************************************************/
/* Trigger */

void pref_chase_dmp_dcache_miss(Op* op) {
  if (!PREF_CHASE_DMP_ON || !chase_cores || op->off_path || op->uop->mem_type != MEM_LD)
    return;
  Chase_DMP_Core* core = &chase_cores[op->proc_id];
  Chase_PC_Entry* e = pc_lookup(core, op->inst->addr, FALSE);
  if (!e || !pc_is_head(e))
    return;
  Addr va = op->oracle_info.va;
  STAT_EVENT(op->proc_id, CHASE_DMP_TRIGGER);
  if (!shadow_get(core, va)) {
    STAT_EVENT(op->proc_id, CHASE_DMP_TRIGGER_NO_VALUE);  // pointer at va never seen dereferenced
    return;
  }
  Chase_Walker* free_slot = NULL;
  for (uns i = 0; i < PREF_CHASE_DMP_WALKERS; i++) {
    Chase_Walker* w = &core->walkers[i];
    if (w->valid && w->wait_addr == va) {
      STAT_EVENT(op->proc_id, CHASE_DMP_TRIGGER_DUP);
      return;
    }
    if (!w->valid && !free_slot)
      free_slot = w;
  }
  if (!free_slot) {
    STAT_EVENT(op->proc_id, CHASE_DMP_WALKERS_FULL);
    return;
  }
  free_slot->valid = TRUE;
  free_slot->wait_addr = va;
  free_slot->depth_left = PREF_CHASE_DMP_DEPTH;
  free_slot->step_start = cycle_count;
  STAT_EVENT(op->proc_id, CHASE_DMP_WALK_START);
}

/**************************************************************************************/
/* Walk: at most one hop per walker per cycle */

void pref_chase_dmp_update(uns proc_id) {
  if (!PREF_CHASE_DMP_ON || !chase_cores)
    return;
  Chase_DMP_Core* core = &chase_cores[proc_id];
  for (uns i = 0; i < PREF_CHASE_DMP_WALKERS; i++) {
    Chase_Walker* w = &core->walkers[i];
    if (!w->valid)
      continue;
    if (!line_present(proc_id, w->wait_addr)) {
      if (cycle_count - w->step_start > PREF_CHASE_DMP_TIMEOUT) {
        w->valid = FALSE;  // prefetch dropped or very slow: give up on this chain
        STAT_EVENT(proc_id, CHASE_DMP_WALK_TIMEOUT);
      }
      continue;
    }
    Addr next = shadow_get(core, w->wait_addr);
    if (!next || next == w->wait_addr) {
      w->valid = FALSE;
      STAT_EVENT(proc_id, CHASE_DMP_WALK_END_NO_VALUE);
      continue;
    }
    if (w->depth_left == 0) {
      w->valid = FALSE;
      STAT_EVENT(proc_id, CHASE_DMP_WALK_END_DEPTH);
      continue;
    }
    if (line_present(proc_id, next)) {
      STAT_EVENT(proc_id, CHASE_DMP_HOP_PRESENT);
    } else if (pref_addto_umlc_req_queue(proc_id, next >> LOG2(DCACHE_LINE_SIZE), chase_prefetcher_id)) {
      STAT_EVENT(proc_id, CHASE_DMP_HOP_ISSUED);
    } else {
      STAT_EVENT(proc_id, CHASE_DMP_HOP_QUEUE_FULL);
    }
    w->wait_addr = next;
    w->depth_left--;
    w->step_start = cycle_count;
  }
}
