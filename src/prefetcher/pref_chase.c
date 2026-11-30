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
  /* temporal (--pref_chase_temporal_on) */
  Flag t_last_valid;
  Addr t_last;     // this PC's previous miss / prefetch-hit line
  Flag t_tail_valid;
  Addr t_tail;     // last chain line prefetched for this PC
} Chase_PC_Entry;

/* Temporal correlation table entry: (chase PC, line) -> the next line that PC missed on. */
typedef struct {
  Flag valid;
  uns8 conf;       // 1-bit hysteresis on the successor
  uns16 pc_tag;    // hashed PC
  Addr line;
  Addr succ;
  Counter lru;
} Chase_T_Entry;

typedef struct {
  Reg_Origin reg_origin[NUM_REG_IDS];
  Chase_PC_Entry* pc_table;
  Chase_T_Entry* t_table;  // PREF_CHASE_TEMPORAL_ENTRIES, PREF_CHASE_TEMPORAL_ASSOC-way
  Counter t_clock;
} Chase_Core;

/**************************************************************************************/
/* Globals */

static Chase_Core* chase_cores = NULL;
static uns8 chase_prefetcher_id = 0;

#define PC_COUNTER_MAX 1024
#define PC_MIN_LOADS 16
#define CONF_MAX 3
#define LINES_PER_PAGE_LOG2 6  // 4KB pages of 64B lines
#define T_MAX_DEPTH 32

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

static inline uns16 t_pc_tag(Addr pc) {
  return (uns16)((pc ^ (pc >> 16) ^ (pc >> 32)) & 0xffff);
}

static inline Chase_T_Entry* t_set(Chase_Core* core, uns16 tag, Addr line) {
  uns sets = PREF_CHASE_TEMPORAL_ENTRIES / PREF_CHASE_TEMPORAL_ASSOC;
  uns64 h = (uns64)line * 0x9E3779B97F4A7C15ULL ^ ((uns64)tag << 7);
  return &core->t_table[(uns)((h >> 20) % sets) * PREF_CHASE_TEMPORAL_ASSOC];
}

static Chase_T_Entry* t_find(Chase_Core* core, uns16 tag, Addr line) {
  Chase_T_Entry* set = t_set(core, tag, line);
  for (uns w = 0; w < PREF_CHASE_TEMPORAL_ASSOC; w++)
    if (set[w].valid && set[w].pc_tag == tag && set[w].line == line) {
      set[w].lru = ++core->t_clock;
      return &set[w];
    }
  return NULL;
}

static Chase_T_Entry* t_alloc(uns proc_id, Chase_Core* core, uns16 tag, Addr line) {
  Chase_T_Entry* set = t_set(core, tag, line);
  Chase_T_Entry* victim = &set[0];
  for (uns w = 0; w < PREF_CHASE_TEMPORAL_ASSOC; w++) {
    if (!set[w].valid) {
      victim = &set[w];
      break;
    }
    if (set[w].lru < victim->lru)
      victim = &set[w];
  }
  if (victim->valid)
    STAT_EVENT(proc_id, CHASE_T_EVICT);
  memset(victim, 0, sizeof(*victim));
  victim->valid = TRUE;
  victim->pc_tag = tag;
  victim->line = line;
  victim->lru = ++core->t_clock;
  return victim;
}

/* The successor is stored as a signed offset from the entry's own line in
   --pref_chase_temporal_offset_bits bits (0 = a full line address). Records how many
   bits each training pair needs, and whether it fits. */
static Flag t_offset_fits(uns proc_id, Addr from, Addr to) {
  int64 d = (int64)to - (int64)from;
  uns64 mag = d < 0 ? (uns64)(-(d + 1)) : (uns64)d;  // signed width = bit length of mag + 1
  uns need = 1;
  while (mag) {
    need++;
    mag >>= 1;
  }
  STAT_EVENT(proc_id, need <= 8    ? CHASE_T_OFFSET_LE8
                      : need <= 12 ? CHASE_T_OFFSET_LE12
                      : need <= 16 ? CHASE_T_OFFSET_LE16
                      : need <= 20 ? CHASE_T_OFFSET_LE20
                      : need <= 24 ? CHASE_T_OFFSET_LE24
                      : need <= 32 ? CHASE_T_OFFSET_LE32
                                   : CHASE_T_OFFSET_GT32);
  if (PREF_CHASE_TEMPORAL_OFFSET_BITS == 0 || need <= PREF_CHASE_TEMPORAL_OFFSET_BITS)
    return TRUE;
  STAT_EVENT(proc_id, CHASE_T_OFFSET_OVERFLOW);
  return FALSE;
}

/* Send one prefetch to the dcache or MLC. Returns FALSE when the queue is full. */
static Flag issue_line(uns proc_id, Addr target, Flag to_dcache, uns stat_present, uns stat_issued,
                       uns stat_full) {
  if (to_dcache ? line_in_dcache(proc_id, target) : line_present(proc_id, target)) {
    STAT_EVENT(proc_id, stat_present);
    return TRUE;
  }
  if (to_dcache ? pref_addto_dl0req_queue(proc_id, target, chase_prefetcher_id)
                : pref_addto_umlc_req_queue(proc_id, target, chase_prefetcher_id)) {
    STAT_EVENT(proc_id, stat_issued);
    return TRUE;
  }
  STAT_EVENT(proc_id, stat_full);
  return FALSE;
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
  ASSERTM(0, !PREF_CHASE_TEMPORAL_ON || (PREF_CHASE_TEMPORAL_ASSOC > 0 && PREF_CHASE_TEMPORAL_ENTRIES % PREF_CHASE_TEMPORAL_ASSOC == 0 &&
                                         PREF_CHASE_TEMPORAL_DEPTH > 0 && PREF_CHASE_TEMPORAL_DEPTH <= T_MAX_DEPTH),
          "pref_chase_temporal: entries must be a multiple of assoc, depth in 1..32\n");
  ASSERTM(0, PREF_CHASE_TEMPORAL_OFFSET_BITS == 0 || (PREF_CHASE_TEMPORAL_OFFSET_BITS >= 2 && PREF_CHASE_TEMPORAL_OFFSET_BITS <= 63),
          "--pref_chase_temporal_offset_bits must be 0 (full address) or 2..63\n");
  ASSERTM(0, !PREF_CHASE_TEMPORAL_ON || !PREF_CHASE_TEMPORAL_DCACHE || PREF_DL0_FILL_DCACHE,
          "--pref_chase_temporal_dcache needs --pref_dl0_fill_dcache 1\n");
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
    if (PREF_CHASE_TEMPORAL_ON) {
      chase_cores[i].t_table = (Chase_T_Entry*)calloc(PREF_CHASE_TEMPORAL_ENTRIES, sizeof(Chase_T_Entry));
      ASSERTM(0, chase_cores[i].t_table, "pref_chase temporal table allocation failed\n");
    }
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
/* Stride path: returns TRUE when this PC has a confident stride (it then owns the trigger). */

static Flag stride_trigger(uns proc_id, Chase_PC_Entry* e, Addr line) {
  STAT_EVENT(proc_id, CHASE_TRIGGER);
  if (e->conf < PREF_CHASE_CONF_THRESH || e->delta == 0) {
    STAT_EVENT(proc_id, CHASE_TRIGGER_NO_STRIDE);
    return FALSE;
  }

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
    if (!issue_line(proc_id, target, to_dcache, CHASE_PF_PRESENT, to_dcache ? CHASE_PF_ISSUED_DCACHE : CHASE_PF_ISSUED,
                    CHASE_PF_QUEUE_FULL))
      break;
    e->frontier = target;
    e->frontier_valid = TRUE;
  }
  return TRUE;
}

/**************************************************************************************/
/* Temporal path: learn (PC, line) -> next line for this PC, then replay the chain. */

static void temporal_event(uns proc_id, Chase_PC_Entry* e, Addr pc, Addr line, Flag may_issue) {
  if (e->t_last_valid && e->t_last == line)
    return;  // same-line repeat
  Chase_Core* core = &chase_cores[proc_id];
  uns16 tag = t_pc_tag(pc);
  STAT_EVENT(proc_id, CHASE_T_EVENT);

  /* Train the previous line's successor, and score what the table had predicted. */
  if (e->t_last_valid) {
    Flag fits = t_offset_fits(proc_id, e->t_last, line);
    Chase_T_Entry* p = t_find(core, tag, e->t_last);
    if (!p) {
      STAT_EVENT(proc_id, CHASE_T_PRED_NONE);
      if (fits) {  // an out-of-range successor cannot be stored, so do not spend an entry on it
        p = t_alloc(proc_id, core, tag, e->t_last);
        p->succ = line;
      }
    } else if (p->succ == line) {
      STAT_EVENT(proc_id, CHASE_T_PRED_CORRECT);
      p->conf = 1;
    } else {
      STAT_EVENT(proc_id, CHASE_T_PRED_WRONG);
      if (p->conf)
        p->conf = 0;
      else if (fits)
        p->succ = line;
    }
  }
  e->t_last = line;
  e->t_last_valid = TRUE;
  if (!may_issue || !PREF_CHASE_TEMPORAL_ISSUE)
    return;

  /* Walk the recorded chain from this line. */
  Addr chain[T_MAX_DEPTH];
  uns n = 0;
  Addr cur = line;
  while (n < PREF_CHASE_TEMPORAL_DEPTH) {
    Chase_T_Entry* t = t_find(core, tag, cur);
    if (!t || t->succ == line)
      break;
    cur = t->succ;
    chain[n++] = cur;
  }
  if (n == 0) {
    STAT_EVENT(proc_id, CHASE_T_TRIGGER_NO_CHAIN);
    return;
  }
  STAT_EVENT(proc_id, CHASE_T_TRIGGER);

  /* Lines up to the last one already sent were issued by an earlier step of this walk. */
  uns start = 0;
  if (e->t_tail_valid)
    for (uns i = 0; i < n; i++)
      if (chain[i] == e->t_tail) {
        start = i + 1;
        break;
      }
  for (uns i = start; i < n; i++)
    if (!issue_line(proc_id, chain[i], PREF_CHASE_TEMPORAL_DCACHE, CHASE_T_PF_PRESENT, CHASE_T_PF_ISSUED,
                    CHASE_T_PF_QUEUE_FULL))
      break;
  e->t_tail = chain[n - 1];
  e->t_tail_valid = TRUE;
}

/**************************************************************************************/
/* Triggers: a chase PC's dcache miss, or its first hit on a prefetched line (a miss the
   prefetcher removed -- the chain must keep training and advancing through those). */

static void chase_event(Op* op, Flag pref_hit) {
  if (!PREF_CHASE_ON || !chase_cores || op->off_path || op->uop->mem_type != MEM_LD)
    return;
  uns proc_id = op->proc_id;
  Chase_PC_Entry* e = pc_lookup(&chase_cores[proc_id], op->inst->addr, FALSE);
  if (!e || !pc_is_chase(e))
    return;
  Addr line = op->oracle_info.va >> LOG2(DCACHE_LINE_SIZE);
  Flag stride_owned = FALSE;
  if (!pref_hit && PREF_CHASE_STRIDE_ON)
    stride_owned = stride_trigger(proc_id, e, line);
  if (PREF_CHASE_TEMPORAL_ON)
    temporal_event(proc_id, e, op->inst->addr, line, !stride_owned);
}

void pref_chase_dcache_miss(Op* op) {
  chase_event(op, FALSE);
}

void pref_chase_dcache_pref_hit(Op* op) {
  chase_event(op, TRUE);
}
