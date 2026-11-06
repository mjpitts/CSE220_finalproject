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
 * File         : miss_pc_profile.c
 * Author       : Litz Lab
 * Date         : 11/2026
 * Description  : Per-PC on-path demand-load miss profile for the dcache and the MLC.
 *
 *   Counts are raw misses: they include timeliness events, i.e. misses that merge into
 *   a request already in flight for the line (an earlier miss or a late prefetch).
 *   Misses come from the prefetcher framework (pref_dl0_miss / pref_umlc_miss); the
 *   callers there pass off-path and request type so only on-path dcache load misses
 *   and on-path MRT_DFETCH MLC misses are kept. MLC requests that merge into one in
 *   flight below the MLC (MEM_REQ_MERGED_L1_DESCENT) skip pref_umlc_miss, so memory.c
 *   reports those directly. dcache misses are counted per load op and match
 *   DCACHE_MISS_LD_ONPATH; MLC misses once per request, keyed by the request's loadPC
 *   (the oldest load that asked for the line), and match MLC_MISS_ONPATH_DFETCH.
 *
 *   Per level and PC: misses, MPKI (instructions retired since the warmup reset), the
 *   most common line delta between consecutive misses of that PC (exact over the first
 *   MISS_PC_DELTA_SLOTS distinct deltas, the rest count as "other"), and an estimate of
 *   unique lines missed (linear counting over a MISS_PC_LINE_SKETCH_BITS bitmap).
 *   These give one pattern label: stream, stride, small_ws, irregular or low_sample.
 *
 *   Per PC, from retire: the x86 mnemonic with the load uop's source registers and size,
 *   and the fraction of retired loads whose address register was produced by a load
 *   still in the machine at map time (pointer chasing).
 ***************************************************************************************/

#include "miss_pc_profile.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "globals/assert.h"
#include "globals/global_defs.h"
#include "globals/global_vars.h"
#include "globals/utils.h"

#include "core.param.h"
#include "general.param.h"
#include "memory/memory.param.h"

#include "isa/isa.h"
#include "libs/hash_lib.h"
#include "op.h"

/**************************************************************************************/
/* Defines */

#define MISS_PC_DELTA_SLOTS 8
#define MISS_PC_LINE_SKETCH_BITS 4096
#define MISS_PC_INST_STR_LEN 64

typedef enum Miss_PC_Level_enum {
  MISS_PC_DCACHE,
  MISS_PC_MLC,
  NUM_MISS_PC_LEVELS,
} Miss_PC_Level;

static const char* const miss_pc_level_names[NUM_MISS_PC_LEVELS] = {"dcache", "mlc"};

/**************************************************************************************/
/* Types */

typedef struct Miss_Pattern_struct {
  Counter misses;
  Addr last_line;
  int64 deltas[MISS_PC_DELTA_SLOTS];
  Counter delta_counts[MISS_PC_DELTA_SLOTS];
  uns num_deltas;
  Counter other_deltas;
  uns64* line_sketch;  // allocated on first miss
  uns sketch_bits_set;
} Miss_Pattern;

typedef struct Miss_PC_Stats_struct {
  Addr pc;
  Miss_Pattern level[NUM_MISS_PC_LEVELS];
  char* inst_str;  // set at the first retire after the PC's first miss
  Counter retired_loads;
  Counter ptr_chase_loads;
} Miss_PC_Stats;

/**************************************************************************************/
/* Global Variables */

static Hash_Table* miss_pc_tables = NULL;
static Counter (*miss_totals)[NUM_MISS_PC_LEVELS] = NULL;
static Counter* inst_count_base = NULL;

static void init_miss_pc_profile(void) {
  if (miss_pc_tables)
    return;
  miss_pc_tables = (Hash_Table*)calloc(NUM_CORES, sizeof(Hash_Table));
  miss_totals = calloc(NUM_CORES, sizeof(*miss_totals));
  inst_count_base = (Counter*)calloc(NUM_CORES, sizeof(Counter));
  for (uns ii = 0; ii < NUM_CORES; ii++)
    init_hash_table(&miss_pc_tables[ii], "miss_pc_profile", MISS_PC_PROFILE_BUCKETS, sizeof(Miss_PC_Stats));
}

static uns64 line_hash(Addr line) {
  uns64 x = line + 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

static void miss_pattern_update(Miss_Pattern* p, Addr line) {
  if (p->misses) {
    int64 delta = (int64)(line - p->last_line);
    uns ii;
    for (ii = 0; ii < p->num_deltas; ii++) {
      if (p->deltas[ii] == delta)
        break;
    }
    if (ii < p->num_deltas) {
      p->delta_counts[ii]++;
    } else if (p->num_deltas < MISS_PC_DELTA_SLOTS) {
      p->deltas[p->num_deltas] = delta;
      p->delta_counts[p->num_deltas++] = 1;
    } else {
      p->other_deltas++;
    }
  }
  p->last_line = line;
  p->misses++;

  if (!p->line_sketch)
    p->line_sketch = (uns64*)calloc(MISS_PC_LINE_SKETCH_BITS / 64, sizeof(uns64));
  uns bit = line_hash(line) % MISS_PC_LINE_SKETCH_BITS;
  uns64 mask = 1ULL << (bit % 64);
  if (!(p->line_sketch[bit / 64] & mask)) {
    p->line_sketch[bit / 64] |= mask;
    p->sketch_bits_set++;
  }
}

static void miss_pc_record(uns8 proc_id, Miss_PC_Level level, Addr line, Addr pc) {
  init_miss_pc_profile();
  Flag new_entry;
  Miss_PC_Stats* s = (Miss_PC_Stats*)hash_table_access_create(&miss_pc_tables[proc_id], pc, &new_entry);
  if (new_entry) {
    memset(s, 0, sizeof(*s));
    s->pc = pc;
  }
  miss_pattern_update(&s->level[level], line);
  miss_totals[proc_id][level]++;
}

/**************************************************************************************/
/* miss_pc_profile_dcache_miss: on-path load missed in the dcache (from pref_dl0_miss) */

void miss_pc_profile_dcache_miss(uns8 proc_id, Addr line_addr, Addr pc) {
  if (!MISS_PC_PROFILE)
    return;
  miss_pc_record(proc_id, MISS_PC_DCACHE, line_addr / DCACHE_LINE_SIZE, pc);
}

/**************************************************************************************/
/* miss_pc_profile_mlc_miss: on-path demand load request missed in the MLC (from pref_umlc_miss) */

void miss_pc_profile_mlc_miss(uns8 proc_id, Addr line_addr, Addr pc) {
  if (!MISS_PC_PROFILE || !pc)
    return;
  miss_pc_record(proc_id, MISS_PC_MLC, line_addr / MLC_LINE_SIZE, pc);
}

/**************************************************************************************/
/* miss_pc_profile_retire_load: instruction string and pointer chasing for PCs that missed */

void miss_pc_profile_retire_load(Op* op) {
  if (!MISS_PC_PROFILE || !miss_pc_tables)
    return;
  Miss_PC_Stats* s = (Miss_PC_Stats*)hash_table_access(&miss_pc_tables[op->proc_id], op->inst->addr);
  if (!s)
    return;
  s->retired_loads++;
  s->ptr_chase_loads += op->addr_from_load;
  if (!s->inst_str) {
    char buf[MISS_PC_INST_STR_LEN];
    int len = snprintf(buf, sizeof(buf), "%s [", op->inst->name);
    for (uns ii = 0; ii < op->uop->num_src_regs && len < (int)sizeof(buf); ii++)
      len += snprintf(buf + len, sizeof(buf) - len, "%s%s", ii ? " " : "", disasm_reg(op->uop->srcs[ii].id));
    if (len < (int)sizeof(buf))
      snprintf(buf + len, sizeof(buf) - len, "] %uB", op->uop->mem_size);
    s->inst_str = strdup(buf);
  }
}

/**************************************************************************************/
/* miss_pc_profile_reset: drop everything accumulated during warmup */

static void miss_pc_stats_free(void* data, void* arg) {
  UNUSED(arg);
  Miss_PC_Stats* s = (Miss_PC_Stats*)data;
  for (uns ii = 0; ii < NUM_MISS_PC_LEVELS; ii++)
    free(s->level[ii].line_sketch);
  free(s->inst_str);
}

void miss_pc_profile_reset(void) {
  if (!MISS_PC_PROFILE)
    return;
  init_miss_pc_profile();
  for (uns ii = 0; ii < NUM_CORES; ii++) {
    hash_table_scan(&miss_pc_tables[ii], miss_pc_stats_free, NULL);
    hash_table_clear(&miss_pc_tables[ii]);
    for (uns jj = 0; jj < NUM_MISS_PC_LEVELS; jj++)
      miss_totals[ii][jj] = 0;
    inst_count_base[ii] = inst_count[ii];
  }
}

/**************************************************************************************/
/* miss_pc_profile_dump: write <OUTPUT_DIR>/miss_pc.<proc_id>.csv, most dcache misses first */

static int miss_pc_stats_cmp(const void* a, const void* b) {
  const Miss_PC_Stats* sa = *(Miss_PC_Stats* const*)a;
  const Miss_PC_Stats* sb = *(Miss_PC_Stats* const*)b;
  for (uns ii = 0; ii < NUM_MISS_PC_LEVELS; ii++) {
    if (sa->level[ii].misses != sb->level[ii].misses)
      return sa->level[ii].misses < sb->level[ii].misses ? 1 : -1;
  }
  return sa->pc < sb->pc ? -1 : (sa->pc > sb->pc);
}

static const char* miss_pattern_label(const Miss_Pattern* p, int64* top_delta, double* top_frac, double* unique) {
  Counter num_deltas = p->misses ? p->misses - 1 : 0;
  uns top = 0;
  for (uns ii = 1; ii < p->num_deltas; ii++) {
    if (p->delta_counts[ii] > p->delta_counts[top])
      top = ii;
  }
  *top_delta = p->num_deltas ? p->deltas[top] : 0;
  *top_frac = num_deltas ? (double)p->delta_counts[top] / num_deltas : 0.0;

  uns zeros = MISS_PC_LINE_SKETCH_BITS - p->sketch_bits_set;
  *unique = zeros ? MISS_PC_LINE_SKETCH_BITS * log((double)MISS_PC_LINE_SKETCH_BITS / zeros) : -1.0;

  if (p->misses < MISS_PC_PROFILE_MIN_MISSES)
    return "low_sample";
  if (p->num_deltas && *top_frac * 100.0 >= MISS_PC_PROFILE_DOM_DELTA_PCT) {
    if (*top_delta == 1 || *top_delta == -1)
      return "stream";
    if (*top_delta != 0)
      return "stride";
  }
  if (*unique >= 0 && *unique <= MISS_PC_PROFILE_SMALL_WS_LINES && p->misses >= 10 * *unique)
    return "small_ws";
  return "irregular";
}

void miss_pc_profile_dump(uns8 proc_id) {
  if (!MISS_PC_PROFILE)
    return;
  init_miss_pc_profile();

  char name[MAX_STR_LENGTH + 1];
  snprintf(name, MAX_STR_LENGTH, "%s/miss_pc.%u.csv", OUTPUT_DIR, proc_id);
  FILE* fp = fopen(name, "w");
  ASSERTM(proc_id, fp, "Could not open %s\n", name);

  Hash_Table* table = &miss_pc_tables[proc_id];
  uns num_pcs = (uns)table->count;
  Miss_PC_Stats** entries = (Miss_PC_Stats**)hash_table_flatten(table, NULL);
  if (num_pcs)
    qsort(entries, num_pcs, sizeof(Miss_PC_Stats*), miss_pc_stats_cmp);

  Counter insts = inst_count[proc_id] - inst_count_base[proc_id];
  uns limit = MISS_PC_PROFILE_TOP_N ? MIN2(MISS_PC_PROFILE_TOP_N, num_pcs) : num_pcs;

  fprintf(fp, "pc,inst");
  for (uns ll = 0; ll < NUM_MISS_PC_LEVELS; ll++) {
    const char* l = miss_pc_level_names[ll];
    fprintf(fp, ",%s_miss,%s_frac,%s_mpki,%s_pattern,%s_top_delta,%s_top_delta_frac,%s_unique_lines", l, l, l, l, l,
            l, l);
  }
  fprintf(fp, ",ptr_chase_frac\n");

  for (uns ii = 0; ii < limit; ii++) {
    Miss_PC_Stats* s = entries[ii];
    fprintf(fp, "0x%llx,%s", (unsigned long long)s->pc, s->inst_str ? s->inst_str : "");
    for (uns ll = 0; ll < NUM_MISS_PC_LEVELS; ll++) {
      Miss_Pattern* p = &s->level[ll];
      Counter total = miss_totals[proc_id][ll];
      int64 top_delta;
      double top_frac, unique;
      const char* label = miss_pattern_label(p, &top_delta, &top_frac, &unique);
      fprintf(fp, ",%llu,%.6f,%.6f", (unsigned long long)p->misses, total ? (double)p->misses / total : 0.0,
              insts ? (double)p->misses * 1000.0 / insts : 0.0);
      if (!p->misses) {
        fprintf(fp, ",,,,");
        continue;
      }
      fprintf(fp, ",%s", label);
      if (p->num_deltas)
        fprintf(fp, ",%lld,%.6f", (long long)top_delta, top_frac);
      else
        fprintf(fp, ",,");
      if (unique >= 0)
        fprintf(fp, ",%.0f", unique);
      else
        fprintf(fp, ",sat");
    }
    if (s->retired_loads)
      fprintf(fp, ",%.6f\n", (double)s->ptr_chase_loads / s->retired_loads);
    else
      fprintf(fp, ",\n");
  }
  fprintf(fp, "# dcache_miss_total=%llu mlc_miss_total=%llu instructions=%llu unique_pcs=%u\n",
          (unsigned long long)miss_totals[proc_id][MISS_PC_DCACHE],
          (unsigned long long)miss_totals[proc_id][MISS_PC_MLC], (unsigned long long)insts, num_pcs);

  free(entries);
  fclose(fp);
}
