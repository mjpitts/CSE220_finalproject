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
 * Description  : Per-PC miss counts in the dcache and the MLC, as seen by the
 *                prefetcher framework (counted in pref_dl0_miss / pref_umlc_miss, so
 *                it needs --pref_framework_on 1). This is the prefetchers' training
 *                stream, not just on-path loads: with pref_update_on_wrongpath (default
 *                on) wrong-path dcache misses are included, and MLC misses include
 *                store misses and wrong-path requests. MLC misses are counted once per
 *                request, keyed by the request's loadPC (the oldest load that asked
 *                for the line).
 ***************************************************************************************/

#include "miss_pc_profile.h"

#include <stdio.h>
#include <stdlib.h>

#include "globals/assert.h"
#include "globals/global_defs.h"
#include "globals/global_vars.h"
#include "globals/utils.h"

#include "core.param.h"
#include "general.param.h"

#include "libs/hash_lib.h"

/**************************************************************************************/
/* Types */

typedef struct Miss_PC_Stats_struct {
  Addr pc;
  Counter dcache_miss;
  Counter mlc_miss;
} Miss_PC_Stats;

/**************************************************************************************/
/* Global Variables */

static Hash_Table* miss_pc_tables = NULL;
static Counter* dcache_miss_totals = NULL;
static Counter* mlc_miss_totals = NULL;

static void init_miss_pc_profile(void) {
  if (miss_pc_tables)
    return;
  miss_pc_tables = (Hash_Table*)calloc(NUM_CORES, sizeof(Hash_Table));
  dcache_miss_totals = (Counter*)calloc(NUM_CORES, sizeof(Counter));
  mlc_miss_totals = (Counter*)calloc(NUM_CORES, sizeof(Counter));
  for (uns ii = 0; ii < NUM_CORES; ii++)
    init_hash_table(&miss_pc_tables[ii], "miss_pc_profile", MISS_PC_PROFILE_BUCKETS, sizeof(Miss_PC_Stats));
}

static Miss_PC_Stats* miss_pc_stats_access(uns8 proc_id, Addr pc) {
  init_miss_pc_profile();
  Flag new_entry;
  Miss_PC_Stats* s = (Miss_PC_Stats*)hash_table_access_create(&miss_pc_tables[proc_id], pc, &new_entry);
  if (new_entry) {
    s->pc = pc;
    s->dcache_miss = 0;
    s->mlc_miss = 0;
  }
  return s;
}

static int miss_pc_stats_cmp(const void* a, const void* b) {
  const Miss_PC_Stats* sa = *(Miss_PC_Stats* const*)a;
  const Miss_PC_Stats* sb = *(Miss_PC_Stats* const*)b;
  if (sa->dcache_miss != sb->dcache_miss)
    return sa->dcache_miss < sb->dcache_miss ? 1 : -1;
  if (sa->mlc_miss != sb->mlc_miss)
    return sa->mlc_miss < sb->mlc_miss ? 1 : -1;
  return sa->pc < sb->pc ? -1 : (sa->pc > sb->pc);
}

/**************************************************************************************/
/* miss_pc_profile_dcache_miss: called from pref_dl0_miss */

void miss_pc_profile_dcache_miss(uns8 proc_id, Addr pc) {
  if (!MISS_PC_PROFILE)
    return;
  miss_pc_stats_access(proc_id, pc)->dcache_miss++;
  dcache_miss_totals[proc_id]++;
}

/**************************************************************************************/
/* miss_pc_profile_mlc_miss: called from pref_umlc_miss */

void miss_pc_profile_mlc_miss(uns8 proc_id, Addr pc) {
  if (!MISS_PC_PROFILE)
    return;
  miss_pc_stats_access(proc_id, pc)->mlc_miss++;
  mlc_miss_totals[proc_id]++;
}

/**************************************************************************************/
/* miss_pc_profile_reset: drop counts accumulated during warmup */

void miss_pc_profile_reset(void) {
  if (!miss_pc_tables)
    return;
  for (uns ii = 0; ii < NUM_CORES; ii++) {
    hash_table_clear(&miss_pc_tables[ii]);
    dcache_miss_totals[ii] = 0;
    mlc_miss_totals[ii] = 0;
  }
}

/**************************************************************************************/
/* miss_pc_profile_dump: write <OUTPUT_DIR>/miss_pc.<proc_id>.csv, most dcache misses first */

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

  Counter dc_total = dcache_miss_totals[proc_id];
  Counter mlc_total = mlc_miss_totals[proc_id];
  uns limit = MISS_PC_PROFILE_TOP_N ? MIN2(MISS_PC_PROFILE_TOP_N, num_pcs) : num_pcs;
  fprintf(fp, "pc,dcache_miss,dcache_frac,mlc_miss,mlc_frac\n");
  for (uns ii = 0; ii < limit; ii++) {
    Miss_PC_Stats* s = entries[ii];
    fprintf(fp, "0x%llx,%llu,%.6f,%llu,%.6f\n", (unsigned long long)s->pc, (unsigned long long)s->dcache_miss,
            dc_total ? (double)s->dcache_miss / dc_total : 0.0, (unsigned long long)s->mlc_miss,
            mlc_total ? (double)s->mlc_miss / mlc_total : 0.0);
  }
  fprintf(fp, "# dcache_miss_total=%llu mlc_miss_total=%llu unique_pcs=%u\n", (unsigned long long)dc_total,
          (unsigned long long)mlc_total, num_pcs);

  free(entries);
  fclose(fp);
}
