"""
Diophantine Dreadnought Engine: 3x3 Semi-Magic Squares of Squares
Author: Brett MELVOLD
Date: 2026

Description:
This CUDA-accelerated Python engine maps the integer space for 7/8 primitive 
semi-magic squares of squares. It reduces traditional O(N^3) brute-force 
combinatorics to O(N^2) using a deterministic linear algebra bypass (The Diophantine Pivot), 
where the 3rd row is forced dynamically (g = S - a - d). 

Hardware Note: 
Designed for execution on consumer GPUs (e.g., NVIDIA RTX 3080 Ti Mobile). 
Relies strictly on float64 (Double-Precision) to prevent truncation errors 
at high target sums.
"""

import time
import numpy as np
from numba import cuda
import math
import csv
import os

# =====================================================================
# 1. FAST MATH FILTERS (Quadratic Residue Bounding)
# =====================================================================
@cuda.jit(device=True)
def passes_modulo_filters(n):
    """Eliminates non-squares to save FP64 execution cycles."""
    m16 = n & 15
    if m16 > 9 or (m16 != 0 and m16 != 1 and m16 != 4 and m16 != 9):
        return False
    m9 = n % 9
    if m9 == 2 or m9 == 3 or m9 == 5 or m9 == 6 or m9 == 8:
        return False
    return True

@cuda.jit(device=True)
def is_perfect_square(n):
    """Hardware-level double-precision square root verification."""
    root = int(math.sqrt(n) + 0.5)
    return root * root == n

# =====================================================================
# 2. ALGEBRAIC SCORING ENGINE (The Diophantine Pivot)
# =====================================================================
@cuda.jit(device=True)
def are_disjoint(a, b, c, d, e, f, g, h, i):
    """Ensures all 9 elements of the matrix are distinct."""
    if a==d or a==e or a==f or a==g or a==h or a==i: return False
    if b==d or b==e or b==f or b==g or b==h or b==i: return False
    if c==d or c==e or c==f or c==g or c==h or c==i: return False
    if d==g or d==h or d==i: return False
    if e==g or e==h or e==i: return False
    if f==g or f==h or f==i: return False
    return True

@cuda.jit(device=True)
def check_forced_row3_and_score(S, a, b, c, d, e, f, results_array, counter):
    """
    Forces the third row algebraically (g = S - a - d) to bypass O(N^3) loops.
    Evaluates matrix symmetry and logs anomalies.
    """
    g = S - a - d
    h = S - b - e
    i_val = S - c - f
    
    # Check bounds and identicals
    if g <= 0 or h <= 0 or i_val <= 0: return
    if g == h or g == i_val or h == i_val: return
    if not are_disjoint(a,b,c, d,e,f, g,h,i_val): return
    
    # Verify the algebraically forced 3rd row contains only perfect squares
    if not is_perfect_square(g): return
    if not is_perfect_square(h): return
    if not is_perfect_square(i_val): return
    
    # Base score is 6 (3 columns + 3 rows)
    score = 6
    if a + e + i_val == S: score += 1
    if c + e + g == S: score += 1
    
    # Log 7/8 or 8/8 matrices
    if score >= 7:
        idx = cuda.atomic.add(counter, 0, 1)
        if idx < len(results_array):
            results_array[idx, 0] = S
            results_array[idx, 1] = score
            results_array[idx, 2] = a
            results_array[idx, 3] = b
            results_array[idx, 4] = c
            results_array[idx, 5] = d
            results_array[idx, 6] = e
            results_array[idx, 7] = f
            results_array[idx, 8] = g
            results_array[idx, 9] = h
            results_array[idx, 10] = i_val

# =====================================================================
# 3. STAGE 1 KERNEL: VRAM HARVESTER 
# =====================================================================
@cuda.jit
def generate_triplets_kernel(start_S, num_items, pool, counts, max_triplets):
    """Populates VRAM with valid combinatorial triplets representing matrix rows."""
    idx_x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    idx_S = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    
    if idx_S < num_items:
        S = start_S + idx_S
        x = idx_x + 1  
        
        limit_x = int(math.sqrt(S / 3.0) + 1.0)
        
        if x <= limit_x:
            x2 = x * x
            if x2 >= S: return 
            
            limit_y = int(math.sqrt((S - x2) / 2.0) + 1.0)
            
            for y in range(x + 1, limit_y + 1):
                y2 = y * y
                z2 = S - x2 - y2
                
                if z2 > y2 and passes_modulo_filters(z2) and is_perfect_square(z2):
                    slot = cuda.atomic.add(counts, idx_S, 1)
                    if slot < max_triplets:
                        pool[idx_S, slot, 0] = x2
                        pool[idx_S, slot, 1] = y2
                        pool[idx_S, slot, 2] = z2

# =====================================================================
# 4. STAGE 2 KERNEL: VRAM SCORER (Omni-Directional)
# =====================================================================
@cuda.jit
def score_triplets_kernel(start_S, num_items, pool, counts, results_array, counter):
    """Cross-references the VRAM pool to evaluate valid matrix geometries."""
    idx_j = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    idx_S = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    
    if idx_S < num_items:
        S = start_S + idx_S
        t_count = counts[idx_S]
        
        if t_count >= 3 and idx_j < t_count:
            a, b, c = pool[idx_S, idx_j, 0], pool[idx_S, idx_j, 1], pool[idx_S, idx_j, 2]
            
            for k in range(t_count):
                if k == idx_j: continue
                d, e, f = pool[idx_S, k, 0], pool[idx_S, k, 1], pool[idx_S, k, 2]
                
                if a==d or a==e or a==f or b==d or b==e or b==f or c==d or c==e or c==f:
                    continue
                    
                # Omni-directional geometry sweep
                check_forced_row3_and_score(S, a,b,c, d,e,f, results_array, counter)
                check_forced_row3_and_score(S, a,b,c, d,f,e, results_array, counter)
                check_forced_row3_and_score(S, a,b,c, e,d,f, results_array, counter)
                check_forced_row3_and_score(S, a,b,c, e,f,d, results_array, counter)
                check_forced_row3_and_score(S, a,b,c, f,d,e, results_array, counter)
                check_forced_row3_and_score(S, a,b,c, f,e,d, results_array, counter)

@cuda.jit
def warmup_kernel():
    pass

# =====================================================================
# 5. SINGLE-GPU ORCHESTRATOR & DATA EXPORT
# =====================================================================
def run_single_gpu_search(start_target, max_target, chunk_size, csv_filename):
    cuda.select_device(0)
    print(f"🚀 INITIATING DREADNOUGHT ENGINE | Target Bounds: {start_target:,} -> {max_target:,}")
    
    warmup_kernel[1, 1]()
    cuda.synchronize()

    # VRAM Allocations
    max_triplets_per_sum = 2000
    device_pool = cuda.device_array((chunk_size, max_triplets_per_sum, 3), dtype=np.int64)
    device_counts = cuda.device_array(chunk_size, dtype=np.int32)
    host_results = np.zeros((10000, 11), dtype=np.int64) 
    host_counter = np.zeros(1, dtype=np.int32)
    host_counts_zero = np.zeros(chunk_size, dtype=np.int32)
    
    device_results = cuda.to_device(host_results)
    device_counter = cuda.to_device(host_counter) 
    
    global_limit_x = int(math.sqrt(max_target / 3.0)) + 100

    # Ensure CSV exists with Headers
    if not os.path.isfile(csv_filename):
        with open(csv_filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Classification", "Primitive_Core_Sum", "Scale_Factor_GCD", 
                             "Sum", "Score", "R1_C1", "R1_C2", "R1_C3", 
                             "R2_C1", "R2_C2", "R2_C3", "R3_C1", "R3_C2", "R3_C3"])

    try:
        with open(csv_filename, mode='a', newline='', buffering=1024*1024) as f_out:
            writer = csv.writer(f_out)
            
            for start_S in range(start_target, max_target, chunk_size):
                end_S = min(start_S + chunk_size, max_target)
                actual_chunk = end_S - start_S
                chunk_start = time.time()
                
                # Reset VRAM arrays for new chunk
                host_counter[0] = 0
                device_counter.copy_to_device(host_counter)
                device_counts.copy_to_device(host_counts_zero)
                
                # Stage 1: Harvester Execution
                threads_1d = (32, 8)
                blocks_1d_x = math.ceil(global_limit_x / threads_1d[0]) 
                blocks_1d_y = math.ceil(actual_chunk / threads_1d[1]) 
                blocks_1d = (blocks_1d_x, blocks_1d_y)
                
                generate_triplets_kernel[blocks_1d, threads_1d](
                    start_S, actual_chunk, device_pool, device_counts, max_triplets_per_sum
                )
                cuda.synchronize()
                
                # Stage 2: Scorer Execution
                threads_2d = (32, 8)
                blocks_2d_x = math.ceil(max_triplets_per_sum / threads_2d[0])
                blocks_2d_y = math.ceil(actual_chunk / threads_2d[1])
                blocks_2d = (blocks_2d_x, blocks_2d_y)
                
                score_triplets_kernel[blocks_2d, threads_2d](
                    start_S, actual_chunk, device_pool, device_counts, device_results, device_counter
                )
                cuda.synchronize()
                
                # Retrieve and Process Data
                device_counter.copy_to_host(host_counter)
                found = host_counter[0]
                
                if found > 0:
                    device_results.copy_to_host(host_results)
                    valid_hits = host_results[:min(found, len(host_results))].tolist()
                    
                    dirty = False
                    for row in valid_hits:
                        S, score, a, b, c, d, e, f, g, h, i_val = row
                        roots = [int(math.isqrt(abs(x))) for x in [a, b, c, d, e, f, g, h, i_val]]
                        
                        current_gcd = roots[0]
                        for r in roots[1:]:
                            current_gcd = math.gcd(current_gcd, r)
                            if current_gcd == 1: break
                            
                        prim_sum = S // (current_gcd * current_gcd)
                        classification = "ORIGINAL" if current_gcd == 1 else "SCALED_COPY"
                        
                        writer.writerow([classification, prim_sum, current_gcd, S, score, a, b, c, d, e, f, g, h, i_val])
                        dirty = True 
                        
                        if current_gcd == 1:
                            print(f"\n💎 NOVEL PRIMITIVE DISCOVERED! (Sum: {S:,}) 💎")
                    
                    if dirty:
                        f_out.flush()
                        os.fsync(f_out.fileno()) 

                chunk_time = time.time() - chunk_start
                chunk_rate = actual_chunk / chunk_time if chunk_time > 0 else 0
                print(f"Processing Sum: {end_S:>10,} | Rate: {chunk_rate:>7,.0f}/s")

    except KeyboardInterrupt:
        print("\n⚠️ Process manually interrupted by user.")
    finally:
        cuda.close()
        print("🏁 Engine Shutdown Complete.")

# =====================================================================
# USER CONFIGURATION
# =====================================================================
if __name__ == '__main__':
    # Define your search boundaries and output file here
    TARGET_SUM_START = 10_000         
    TARGET_SUM_END   = 100_000_000     
    VRAM_CHUNK_SIZE  = 10_000         
    OUTPUT_FILE      = "public_classified_anomalies.csv"

    run_single_gpu_search(
        start_target=TARGET_SUM_START, 
        max_target=TARGET_SUM_END, 
        chunk_size=VRAM_CHUNK_SIZE, 
        csv_filename=OUTPUT_FILE
    )