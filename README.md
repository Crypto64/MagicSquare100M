# Diophantine Dreadnought: 3x3 Semi-Magic Squares of Squares (S ≤ 10⁸)

This repository contains the CUDA-accelerated Python search engine and the complete empirical dataset for the exhaustive mapping of 3x3 semi-magic squares of squares up to a target sum of 100,000,000. 

## 📖 Overview

Constructing a 3x3 magic square composed entirely of distinct perfect squares is a classical unsolved problem in Diophantine algebra. While a perfect 8/8 matrix remains undiscovered, 7/8 "near-misses" (semi-magic squares) exist deep in integer space.

Traditional brute-force searches for these matrices face an exponential $\mathcal{O}(N^3)$ computational bottleneck. This project implements a deterministic linear algebra bypass (The **Diophantine Pivot**) to dynamically force the third row of the matrix ($g = S - a - d$), reducing the search complexity to $\mathcal{O}(N^2)$. 

Utilizing this bypass alongside strict bitwise modulo filtering, this engine successfully executed a contiguous sweep of the first 100 Million integers on a single consumer-grade mobile GPU (NVIDIA RTX 3080 Ti Mobile).

## 🚀 Key Discoveries

Analysis of the resulting 100M dataset yielded 436 valid geometric configurations, which filter down to **14 mathematically pristine Master Primitives**. This dataset establishes two major structural behaviors:

1. **The Asymptotic Density Law:** The distribution of 7/8 primitives follows a predictable parabolic scaling curve ($N \approx 0.04475\sqrt{S}$), providing empirical evidence that these structures are infinite.
2. **The "Exotic" Irrational Family:** The isolation of a distinct cluster of primitives (beginning at $S = 46,010,409$) that share an interlocking pool of integer elements to successfully balance on *irrational* target constants ($\sqrt{S} \notin \mathbb{Z}$), breaking traditional geometric assumptions.

## 🗄️ Repository Structure

* `dreadnought_engine.py` - The main Python/CUDA script containing the $\mathcal{O}(N^2)$ search algorithm and FP64 hardware allocations.
* `public_classified_anomalies.csv` - The master dataset containing all 436 discovered 7/8 matrices, categorized by their Greatest Common Divisor (GCD) into `ORIGINAL` primitives and `SCALED_COPY` geometric projections.
* `Paper_Preprint.pdf` - (Optional) The formal manuscript detailing the historical context, methodology, and structural analysis of the dataset.

## ⚙️ Hardware & Software Requirements

Because target sums reaching $10^8$ result in massive internal square values, **this engine is strictly locked to 64-bit double-precision (`float64`)**. Running this code on `float32` will result in severe truncation errors and missed anomalies. 

**Dependencies:**
* Python 3.8+
* `numpy`
* `numba` (with CUDA toolkit installed and properly configured)
* An NVIDIA GPU with adequate FP64 compute capability.

## 🛠️ Usage

To run the search engine, clone the repository and execute the Python script:

```bash
git clone [https://github.com/Crypto64/MagicSquare100M.git](https://github.com/YourUsernamCrypto64/MagicSquare100M.git)
cd MagicSquare100M
python dreadnought_engine.py