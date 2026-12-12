# Parallel Matrix Multiplication

A compact Java project for implementing and studying dense matrix multiplication. It provides sequential, row-parallel, and tiled-parallel implementations, a correctness suite, and an interactive benchmark dashboard.

## Goals and scope

- Compute the product of compatible dense matrices of `double` values.
- Compare a straightforward sequential algorithm with a task-parallel implementation.
- Compare row-parallel and tiled parallel implementations.
- Preserve one multiplication interface so both implementations can be exercised by the same checks and benchmark code.
- Cover rectangular and small matrices as well as the common square-matrix case.
- Provide deterministic generated inputs and machine-readable timing output.

## How multiplication works

For matrices `A` with shape `m × n` and `B` with shape `n × p`, the result `C` has shape `m × p`, with each entry defined as:

```text
C[i][j] = sum over k in [0, n) of A[i][k] * B[k][j]
```

Both implementations use the loop order `i, k, j`. For each `A[i][k]`, the implementation updates every element in the corresponding output row using row `k` of `B`. This keeps the innermost traversal over contiguous Java array elements and avoids repeatedly retrieving the same `A[i][k]` value. The asymptotic work is `O(mnp)` and the output requires `O(mp)` storage.

### Sequential implementation

`SequentialMatrixMultiplier` is the reference and baseline implementation. It processes output rows in order and performs the full inner product for each row. It has no thread coordination overhead, which makes it a useful comparison for small inputs and a baseline for the parallel version.

### Parallel implementation

`ParallelMatrixMultiplier` divides the output by contiguous row ranges. A `RecursiveAction` recursively splits a range in half until its row count is at most the configured threshold. Each leaf computes its assigned rows with the same `i, k, j` loop as the sequential version.

This partition is race-free: each task writes to distinct rows of the result matrix, while both inputs are read-only during multiplication. It also works for rectangular matrices because partitioning depends only on output rows; the inner and output dimensions remain independent of the split.

The implementation uses `ForkJoinPool` because recursive divide-and-conquer tasks fit its work-stealing model. It forks one half, computes the other half in the current worker, then joins the forked half. This limits unnecessary task scheduling while allowing idle workers to help with queued tasks.

### Why tiling can improve performance

`TiledMatrixMultiplier` keeps the same row-range Fork/Join strategy, so it retains parallel work distribution and race-free ownership of output rows. Within each task, it processes the row (`i`), inner (`k`), and output-column (`j`) loops in blocks of `tileSize` rather than sweeping each whole dimension at once.

These blocks can improve cache locality. A small section of the output rows and corresponding sections of the input rows are reused while they are more likely to remain in the CPU cache. In particular, a block of `B` rows is revisited across nearby output rows before the computation moves far through the matrices. This can reduce cache misses and waiting on memory, which matters because matrix multiplication performs a large amount of data access relative to its arithmetic.

Tiling does not reduce the `O(mnp)` arithmetic work, and it is not guaranteed to be faster for every input. Small matrices may not benefit enough to offset loop and task overhead; very small or very large tiles can also reduce locality or parallel efficiency. The best tile size depends on matrix dimensions, processor cache, and worker count, so benchmark results should guide tuning. Timings here also include ForkJoinPool creation and shutdown for each multiplication call.

## Technical choices

| Choice | Reason and consequence |
| --- | --- |
| `double` values and dense `double[][]` storage | Represents general floating-point matrices using familiar Java arrays. The row-based layout makes row partitioning direct and gives the innermost loop contiguous access within a row. |
| A shared `MatrixMultiplier` interface | Lets the correctness suite and benchmark treat sequential and parallel strategies uniformly, while keeping each algorithm independently replaceable. |
| Sequential implementation as reference | Provides a simple baseline for both checking parallel results and calculating speedup. |
| Parallelize rows, not individual cells | Gives each task substantial work and gives each worker exclusive ownership of output rows. It avoids locks or atomic updates in the compute loop. |
| Configurable row threshold, tile size, and parallelism | Lets users examine the balance between task overhead, cache locality, and available workers. |
| Deterministic random inputs | `Matrix.random` accepts a seed, so generated inputs can be reproduced across runs and shared between benchmark modes. |
| Warmups, repeated measurements, median and mean | Warmups reduce first-use effects; repeated samples and two summaries provide more context than a single timing. The median is used for the reported speedup. |

Both parallel multipliers create and shut down a `ForkJoinPool` for each call to `multiply`. This keeps ownership simple and makes each invocation self-contained. Benchmark timings include pool construction and shutdown, so results describe these APIs as implemented, not just the inner multiplication kernels.

## Project layout

```text
Matrix.java                     Matrix storage, construction, validation, and access
MatrixMultiplier.java           Common multiplication interface
SequentialMatrixMultiplier.java Sequential baseline
ParallelMatrixMultiplier.java   Row-partitioned Fork/Join implementation
TiledMatrixMultiplier.java      Tiled row-parallel Fork/Join implementation
InteractiveBenchmarkCLI.java    Interactive correctness and benchmark dashboard
README.md                       Project documentation
```

All classes are in the default package, so compile and run commands are issued from the project directory.

## Requirements

- JDK 16 or later. The source uses a Java record in the benchmark runner.
- No third-party libraries or build system are required.

Check the installed runtime with:

```sh
java -version
javac -version
```

## Compile and run

Compile all sources:

```sh
javac *.java
```

Run the interactive dashboard:

```sh
java InteractiveBenchmarkCLI
```

The menu lets you configure square matrix sizes, row thresholds, tile size, thread counts, and warm-up and measured run counts. Defaults are sizes `128, 256, 512`, thresholds `16, 64`, tile size `32`, two warm-ups, five measured runs, and thread counts chosen from `1, 2, 4, 8` and the available processor count (values above the available processor count are omitted).

Choose **Run correctness & equivalence check** to compare the parallel and tiled multipliers against the sequential implementation on non-square products, identity matrices, and zero matrices.

Choose **Run benchmark + Speedup table + ASCII chart** to print a timing table and ASCII speedup chart for sequential, parallel, and tiled modes. The speedup is sequential median time divided by the candidate's median time.

**Quick Full Demo** runs the correctness check and benchmark, then writes `cli_benchmark_results.csv` in the current working directory.

**Export last benchmark results to CSV** saves the most recent benchmark output to a filename you choose (default `cli_benchmark_results.csv`).
The CSV columns are `size`, `mode`, `threshold`, `tile_size`, `threads`, `median_ms`, `mean_ms`, and `speedup_vs_seq`. Sequential rows use zero for threshold and tile size, and one thread.
The benchmark compares square matrices; its dimensions and run counts depend on the current settings.

## Using the API

```java
Matrix a = Matrix.random(200, 300, -1.0, 1.0, 42L);
Matrix b = Matrix.random(300, 120, -1.0, 1.0, 43L);

MatrixMultiplier multiplier = new ParallelMatrixMultiplier(64, 4);
Matrix product = multiplier.multiply(a, b); // 200 × 120
```

The parallel multiplier constructors are:

```java
new ParallelMatrixMultiplier();            // threshold 64, available processors
new ParallelMatrixMultiplier(rowThreshold);
new ParallelMatrixMultiplier(rowThreshold, parallelism);
```

Both constructor parameters must be positive. Multiplication requires `a.getCols() == b.getRows()`; invalid dimensions raise `IllegalArgumentException`.

The tiled multiplier uses the following constructors:

```java
new TiledMatrixMultiplier();                   // tile 32, threshold 64, available processors
new TiledMatrixMultiplier(tileSize, threshold, parallelism);
```

All three parameters must be positive. It uses row ranges for parallel task splitting and tiles the row, inner, and output-column loops.
