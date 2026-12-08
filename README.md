# Parallel Matrix Multiplication

A compact Java project for implementing and studying dense matrix multiplication in sequential and parallel forms. It provides a shared matrix model, a sequential reference implementation, a row-parallel Fork/Join implementation, a correctness suite, and a repeatable benchmark runner.

The project is intended to make the algorithm and the effects of parallel task size and worker count easy to inspect. It uses only the Java standard library.

## Goals and scope

- Compute the product of compatible dense matrices of `double` values.
- Compare a straightforward sequential algorithm with a task-parallel implementation.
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

## Technical choices

| Choice | Reason and consequence |
| --- | --- |
| `double` values and dense `double[][]` storage | Represents general floating-point matrices using familiar Java arrays. The row-based layout makes row partitioning direct and gives the innermost loop contiguous access within a row. |
| A shared `MatrixMultiplier` interface | Lets the correctness suite and benchmark treat sequential and parallel strategies uniformly, while keeping each algorithm independently replaceable. |
| Sequential implementation as reference | Provides a simple baseline for both checking parallel results and calculating speedup. |
| Parallelize rows, not individual cells | Gives each task substantial work and gives each worker exclusive ownership of output rows. It avoids locks or atomic updates in the compute loop. |
| Configurable row threshold and parallelism | Lets users examine the balance between task overhead and available workers. Defaults are a 64-row threshold and the number of available processors. |
| Deterministic random inputs | `Matrix.random` accepts a seed, so generated inputs can be reproduced across runs and shared between benchmark modes. |
| Warmups, repeated measurements, median and mean | Warmups reduce first-use effects; repeated samples and two summaries provide more context than a single timing. The median is used for the reported speedup. |

The parallel multiplier currently creates and shuts down a `ForkJoinPool` for each call to `multiply`. This keeps ownership simple and makes each invocation self-contained. It also means benchmark timings include pool construction and shutdown; results therefore describe this API as implemented, not just the inner multiplication kernel. Reusing a pool could be explored if the goal changes to long-lived service throughput.

## Project layout

```text
Matrix.java                     Matrix storage, construction, validation, and access
MatrixMultiplier.java           Common multiplication interface
SequentialMatrixMultiplier.java Sequential baseline
ParallelMatrixMultiplier.java   Row-partitioned Fork/Join implementation
CorrectnessTestSuite.java       Standalone correctness and edge-case checks
BenchmarkRunner.java            Timing sweep and CSV output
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

Run the correctness suite:

```sh
java CorrectnessTestSuite
```

The suite checks invalid inputs, a known product, identity and zero matrices, row and column vectors, non-square odd dimensions, and equivalence across deterministic random inputs, thresholds, and worker counts. It compares floating-point values with an absolute tolerance of `1e-9`. A nonzero exit status indicates at least one failed check.

Run the benchmark:

```sh
java BenchmarkRunner
```

The runner sweeps square sizes `128`, `256`, `512`, and `1024`; row thresholds `16`, `64`, and `256`; and worker counts selected from `1`, `2`, `4`, `8`, and the number of available processors (duplicates and unavailable counts are removed). Each configuration gets three warmup calls and seven measured calls. It prints median and mean elapsed milliseconds and the speedup computed as:

```text
sequential median time / parallel median time
```

Results are written to `benchmark_results.csv` in the current working directory. The CSV includes the matrix size, mode, threshold, thread count, median, mean, and speedup. Sequential rows use threshold `0` and thread count `1` as labels.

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