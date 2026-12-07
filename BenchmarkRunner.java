import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

public class BenchmarkRunner {
    private static final int WARMUP_RUNS = 3;
    private static final int MEASURED_RUNS = 7;
    private static final String CSV_FILE_NAME = "benchmark_results.csv";

    public static void main(String[] args) {
        int[] sizes = {128, 256, 512, 1024};
        int[] thresholds = {16, 64, 256};

        int maxProcs = Math.max(1, Runtime.getRuntime().availableProcessors());
        int[] threadCounts = buildThreadCounts(maxProcs);

        SequentialMatrixMultiplier sequential = new SequentialMatrixMultiplier();

        System.out.println("Available processors: " + maxProcs);
        System.out.println("Warm-up runs: " + WARMUP_RUNS + ", Measured runs: " + MEASURED_RUNS);
        System.out.println();

        StringBuilder csv = new StringBuilder();
        csv.append("size,mode,threshold,threads,median_ms,mean_ms,speedup_vs_seq\n");

        printHeader();

        for (int size : sizes) {
            Matrix a = Matrix.random(size, size, -10.0, 10.0, 1000L + size);
            Matrix b = Matrix.random(size, size, -10.0, 10.0, 2000L + size);

            BenchmarkStats seqStats = measure(sequential, a, b);
            double seqMedianMs = seqStats.medianMs;

            printRow(size, "SEQUENTIAL", 0, 1, seqStats, 1.0);
            appendCsvRow(csv, size, "SEQUENTIAL", 0, 1, seqStats, 1.0);

            for (int threshold : thresholds) {
                for (int threads : threadCounts) {
                    ParallelMatrixMultiplier parallel = new ParallelMatrixMultiplier(threshold, threads);
                    BenchmarkStats parStats = measure(parallel, a, b);
                    double speedup = seqMedianMs / parStats.medianMs;

                    printRow(size, "PARALLEL", threshold, threads, parStats, speedup);
                    appendCsvRow(csv, size, "PARALLEL", threshold, threads, parStats, speedup);
                }
            }

            System.out.println("---------------------------------------------------------------------------------");
        }

        writeCsv(Path.of(CSV_FILE_NAME), csv.toString());
    }

    private static BenchmarkStats measure(MatrixMultiplier multiplier, Matrix a, Matrix b) {
        for (int w = 0; w < WARMUP_RUNS; w++) {
            Matrix ignored = multiplier.multiply(a, b);
            consumeResult(ignored);
        }

        double[] durationsMs = new double[MEASURED_RUNS];
        for (int r = 0; r < MEASURED_RUNS; r++) {
            long startNs = System.nanoTime();
            Matrix result = multiplier.multiply(a, b);
            long elapsedNs = System.nanoTime() - startNs;
            consumeResult(result);
            durationsMs[r] = elapsedNs / 1_000_000.0;
        }

        double sum = 0.0;
        for (double ms : durationsMs) {
            sum += ms;
        }
        double meanMs = sum / MEASURED_RUNS;

        double[] sorted = Arrays.copyOf(durationsMs, durationsMs.length);
        Arrays.sort(sorted);
        double medianMs = sorted[sorted.length / 2];

        return new BenchmarkStats(medianMs, meanMs);
    }

    private static void consumeResult(Matrix m) {
        // Light sink to prevent dead-code elimination while keeping overhead negligible
        if (m.getRows() < 0) {
            System.out.println(m.get(0, 0));
        }
    }

    private static int[] buildThreadCounts(int maxProcs) {
        List<Integer> candidates = List.of(1, 2, 4, 8, maxProcs);
        return candidates.stream()
            .filter(t -> t >= 1 && t <= maxProcs)
            .distinct()
            .sorted()
            .mapToInt(Integer::intValue)
            .toArray();
    }

    private static void printHeader() {
        System.out.printf(
            "%-6s | %-10s | %-9s | %-7s | %-11s | %-11s | %-8s%n",
            "Size", "Mode", "Threshold", "Threads", "Median (ms)", "Mean (ms)", "Speedup"
        );
        System.out.println("---------------------------------------------------------------------------------");
    }

    private static void printRow(
        int size,
        String mode,
        int threshold,
        int threads,
        BenchmarkStats stats,
        double speedup
    ) {
        String threshLabel = (threshold == 0) ? "-" : String.valueOf(threshold);
        System.out.printf(
            "%-6d | %-10s | %-9s | %-7d | %11.3f | %11.3f | %7.2fx%n",
            size, mode, threshLabel, threads, stats.medianMs, stats.meanMs, speedup
        );
    }

    private static void appendCsvRow(
        StringBuilder csv,
        int size,
        String mode,
        int threshold,
        int threads,
        BenchmarkStats stats,
        double speedup
    ) {
        csv.append(size).append(',')
            .append(mode).append(',')
            .append(threshold).append(',')
            .append(threads).append(',')
            .append(String.format(java.util.Locale.US, "%.4f", stats.medianMs)).append(',')
            .append(String.format(java.util.Locale.US, "%.4f", stats.meanMs)).append(',')
            .append(String.format(java.util.Locale.US, "%.4f", speedup)).append('\n');
    }

    private static void writeCsv(Path target, String content) {
        try (BufferedWriter writer = Files.newBufferedWriter(target, StandardCharsets.UTF_8)) {
            writer.write(content);
            System.out.println("Saved CSV results to: " + target.toAbsolutePath());
        } catch (IOException e) {
            System.err.println("Warning: could not write CSV file: " + e.getMessage());
        }
    }

    private record BenchmarkStats(double medianMs, double meanMs) {
    }
}