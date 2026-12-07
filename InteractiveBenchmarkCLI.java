import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Scanner;
import java.util.Set;

public class InteractiveBenchmarkCLI {
    private static final double EPSILON = 1e-9;

    private int[] sizes = {128, 256, 512};
    private int[] thresholds = {16, 64};
    private int[] threadCounts;
    private int tileSize = TiledMatrixMultiplier.DEFAULT_TILE_SIZE;
    private int warmupRuns = 2;
    private int measuredRuns = 5;
    private final long seedBase = 1000L;
    private String lastCsv = "";

    public InteractiveBenchmarkCLI() {
        int maxProcs = Math.max(1, Runtime.getRuntime().availableProcessors());
        this.threadCounts = defaultThreadCounts(maxProcs);
    }

    public static void main(String[] args) {
        new InteractiveBenchmarkCLI().run();
    }

    public void run() {
        Scanner scanner = new Scanner(System.in);
        boolean running = true;

        System.out.println("=================================================================");
        System.out.println("  Parallel Matrix Multiplication - Interactive CLI Dashboard");
        System.out.println("=================================================================");

        while (running) {
            printConfigSummary();
            printMenu();
            System.out.print("Select option: ");

            if (!scanner.hasNextLine()) {
                break;
            }
            String input = scanner.nextLine().trim();
            System.out.println();

            switch (input) {
                case "1" -> configureSizes(scanner);
                case "2" -> configureThresholdsAndTile(scanner);
                case "3" -> configureThreadsAndRuns(scanner);
                case "4" -> runCorrectnessCheck();
                case "5" -> runBenchmark(true);
                case "6" -> runQuickFullDemo();
                case "7" -> saveLastCsv(scanner);
                case "0", "q", "exit" -> running = false;
                default -> System.out.println("Invalid option. Please choose from the menu.");
            }
            System.out.println();
        }

        System.out.println("Exiting CLI Dashboard.");
    }

    private void printConfigSummary() {
        System.out.println("Current Config -> Sizes: " + Arrays.toString(sizes)
            + " | Thresholds: " + Arrays.toString(thresholds)
            + " | Tile: " + tileSize
            + " | Threads: " + Arrays.toString(threadCounts)
            + " | Warmup: " + warmupRuns
            + " | Measured: " + measuredRuns);
    }

    private void printMenu() {
        System.out.println("[1] Configure matrix sizes (e.g., 128, 256, 512)");
        System.out.println("[2] Configure row thresholds & tile size");
        System.out.println("[3] Configure thread counts & warm-up/measured runs");
        System.out.println("[4] Run correctness & equivalence check (Sequential vs Parallel vs Tiled)");
        System.out.println("[5] Run benchmark + Speedup table + ASCII chart");
        System.out.println("[6] Run Quick Full Demo (Correctness + Benchmark + CSV)");
        System.out.println("[7] Export last benchmark results to CSV");
        System.out.println("[0] Exit");
    }

    private void configureSizes(Scanner scanner) {
        int[] parsed = readPositiveIntList(scanner, "Enter comma-separated square sizes (e.g., 64, 128, 256, 512): ");
        if (parsed != null && parsed.length > 0) {
            this.sizes = parsed;
            System.out.println("Updated sizes to " + Arrays.toString(this.sizes));
        }
    }

    private void configureThresholdsAndTile(Scanner scanner) {
        int[] parsedThresholds = readPositiveIntList(scanner, "Enter comma-separated row thresholds (e.g., 16, 64, 128): ");
        if (parsedThresholds != null && parsedThresholds.length > 0) {
            this.thresholds = parsedThresholds;
        }
        int parsedTile = readPositiveInt(scanner, "Enter tile size (current " + tileSize + "): ", tileSize);
        this.tileSize = parsedTile;
        System.out.println("Updated thresholds=" + Arrays.toString(this.thresholds) + ", tileSize=" + this.tileSize);
    }

    private void configureThreadsAndRuns(Scanner scanner) {
        int maxProcs = Math.max(1, Runtime.getRuntime().availableProcessors());
        int[] parsedThreads = readPositiveIntList(
            scanner,
            "Enter comma-separated thread counts (1.." + maxProcs + ", e.g., 1, 2, 4): "
        );
        if (parsedThreads != null && parsedThreads.length > 0) {
            int[] clamped = Arrays.stream(parsedThreads)
                .map(t -> Math.min(t, maxProcs))
                .distinct()
                .sorted()
                .toArray();
            this.threadCounts = clamped;
        }
        this.warmupRuns = readNonNegativeInt(scanner, "Warm-up runs (current " + warmupRuns + "): ", warmupRuns);
        this.measuredRuns = readPositiveInt(scanner, "Measured runs (current " + measuredRuns + "): ", measuredRuns);
    }

    private void runCorrectnessCheck() {
        SequentialMatrixMultiplier seq = new SequentialMatrixMultiplier();
        int sampleThreads = threadCounts[threadCounts.length - 1];
        int sampleThreshold = thresholds[0];

        List<MatrixMultiplier> candidates = List.of(
            new ParallelMatrixMultiplier(sampleThreshold, sampleThreads),
            new TiledMatrixMultiplier(tileSize, sampleThreshold, sampleThreads)
        );

        int checksPassed = 0;
        int checksFailed = 0;

        Matrix a1 = Matrix.random(19, 29, -10.0, 10.0, seedBase + 1);
        Matrix b1 = Matrix.random(29, 17, -10.0, 10.0, seedBase + 2);
        Matrix expected1 = seq.multiply(a1, b1);

        Matrix idLeft = Matrix.identity(19);
        Matrix idRight = Matrix.identity(17);
        Matrix zeroRight = Matrix.zeros(29, 11);
        Matrix expectedZero = Matrix.zeros(19, 11);

        for (MatrixMultiplier m : candidates) {
            if (isMatrixClose(expected1, m.multiply(a1, b1))) {
                checksPassed++;
            } else {
                checksFailed++;
                System.err.println("FAIL non-square product for " + m.name());
            }

            if (isMatrixClose(a1, m.multiply(idLeft, a1)) && isMatrixClose(b1, m.multiply(b1, idRight))) {
                checksPassed++;
            } else {
                checksFailed++;
                System.err.println("FAIL identity check for " + m.name());
            }

            if (isMatrixClose(expectedZero, m.multiply(a1, zeroRight))) {
                checksPassed++;
            } else {
                checksFailed++;
                System.err.println("FAIL zero matrix check for " + m.name());
            }
        }

        System.out.println("Correctness check complete -> Passed: " + checksPassed + ", Failed: " + checksFailed);
    }

    private void runBenchmark(boolean printChart) {
        SequentialMatrixMultiplier sequential = new SequentialMatrixMultiplier();
        StringBuilder csv = new StringBuilder();
        csv.append("size,mode,threshold,tile_size,threads,median_ms,mean_ms,speedup_vs_seq\n");

        List<ChartEntry> chartEntries = new ArrayList<>();

        System.out.printf(
            "%-6s | %-10s | %-9s | %-5s | %-7s | %-11s | %-11s | %-8s%n",
            "Size", "Mode", "Threshold", "Tile", "Threads", "Median (ms)", "Mean (ms)", "Speedup"
        );
        System.out.println("-----------------------------------------------------------------------------------------");

        for (int size : sizes) {
            Matrix a = Matrix.random(size, size, -10.0, 10.0, seedBase + size);
            Matrix b = Matrix.random(size, size, -10.0, 10.0, seedBase + size * 3L);

            RunStats seqStats = measureMultiplier(sequential, a, b);
            printRow(size, "SEQUENTIAL", 0, 0, 1, seqStats, 1.0);
            appendCsv(csv, size, "SEQUENTIAL", 0, 0, 1, seqStats, 1.0);

            for (int threshold : thresholds) {
                for (int threads : threadCounts) {
                    ParallelMatrixMultiplier par = new ParallelMatrixMultiplier(threshold, threads);
                    RunStats parStats = measureMultiplier(par, a, b);
                    double parSpeedup = seqStats.medianMs / parStats.medianMs;
                    printRow(size, "PARALLEL", threshold, 0, threads, parStats, parSpeedup);
                    appendCsv(csv, size, "PARALLEL", threshold, 0, threads, parStats, parSpeedup);
                    chartEntries.add(new ChartEntry(
                        size + " PAR(th=" + threshold + ",t=" + threads + ")",
                        parSpeedup
                    ));

                    TiledMatrixMultiplier tiled = new TiledMatrixMultiplier(tileSize, threshold, threads);
                    RunStats tiledStats = measureMultiplier(tiled, a, b);
                    double tiledSpeedup = seqStats.medianMs / tiledStats.medianMs;
                    printRow(size, "TILED", threshold, tileSize, threads, tiledStats, tiledSpeedup);
                    appendCsv(csv, size, "TILED", threshold, tileSize, threads, tiledStats, tiledSpeedup);
                    chartEntries.add(new ChartEntry(
                        size + " TLD(tile=" + tileSize + ",t=" + threads + ")",
                        tiledSpeedup
                    ));
                }
            }
            System.out.println("-----------------------------------------------------------------------------------------");
        }

        lastCsv = csv.toString();

        if (printChart && !chartEntries.isEmpty()) {
            printSpeedupAsciiChart(chartEntries);
        }
    }

    private void runQuickFullDemo() {
        System.out.println("--- [1/3] Running Correctness Verification ---");
        runCorrectnessCheck();
        System.out.println();
        System.out.println("--- [2/3] Running Benchmark & Speedup Analysis ---");
        runBenchmark(true);
        System.out.println();
        System.out.println("--- [3/3] Exporting CSV to cli_benchmark_results.csv ---");
        writeCsvFile("cli_benchmark_results.csv", lastCsv);
    }

    private void saveLastCsv(Scanner scanner) {
        if (lastCsv == null || lastCsv.isEmpty()) {
            System.out.println("No benchmark results to export yet. Run option [5] or [6] first.");
            return;
        }
        System.out.print("Enter CSV filename (default: cli_benchmark_results.csv): ");
        String fileName = scanner.nextLine().trim();
        if (fileName.isEmpty()) {
            fileName = "cli_benchmark_results.csv";
        }
        writeCsvFile(fileName, lastCsv);
    }

    private void writeCsvFile(String fileName, String content) {
        Path path = Path.of(fileName);
        try (BufferedWriter writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            writer.write(content);
            System.out.println("Saved results to: " + path.toAbsolutePath());
        } catch (IOException e) {
            System.err.println("Failed to save CSV: " + e.getMessage());
        }
    }

    private RunStats measureMultiplier(MatrixMultiplier multiplier, Matrix a, Matrix b) {
        for (int w = 0; w < warmupRuns; w++) {
            Matrix warm = multiplier.multiply(a, b);
            sink(warm);
        }

        double[] timesMs = new double[measuredRuns];
        for (int r = 0; r < measuredRuns; r++) {
            long start = System.nanoTime();
            Matrix out = multiplier.multiply(a, b);
            long elapsed = System.nanoTime() - start;
            sink(out);
            timesMs[r] = elapsed / 1_000_000.0;
        }

        double sum = 0.0;
        for (double t : timesMs) {
            sum += t;
        }
        double mean = sum / measuredRuns;

        double[] sorted = Arrays.copyOf(timesMs, timesMs.length);
        Arrays.sort(sorted);
        double median = sorted[sorted.length / 2];

        return new RunStats(median, mean);
    }

    private void printSpeedupAsciiChart(List<ChartEntry> entries) {
        double maxSpeedup = 1.0;
        for (ChartEntry e : entries) {
            if (e.speedup > maxSpeedup) {
                maxSpeedup = e.speedup;
            }
        }

        int maxBarWidth = 36;
        System.out.println();
        System.out.println("Speedup Chart (relative to Sequential = 1.00x):");
        System.out.println("-----------------------------------------------------------------------------------------");
        for (ChartEntry e : entries) {
            int barLen = (int) Math.round((e.speedup / maxSpeedup) * maxBarWidth);
            barLen = Math.max(0, Math.min(maxBarWidth, barLen));
            String bar = "#".repeat(barLen);
            System.out.printf(Locale.US, "%-36s | %-36s %.2fx%n", e.label, bar, e.speedup);
        }
    }

    private void printRow(
        int size,
        String mode,
        int threshold,
        int tile,
        int threads,
        RunStats stats,
        double speedup
    ) {
        String thStr = (threshold == 0) ? "-" : String.valueOf(threshold);
        String tileStr = (tile == 0) ? "-" : String.valueOf(tile);
        System.out.printf(
            Locale.US,
            "%-6d | %-10s | %-9s | %-5s | %-7d | %11.3f | %11.3f | %7.2fx%n",
            size, mode, thStr, tileStr, threads, stats.medianMs, stats.meanMs, speedup
        );
    }

    private void appendCsv(
        StringBuilder csv,
        int size,
        String mode,
        int threshold,
        int tile,
        int threads,
        RunStats stats,
        double speedup
    ) {
        csv.append(size).append(',')
            .append(mode).append(',')
            .append(threshold).append(',')
            .append(tile).append(',')
            .append(threads).append(',')
            .append(String.format(Locale.US, "%.4f", stats.medianMs)).append(',')
            .append(String.format(Locale.US, "%.4f", stats.meanMs)).append(',')
            .append(String.format(Locale.US, "%.4f", speedup)).append('\n');
    }

    private boolean isMatrixClose(Matrix expected, Matrix actual) {
        if (expected.getRows() != actual.getRows() || expected.getCols() != actual.getCols()) {
            return false;
        }
        double[][] e = expected.rawData();
        double[][] a = actual.rawData();
        for (int r = 0; r < expected.getRows(); r++) {
            for (int c = 0; c < expected.getCols(); c++) {
                double diff = Math.abs(e[r][c] - a[r][c]);
                if (Double.isNaN(diff) || diff > EPSILON) {
                    return false;
                }
            }
        }
        return true;
    }

    private void sink(Matrix m) {
        if (m.getRows() < 0) {
            System.out.println(m.get(0, 0));
        }
    }

    private int[] defaultThreadCounts(int maxProcs) {
        Set<Integer> set = new LinkedHashSet<>();
        for (int t : new int[] {1, 2, 4, 8, maxProcs}) {
            if (t >= 1 && t <= maxProcs) {
                set.add(t);
            }
        }
        return set.stream().mapToInt(Integer::intValue).toArray();
    }

    private int[] readPositiveIntList(Scanner scanner, String prompt) {
        System.out.print(prompt);
        if (!scanner.hasNextLine()) {
            return null;
        }
        String line = scanner.nextLine().trim();
        if (line.isEmpty()) {
            return null;
        }
        String[] parts = line.split("[,\\s]+");
        List<Integer> values = new ArrayList<>();
        for (String part : parts) {
            if (part.isEmpty()) {
                continue;
            }
            try {
                int v = Integer.parseInt(part);
                if (v > 0) {
                    values.add(v);
                } else {
                    System.out.println("Ignoring non-positive value: " + v);
                }
            } catch (NumberFormatException e) {
                System.out.println("Ignoring invalid integer: " + part);
            }
        }
        if (values.isEmpty()) {
            System.out.println("No valid positive integers entered; keeping current setting.");
            return null;
        }
        return values.stream().mapToInt(Integer::intValue).toArray();
    }

    private int readPositiveInt(Scanner scanner, String prompt, int fallback) {
        System.out.print(prompt);
        if (!scanner.hasNextLine()) {
            return fallback;
        }
        String line = scanner.nextLine().trim();
        if (line.isEmpty()) {
            return fallback;
        }
        try {
            int val = Integer.parseInt(line);
            if (val > 0) {
                return val;
            }
            System.out.println("Must be > 0; keeping " + fallback);
            return fallback;
        } catch (NumberFormatException e) {
            System.out.println("Invalid number; keeping " + fallback);
            return fallback;
        }
    }

    private int readNonNegativeInt(Scanner scanner, String prompt, int fallback) {
        System.out.print(prompt);
        if (!scanner.hasNextLine()) {
            return fallback;
        }
        String line = scanner.nextLine().trim();
        if (line.isEmpty()) {
            return fallback;
        }
        try {
            int val = Integer.parseInt(line);
            if (val >= 0) {
                return val;
            }
            System.out.println("Must be >= 0; keeping " + fallback);
            return fallback;
        } catch (NumberFormatException e) {
            System.out.println("Invalid number; keeping " + fallback);
            return fallback;
        }
    }

    private record RunStats(double medianMs, double meanMs) {
    }

    private record ChartEntry(String label, double speedup) {
    }
}