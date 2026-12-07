import java.util.List;
import java.util.Random;

public class CorrectnessTestSuite {
    private static final double EPSILON = 1e-9;

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        SequentialMatrixMultiplier sequential = new SequentialMatrixMultiplier();

        List<MatrixMultiplier> multipliers = List.of(
            sequential,
            new ParallelMatrixMultiplier(1, 2),
            new ParallelMatrixMultiplier(2, 4),
            new ParallelMatrixMultiplier(7, 4),
            new ParallelMatrixMultiplier(64, 4),
            new ParallelMatrixMultiplier(10_000, 4)
        );

        testInvalidInputs(sequential, multipliers.get(1));
        testKnownSmallProduct(multipliers);
        testIdentityAndZeroMatrices(multipliers);
        testRowAndColumnVectors(multipliers);
        testNonSquareAndOddDimensions(sequential, multipliers);
        testRandomEquivalenceAcrossSeedsAndThreads(sequential);

        System.out.println();
        System.out.println("Test summary: " + passed + " passed, " + failed + " failed.");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testInvalidInputs(MatrixMultiplier seq, MatrixMultiplier par) {
        Matrix valid = Matrix.identity(2);
        Matrix wrongCols = new Matrix(2, 3);

        expectThrows("Null left matrix (sequential)", NullPointerException.class,
            () -> seq.multiply(null, valid));
        expectThrows("Null right matrix (parallel)", NullPointerException.class,
            () -> par.multiply(valid, null));
        expectThrows("Incompatible dimensions 2x2 * 3x2 (sequential)", IllegalArgumentException.class,
            () -> seq.multiply(wrongCols, valid));
        expectThrows("Incompatible dimensions 2x2 * 3x2 (parallel)", IllegalArgumentException.class,
            () -> par.multiply(wrongCols, valid));
        expectThrows("Zero rows in constructor", IllegalArgumentException.class,
            () -> new Matrix(0, 3));
        expectThrows("Negative cols in constructor", IllegalArgumentException.class,
            () -> new Matrix(3, -1));
        expectThrows("Jagged/non-rectangular 2D array", IllegalArgumentException.class,
            () -> new Matrix(new double[][] { {1.0, 2.0}, {3.0} }));
        expectThrows("Non-positive threshold in ParallelMatrixMultiplier", IllegalArgumentException.class,
            () -> new ParallelMatrixMultiplier(0, 2));
        expectThrows("Non-positive parallelism in ParallelMatrixMultiplier", IllegalArgumentException.class,
            () -> new ParallelMatrixMultiplier(16, 0));
    }

    private static void testKnownSmallProduct(List<MatrixMultiplier> multipliers) {
        // [1, 2, 3] * [7,  8]  = [58,  64]
        // [4, 5, 6]   [9, 10]    [139, 154]
        //             [11, 12]
        Matrix a = new Matrix(new double[][] {
            {1.0, 2.0, 3.0},
            {4.0, 5.0, 6.0}
        });
        Matrix b = new Matrix(new double[][] {
            {7.0, 8.0},
            {9.0, 10.0},
            {11.0, 12.0}
        });
        Matrix expected = new Matrix(new double[][] {
            {58.0, 64.0},
            {139.0, 154.0}
        });

        for (MatrixMultiplier m : multipliers) {
            Matrix actual = m.multiply(a, b);
            assertMatricesEqual("Known 2x3 * 3x2 product [" + m.name() + "]", expected, actual);
        }
    }

    private static void testIdentityAndZeroMatrices(List<MatrixMultiplier> multipliers) {
        Matrix a = Matrix.random(19, 13, -5.0, 5.0, 101L);
        Matrix leftIdentity = Matrix.identity(19);
        Matrix rightIdentity = Matrix.identity(13);
        Matrix zeroRight = Matrix.zeros(13, 7);
        Matrix expectedZero = Matrix.zeros(19, 7);

        for (MatrixMultiplier m : multipliers) {
            assertMatricesEqual("I * A == A [" + m.name() + "]", a, m.multiply(leftIdentity, a));
            assertMatricesEqual("A * I == A [" + m.name() + "]", a, m.multiply(a, rightIdentity));
            assertMatricesEqual("A * Zero == Zero [" + m.name() + "]", expectedZero, m.multiply(a, zeroRight));
        }
    }

    private static void testRowAndColumnVectors(List<MatrixMultiplier> multipliers) {
        // (1 x 4) * (4 x 1) -> (1 x 1) dot product
        Matrix rowVec = new Matrix(new double[][] { {2.0, -3.0, 4.0, 5.0} });
        Matrix colVec = new Matrix(new double[][] { {1.0}, {2.0}, {-1.0}, {0.5} });
        // 2*1 + (-3)*2 + 4*(-1) + 5*0.5 = 2 - 6 - 4 + 2.5 = -5.5
        Matrix expectedDot = new Matrix(new double[][] { {-5.5} });

        // (4 x 1) * (1 x 3) -> (4 x 3) outer product
        Matrix leftCol = new Matrix(new double[][] { {1.0}, {2.0}, {3.0}, {4.0} });
        Matrix rightRow = new Matrix(new double[][] { {10.0, 20.0, 30.0} });
        Matrix expectedOuter = new Matrix(new double[][] {
            {10.0, 20.0, 30.0},
            {20.0, 40.0, 60.0},
            {30.0, 60.0, 90.0},
            {40.0, 80.0, 120.0}
        });

        for (MatrixMultiplier m : multipliers) {
            assertMatricesEqual("1x4 * 4x1 dot product [" + m.name() + "]", expectedDot, m.multiply(rowVec, colVec));
            assertMatricesEqual("4x1 * 1x3 outer product [" + m.name() + "]", expectedOuter, m.multiply(leftCol, rightRow));
        }
    }

    private static void testNonSquareAndOddDimensions(
        MatrixMultiplier sequential,
        List<MatrixMultiplier> multipliers
    ) {
        Matrix a = Matrix.random(17, 23, -10.0, 10.0, 202L);
        Matrix b = Matrix.random(23, 19, -10.0, 10.0, 303L);
        Matrix baseline = sequential.multiply(a, b);

        for (MatrixMultiplier m : multipliers) {
            Matrix actual = m.multiply(a, b);
            assertMatricesEqual("17x23 * 23x19 non-square [" + m.name() + "]", baseline, actual);
        }
    }

    private static void testRandomEquivalenceAcrossSeedsAndThreads(MatrixMultiplier sequential) {
        int[] thresholds = {1, 3, 16, 64};
        int[] threadCounts = {1, 2, 4, 8};
        Random rng = new Random(999L);

        for (long seed = 1L; seed <= 5L; seed++) {
            int m = 1 + rng.nextInt(95);
            int n = 1 + rng.nextInt(95);
            int p = 1 + rng.nextInt(95);

            Matrix a = Matrix.random(m, n, -100.0, 100.0, seed * 11L);
            Matrix b = Matrix.random(n, p, -100.0, 100.0, seed * 29L);
            Matrix expected = sequential.multiply(a, b);

            for (int threshold : thresholds) {
                for (int threads : threadCounts) {
                    ParallelMatrixMultiplier parallel = new ParallelMatrixMultiplier(threshold, threads);
                    Matrix actual = parallel.multiply(a, b);
                    assertMatricesEqual(
                        "Random " + m + "x" + n + " * " + n + "x" + p + " [" + parallel.name() + "]",
                        expected,
                        actual
                    );
                }
            }
        }
    }

    private static void assertMatricesEqual(String label, Matrix expected, Matrix actual) {
        if (expected.getRows() != actual.getRows() || expected.getCols() != actual.getCols()) {
            recordFailure(label + " -> dimension mismatch: expected "
                + expected.getRows() + "x" + expected.getCols()
                + ", got " + actual.getRows() + "x" + actual.getCols());
            return;
        }

        double[][] expData = expected.rawData();
        double[][] actData = actual.rawData();
        for (int r = 0; r < expected.getRows(); r++) {
            for (int c = 0; c < expected.getCols(); c++) {
                double diff = Math.abs(expData[r][c] - actData[r][c]);
                if (Double.isNaN(diff) || diff > EPSILON) {
                    recordFailure(label + " -> mismatch at (" + r + ", " + c + "): expected="
                        + expData[r][c] + ", actual=" + actData[r][c] + ", diff=" + diff);
                    return;
                }
            }
        }
        recordPass(label);
    }

    private static void expectThrows(
        String label,
        Class<? extends Throwable> expectedType,
        Runnable action
    ) {
        try {
            action.run();
            recordFailure(label + " -> expected " + expectedType.getSimpleName() + " but no exception was thrown");
        } catch (Throwable t) {
            if (expectedType.isInstance(t)) {
                recordPass(label);
            } else {
                recordFailure(label + " -> expected " + expectedType.getSimpleName()
                    + " but threw " + t.getClass().getSimpleName() + ": " + t.getMessage());
            }
        }
    }

    private static void recordPass(String label) {
        passed++;
        System.out.println("[PASS] " + label);
    }

    private static void recordFailure(String message) {
        failed++;
        System.err.println("[FAIL] " + message);
    }
}