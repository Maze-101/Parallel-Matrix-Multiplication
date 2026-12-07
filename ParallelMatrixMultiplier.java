import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.RecursiveAction;

public class ParallelMatrixMultiplier implements MatrixMultiplier {
    public static final int DEFAULT_THRESHOLD = 64;

    private final int rowThreshold;
    private final int parallelism;

    public ParallelMatrixMultiplier() {
        this(DEFAULT_THRESHOLD, Runtime.getRuntime().availableProcessors());
    }

    public ParallelMatrixMultiplier(int rowThreshold) {
        this(rowThreshold, Runtime.getRuntime().availableProcessors());
    }

    public ParallelMatrixMultiplier(int rowThreshold, int parallelism) {
        if (rowThreshold <= 0) {
            throw new IllegalArgumentException("rowThreshold must be positive, got " + rowThreshold);
        }
        if (parallelism <= 0) {
            throw new IllegalArgumentException("parallelism must be positive, got " + parallelism);
        }
        this.rowThreshold = rowThreshold;
        this.parallelism = parallelism;
    }

    @Override
    public Matrix multiply(Matrix a, Matrix b) {
        a.validateMultiplicationCompatibility(b);

        int m = a.getRows();
        int n = a.getCols(); // same as b.getRows()
        int p = b.getCols();

        Matrix result = new Matrix(m, p);

        ForkJoinPool pool = new ForkJoinPool(parallelism);
        try {
            pool.invoke(new MultiplyTask(
                a.rawData(),
                b.rawData(),
                result.rawData(),
                0,
                m,
                n,
                p,
                rowThreshold
            ));
        } finally {
            pool.shutdown();
        }

        return result;
    }

    public int getRowThreshold() {
        return rowThreshold;
    }

    public int getParallelism() {
        return parallelism;
    }

    @Override
    public String name() {
        return "ParallelMatrixMultiplier(threshold=" + rowThreshold + ", threads=" + parallelism + ")";
    }

    private static final class MultiplyTask extends RecursiveAction {
        private final double[][] aData;
        private final double[][] bData;
        private final double[][] cData;
        private final int rowStart;
        private final int rowEnd;
        private final int innerDim;
        private final int outCols;
        private final int threshold;

        private MultiplyTask(
            double[][] aData,
            double[][] bData,
            double[][] cData,
            int rowStart,
            int rowEnd,
            int innerDim,
            int outCols,
            int threshold
        ) {
            this.aData = aData;
            this.bData = bData;
            this.cData = cData;
            this.rowStart = rowStart;
            this.rowEnd = rowEnd;
            this.innerDim = innerDim;
            this.outCols = outCols;
            this.threshold = threshold;
        }

        @Override
        protected void compute() {
            int rowCount = rowEnd - rowStart;
            if (rowCount <= threshold) {
                computeDirectly();
                return;
            }

            int mid = rowStart + (rowCount >>> 1); // unsigned right shift to divide by 2
            MultiplyTask upper = new MultiplyTask(
                aData, bData, cData, rowStart, mid, innerDim, outCols, threshold
            );
            MultiplyTask lower = new MultiplyTask(
                aData, bData, cData, mid, rowEnd, innerDim, outCols, threshold
            );

            upper.fork();
            lower.compute();
            upper.join();
        }

        private void computeDirectly() {
            for (int i = rowStart; i < rowEnd; i++) {
                double[] cRow = cData[i];
                double[] aRow = aData[i];
                for (int k = 0; k < innerDim; k++) {
                    double aIk = aRow[k];
                    double[] bRow = bData[k];
                    for (int j = 0; j < outCols; j++) {
                        cRow[j] += aIk * bRow[j];
                    }
                }
            }
        }
    }
}