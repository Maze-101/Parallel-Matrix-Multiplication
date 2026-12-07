import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.RecursiveAction;

public class TiledMatrixMultiplier implements MatrixMultiplier {
    public static final int DEFAULT_TILE_SIZE = 32;
    public static final int DEFAULT_ROW_THRESHOLD = 64;

    private final int tileSize;
    private final int rowThreshold;
    private final int parallelism;

    public TiledMatrixMultiplier() {
        this(DEFAULT_TILE_SIZE, DEFAULT_ROW_THRESHOLD, Runtime.getRuntime().availableProcessors());
    }

    public TiledMatrixMultiplier(int tileSize, int rowThreshold, int parallelism) {
        if (tileSize <= 0) {
            throw new IllegalArgumentException("tileSize must be positive, got " + tileSize);
        }
        if (rowThreshold <= 0) {
            throw new IllegalArgumentException("rowThreshold must be positive, got " + rowThreshold);
        }
        if (parallelism <= 0) {
            throw new IllegalArgumentException("parallelism must be positive, got " + parallelism);
        }
        this.tileSize = tileSize;
        this.rowThreshold = rowThreshold;
        this.parallelism = parallelism;
    }

    @Override
    public Matrix multiply(Matrix a, Matrix b) {
        a.validateMultiplicationCompatibility(b);

        int m = a.getRows();
        int n = a.getCols();
        int p = b.getCols();

        Matrix result = new Matrix(m, p);

        ForkJoinPool pool = new ForkJoinPool(parallelism);
        try {
            pool.invoke(new TiledMultiplyTask(
                a.rawData(),
                b.rawData(),
                result.rawData(),
                0,
                m,
                n,
                p,
                tileSize,
                rowThreshold
            ));
        } finally {
            pool.shutdown();
        }

        return result;
    }

    public int getTileSize() {
        return tileSize;
    }

    public int getRowThreshold() {
        return rowThreshold;
    }

    public int getParallelism() {
        return parallelism;
    }

    @Override
    public String name() {
        return "TiledMatrixMultiplier(tile=" + tileSize + ", threshold=" + rowThreshold + ", threads=" + parallelism + ")";
    }

    private static final class TiledMultiplyTask extends RecursiveAction {
        private final double[][] aData;
        private final double[][] bData;
        private final double[][] cData;
        private final int rowStart;
        private final int rowEnd;
        private final int innerDim;
        private final int outCols;
        private final int tileSize;
        private final int rowThreshold;

        private TiledMultiplyTask(
            double[][] aData,
            double[][] bData,
            double[][] cData,
            int rowStart,
            int rowEnd,
            int innerDim,
            int outCols,
            int tileSize,
            int rowThreshold
        ) {
            this.aData = aData;
            this.bData = bData;
            this.cData = cData;
            this.rowStart = rowStart;
            this.rowEnd = rowEnd;
            this.innerDim = innerDim;
            this.outCols = outCols;
            this.tileSize = tileSize;
            this.rowThreshold = rowThreshold;
        }

        @Override
        protected void compute() {
            int rowCount = rowEnd - rowStart;
            if (rowCount <= rowThreshold) {
                computeTiledRange();
                return;
            }

            int mid = rowStart + (rowCount >>> 1);
            TiledMultiplyTask left = new TiledMultiplyTask(
                aData, bData, cData, rowStart, mid, innerDim, outCols, tileSize, rowThreshold
            );
            TiledMultiplyTask right = new TiledMultiplyTask(
                aData, bData, cData, mid, rowEnd, innerDim, outCols, tileSize, rowThreshold
            );

            left.fork();
            right.compute();
            left.join();
        }

        private void computeTiledRange() {
            for (int ii = rowStart; ii < rowEnd; ii += tileSize) {
                int iMax = Math.min(ii + tileSize, rowEnd);
                for (int kk = 0; kk < innerDim; kk += tileSize) {
                    int kMax = Math.min(kk + tileSize, innerDim);
                    for (int jj = 0; jj < outCols; jj += tileSize) {
                        int jMax = Math.min(jj + tileSize, outCols);

                        for (int i = ii; i < iMax; i++) {
                            double[] cRow = cData[i];
                            double[] aRow = aData[i];
                            for (int k = kk; k < kMax; k++) {
                                double aIk = aRow[k];
                                double[] bRow = bData[k];
                                for (int j = jj; j < jMax; j++) {
                                    cRow[j] += aIk * bRow[j];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}