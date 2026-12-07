public class SequentialMatrixMultiplier implements MatrixMultiplier {

    @Override
    public Matrix multiply(Matrix a, Matrix b) {
        a.validateMultiplicationCompatibility(b);

        int m = a.getRows();
        int n = a.getCols(); // same as b.getRows()
        int p = b.getCols();

        double[][] aData = a.rawData();
        double[][] bData = b.rawData();

        Matrix result = new Matrix(m, p);
        double[][] cData = result.rawData();

        for (int i = 0; i < m; i++) {
            double[] cRow = cData[i];
            double[] aRow = aData[i];
            for (int k = 0; k < n; k++) {
                double aIk = aRow[k];
                double[] bRow = bData[k];
                for (int j = 0; j < p; j++) {
                    cRow[j] += aIk * bRow[j];
                }
            }
        }

        return result;
    }
}