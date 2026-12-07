import java.util.Objects;
import java.util.Random;

public final class Matrix {
    private final int rows;
    private final int cols;
    private final double[][] data;

    public Matrix(int rows, int cols) {
        validateDimensions(rows, cols);
        this.rows = rows;
        this.cols = cols;
        this.data = new double[rows][cols];
    }

    public Matrix(double[][] values) {
        Objects.requireNonNull(values, "Matrix values must not be null");
        if (values.length == 0 || values[0].length == 0) {
            throw new IllegalArgumentException("Matrix dimensions must be positive");
        }
        int expectedCols = values[0].length;
        for (int r = 1; r < values.length; r++) {
            if (values[r] == null || values[r].length != expectedCols) {
                throw new IllegalArgumentException("Matrix must be rectangular (all rows must have equal length)");
            }
        }
        this.rows = values.length;
        this.cols = expectedCols;
        this.data = new double[rows][cols];
        for (int r = 0; r < rows; r++) {
            System.arraycopy(values[r], 0, this.data[r], 0, cols);
        }
    }

    public static Matrix zeros(int rows, int cols) {
        return new Matrix(rows, cols);
    }

    public static Matrix identity(int size) {
        validateDimensions(size, size);
        Matrix result = new Matrix(size, size);
        for (int i = 0; i < size; i++) {
            result.data[i][i] = 1.0;
        }
        return result;
    }

    public static Matrix random(int rows, int cols, double min, double max, long seed) {
        validateDimensions(rows, cols);
        if (min > max) {
            throw new IllegalArgumentException("min must not exceed max");
        }
        Matrix result = new Matrix(rows, cols);
        Random rng = new Random(seed);
        double span = max - min;
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                result.data[r][c] = min + rng.nextDouble() * span;
            }
        }
        return result;
    }

    public void validateMultiplicationCompatibility(Matrix other) {
        Objects.requireNonNull(other, "Right-hand matrix must not be null");
        if (this.cols != other.rows) {
            throw new IllegalArgumentException(
                "Incompatible dimensions for multiplication: left is " + rows + "x" + cols
                    + " (cols=" + cols + "), right is " + other.rows + "x" + other.cols
                    + " (rows=" + other.rows + ")"
            );
        }
    }

    public int getRows() {
        return rows;
    }

    public int getCols() {
        return cols;
    }

    public double get(int row, int col) {
        checkBounds(row, col);
        return data[row][col];
    }

    public void set(int row, int col, double value) {
        checkBounds(row, col);
        data[row][col] = value;
    }

    public double[][] rawData() {
        return data;
    }

    private static void validateDimensions(int rows, int cols) {
        if (rows <= 0 || cols <= 0) {
            throw new IllegalArgumentException(
                "Matrix dimensions must be positive, got rows=" + rows + ", cols=" + cols
            );
        }
    }

    private void checkBounds(int row, int col) {
        if (row < 0 || row >= rows || col < 0 || col >= cols) {
            throw new IndexOutOfBoundsException(
                "Index (" + row + ", " + col + ") out of bounds for " + rows + "x" + cols + " matrix"
            );
        }
    }
}