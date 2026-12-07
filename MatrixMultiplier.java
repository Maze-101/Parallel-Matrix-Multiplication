public interface MatrixMultiplier {
    Matrix multiply(Matrix a, Matrix b);

    default String name() {
        return getClass().getSimpleName();
    }
}