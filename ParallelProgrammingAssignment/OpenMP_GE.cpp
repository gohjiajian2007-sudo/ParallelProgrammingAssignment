#include <iostream>
#include <vector>
#include <omp.h>

using namespace std;

// OpenMP implementation
static void openMP_ge(vector<double>& A, size_t N) {

    double scale = 0.0;

#pragma omp parallel shared(A, N, scale)
    {
        for (size_t pivot_row = 0; pivot_row < N; pivot_row++) {

#pragma omp single
            {
                scale = A[N * pivot_row + pivot_row];

                for (size_t col = pivot_row; col < N; col++) {
                    A[N * pivot_row + col] /= scale;
                }
            }

#pragma omp for schedule(dynamic)
            for (int sub_row = pivot_row + 1; sub_row < N; sub_row++) {

                double elim_scale = A[sub_row * N + pivot_row];

                for (int col = pivot_row; col < N; col++) {
                    A[N * sub_row + col] -=
                        A[N * pivot_row + col] * elim_scale;
                }
            }
        }
    }
}