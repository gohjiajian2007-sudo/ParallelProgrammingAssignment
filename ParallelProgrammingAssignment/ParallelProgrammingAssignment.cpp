#include "serialGE.cpp"
#include "cudaGE.h"
#include "OpenMP_GE.cpp"
#include <iostream>
#include<random>
#include <chrono>
using namespace std;
using namespace chrono;

static bool is_unit_upper(const vector<double>& U, int N, double tol = 1e-9) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (!isfinite(U[i * N + j])) {
                return false;
            }
        }

        if (abs(U[i * N + i] - 1.0) > tol) {
            return false;
        }

        for (int j = 0; j < i; ++j) {
            if (abs(U[i * N + j]) > tol) {
                return false;
            }
        }
    }
    return true;
}

int main()
{
    while (true) {
    int N;
    random_device rd;
    mt19937 gen(rd());
    uniform_int_distribution<int> dist(1, 10);
    cout << "Enter the matrix size (N): ";
    cin >> N;
    // Generate random N x N matrix
    vector<double> A(N * N);

    for (int i = 0; i < N * N; i++) {
        A[i] = dist(gen);
    }


    // Start measuring computational time
    auto start = high_resolution_clock::now();

    // Perform Gaussian Elimination
    //serial_ge(A, N);
    ge_cuda(A, N);
    //openMP_ge(A, N);
    
    // Stop measuring computational time
    auto stop = high_resolution_clock::now();

    // Calculate execution time
    auto duration = duration_cast<milliseconds>(stop - start);

    cout << "\nMatrix Size: " << N << " x " << N << endl;
    cout << "Computational Time: "
        << duration.count() << " ms" << endl;
	cout << "Upper triangular matrix:  "
		<< (is_unit_upper(A, N) ? "Yes" : "No") << endl;
}
    return 0;
}

