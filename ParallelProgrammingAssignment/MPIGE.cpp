#define _CRT_SECURE_NO_WARNINGS
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <stdio.h>
#include <random>
#include <vector>
#include <exception>

using namespace std;

static const double PIVOT_EPS = 1e-12;

// MPI Gaussian Elimination
bool mpi_ge(vector<double>& A, int N) {
    int rank, processCount;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);

    vector<int> rowCounts(processCount);
    vector<int> firstRow(processCount);
    vector<int> counts(processCount);
    vector<int> displacements(processCount);

    int nextRow = 0;

    for (int r = 0; r < processCount; ++r) {
        rowCounts[r] = N / processCount;
        if (r < N % processCount)
            rowCounts[r] += 1;

        firstRow[r] = nextRow;
        counts[r] = rowCounts[r] * N;
        displacements[r] = nextRow * N;

        nextRow += rowCounts[r];
    }

    vector<double> localA(max(1, counts[rank]));
    vector<double> pivotRow(N);

    MPI_Scatterv(
        A.data(),
        counts.data(),
        displacements.data(),
        MPI_DOUBLE,
        localA.data(),
        counts[rank],
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    int owner = 0;

    for (int k = 0; k < N; ++k) {
        while (k >= firstRow[owner] + rowCounts[owner]) ++owner;

        int validPivot = 1;
        if (rank == owner) {
            int localPivot = k - firstRow[rank];
            double* row = localA.data() + static_cast<size_t>(localPivot) * N;
            double scale = row[k];

            if (fabs(scale) < PIVOT_EPS || !isfinite(scale)) {
                validPivot = 0;
            }
            else {
                for (int col = k; col < N; ++col) {
                    row[col] /= scale;
                    pivotRow[col] = row[col];

                    if (!isfinite(row[col])) {
                        validPivot = 0;
                    }
                }
            }
        }

        MPI_Bcast(
            &validPivot,
            1,
            MPI_INT,
            owner,
            MPI_COMM_WORLD
        );

        if (!validPivot) return false;

        MPI_Bcast(
            pivotRow.data() + k,
            N - k,
            MPI_DOUBLE,
            owner,
            MPI_COMM_WORLD
        );

        for (int localRow = 0; localRow < rowCounts[rank]; ++localRow) {
            int globalRow = firstRow[rank] + localRow;

            if (globalRow <= k) continue;

            double* row = localA.data() + static_cast<size_t>(localRow) * N;
            double elimScale = row[k];
            row[k] = 0.0;

            for (int col = k + 1; col < N; ++col) {
                row[col] -= pivotRow[col] * elimScale;
            }
        }
    }

    int localOK = 1;
    int allOK = 0;

    for (double value : localA) {
        if (!std::isfinite(value)) {
            localOK = 0;
            break;
        }
    }

    MPI_Allreduce(
        &localOK,
        &allOK,
        1,
        MPI_INT,
        MPI_MIN,
        MPI_COMM_WORLD
    );

    if (!allOK) return false;

    MPI_Gatherv(
        localA.data(),
        counts[rank],
        MPI_DOUBLE,
        A.data(),
        counts.data(),
        displacements.data(),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    return true;
}

// Main program
int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int processCount = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);

    try {
        int N = 0;

        if (rank == 0) {
            long long inputN = 0;
            printf("Enter the matrix size (N): ");
            fflush(stdout);

            if (scanf("%lld", &inputN) == 1 && inputN >= 1 && inputN <= 5000) {
                N = static_cast<int>(inputN);
            }
            else {
                fprintf(stderr, "Invalid size.\n");
            }
        }

        MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (N == 0) {
            MPI_Finalize();
            return 1;
        }

        vector<double> A;

        if (rank == 0) {
            A.resize(static_cast<size_t>(N) * N);
            mt19937 gen(42);
            uniform_int_distribution<int> dist(1, 10);
            for (double& value : A) {
                value = dist(gen);
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);

        double start = MPI_Wtime();
        bool success = mpi_ge(A, N);
        double localTime = MPI_Wtime() - start;
        double parallelTime = 0.0;

        MPI_Reduce(
            &localTime,
            &parallelTime,
            1,
            MPI_DOUBLE,
            MPI_MAX,
            0,
            MPI_COMM_WORLD
        );

        if (rank == 0 && success) {
            printf("\nMatrix Size: %d x %d\n", N, N);
            printf("MPI Processes: %d\n", processCount);
            printf("Computational Time: %.3f ms\n", parallelTime * 1000.0);
        }
        else if (rank == 0 && !success) {
            printf("\nGaussian Elimination failed: zero/non-finite pivot or non-finite arithmetic.\n");
        }

        MPI_Finalize();
        return success ? 0 : 2;

    }
    catch (const exception& e) {
        fprintf(stderr, "Rank %d error: %s\n", rank, e.what());

        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}