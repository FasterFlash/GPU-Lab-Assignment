#include <stdio.h>
#include <cuda.h>
#include <math.h>

#define N 100
#define THREADS 128
#define X 2   // constant

// ---------------- NON-COALESCED ----------------
__global__ void nonCoalesced(int *a, int *b, int *o) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        int sum = 0;
        for (int k = 0; k < N; k++) {
            // BAD: column-wise access for b
            sum += a[row * N + k] * pow(X, b[col * N + k]);
        }
        o[row * N + col] = sum;
    }
}

// ---------------- COALESCED ----------------
__global__ void coalesced(int *a, int *b, int *o) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        int sum = 0;
        for (int k = 0; k < N; k++) {
            // GOOD: row-major access
            sum += a[row * N + k] * pow(X, b[k * N + col]);
        }
        o[row * N + col] = sum;
    }
}

// ---------------- ROW REDUCTION ----------------
__global__ void rowReduction(int *o, int *rowSum) {
    __shared__ int temp[THREADS];

    int row = blockIdx.x;
    int tid = threadIdx.x;

    int val = (tid < N) ? o[row * N + tid] : 0;

    temp[tid] = val;
    __syncthreads();

    for (int stride = THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            temp[tid] += temp[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        rowSum[row] = temp[0];
    }
}

// ---------------- FINAL REDUCTION ----------------
__global__ void finalReduction(int *rowSum, int *result) {
    __shared__ int temp[THREADS];

    int tid = threadIdx.x;

    temp[tid] = (tid < N) ? rowSum[tid] : 0;
    __syncthreads();

    for (int stride = THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            temp[tid] += temp[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *result = temp[0];
    }
}

// ---------------- MAIN ----------------
int main() {
    int h_a[N][N], h_b[N][N], h_o[N][N];
    int h_rowSum[N], h_final;

    int *d_a, *d_b, *d_o, *d_rowSum, *d_final;

    int size = N * N * sizeof(int);

    // Initialize data
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            h_a[i][j] = (i + j) % 5;
            h_b[i][j] = (i + j) % 4;  // keep exponent small
        }
    }

    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_o, size);
    cudaMalloc(&d_rowSum, N * sizeof(int));
    cudaMalloc(&d_final, sizeof(int));

    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);

    cudaEvent_t start, stop;
    float time;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // -------- NON-COALESCED --------
    cudaEventRecord(start);
    nonCoalesced<<<grid, block>>>(d_a, d_b, d_o);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);
    printf("Non-Coalesced Time: %f ms\n", time);

    // -------- COALESCED --------
    cudaEventRecord(start);
    coalesced<<<grid, block>>>(d_a, d_b, d_o);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);
    printf("Coalesced Time: %f ms\n", time);

    // -------- ROW REDUCTION --------
    cudaEventRecord(start);
    rowReduction<<<N, THREADS>>>(d_o, d_rowSum);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);
    printf("Row Reduction Time: %f ms\n", time);

    // -------- FINAL REDUCTION --------
    cudaEventRecord(start);
    finalReduction<<<1, THREADS>>>(d_rowSum, d_final);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);
    printf("Final Reduction Time: %f ms\n", time);

    cudaMemcpy(&h_final, d_final, sizeof(int), cudaMemcpyDeviceToHost);

    printf("Final Sum: %d\n", h_final);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_o);
    cudaFree(d_rowSum);
    cudaFree(d_final);

    return 0;
}