#include <stdio.h>
#include <cuda.h>

#define N 10

__global__ void computeWeightedProduct(int *m, int *n, int *o) {
    int row = blockIdx.y;   // i
    int col = blockIdx.x;   // j
    int k = threadIdx.x;    // each thread handles one term

    __shared__ int temp[N];

    // Compute one term per thread
    temp[k] = m[row * N + k] * k * n[k * N + col];

    __syncthreads();

    // Reduction (sum all temp[k])
    for (int stride = N / 2; stride > 0; stride /= 2) {
        if (k < stride) {
            temp[k] += temp[k + stride];
        }
        __syncthreads();
    }

    // Final result
    if (k == 0) {
        o[row * N + col] = temp[0];
    }
}

int main() {
    int h_m[N][N], h_n[N][N], h_o[N][N];
    int *d_m, *d_n, *d_o;

    int size = N * N * sizeof(int);

    // Initialize input
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            h_m[i][j] = i + j;
            h_n[i][j] = i - j;
        }
    }

    cudaMalloc(&d_m, size);
    cudaMalloc(&d_n, size);
    cudaMalloc(&d_o, size);

    cudaMemcpy(d_m, h_m, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_n, h_n, size, cudaMemcpyHostToDevice);

    // Grid: 10x10 blocks, each computes one output element
    dim3 grid(N, N);
    dim3 block(N);  // 10 threads

    computeWeightedProduct<<<grid, block>>>(d_m, d_n, d_o);

    cudaMemcpy(h_o, d_o, size, cudaMemcpyDeviceToHost);

    // Print output
    printf("Output Matrix O:\n");
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            printf("%4d ", h_o[i][j]);
        }
        printf("\n");
    }

    cudaFree(d_m);
    cudaFree(d_n);
    cudaFree(d_o);

    return 0;
}