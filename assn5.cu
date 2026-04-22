#include <stdio.h>
#include <cuda.h>

#define N 100
#define TILE 16

__global__ void matMul(int *a, int *b, int *o) {
    __shared__ int s_a[TILE][TILE];
    __shared__ int s_b[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    int sum = 0;

    for (int t = 0; t < (N + TILE - 1) / TILE; t++) {

        // Load tiles into shared memory
        if (row < N && (t * TILE + threadIdx.x) < N)
            s_a[threadIdx.y][threadIdx.x] =
                a[row * N + (t * TILE + threadIdx.x)];
        else
            s_a[threadIdx.y][threadIdx.x] = 0;

        if (col < N && (t * TILE + threadIdx.y) < N)
            s_b[threadIdx.y][threadIdx.x] =
                b[(t * TILE + threadIdx.y) * N + col];
        else
            s_b[threadIdx.y][threadIdx.x] = 0;

        __syncthreads();

        // Compute partial sum
        for (int k = 0; k < TILE; k++) {
            sum += s_a[threadIdx.y][k] * s_b[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        o[row * N + col] = sum;
    }
}

int main() {
    int h_a[N][N], h_b[N][N], h_o[N][N];
    int *d_a, *d_b, *d_o;

    int size = N * N * sizeof(int);

    // Initialize matrices
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            h_a[i][j] = i + j;
            h_b[i][j] = i - j;
        }

    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_o, size);

    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);

    dim3 threads(TILE, TILE);
    dim3 blocks((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    matMul<<<blocks, threads>>>(d_a, d_b, d_o);

    cudaMemcpy(h_o, d_o, size, cudaMemcpyDeviceToHost);

    printf("Output Matrix O (partial):\n");
    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++)
            printf("%5d ", h_o[i][j]);
        printf("\n");
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_o);

    return 0;
}