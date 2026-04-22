#include <stdio.h>
#include <cuda.h>

#define NUM_ARRAYS 120
#define ARRAY_SIZE 5
#define TOTAL_SIZE (NUM_ARRAYS * ARRAY_SIZE)

// Kernel
__global__ void vectorAdd(int *a, int *b, int *c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < TOTAL_SIZE) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    int h_a[TOTAL_SIZE], h_b[TOTAL_SIZE], h_c[TOTAL_SIZE];
    int *d_a, *d_b, *d_c;

    int size = TOTAL_SIZE * sizeof(int);

    // Initialize input arrays
    for (int i = 0; i < TOTAL_SIZE; i++) {
        h_a[i] = i;
        h_b[i] = i * 2;
    }

    // Allocate device memory
    cudaMalloc((void**)&d_a, size);
    cudaMalloc((void**)&d_b, size);
    cudaMalloc((void**)&d_c, size);

    // Copy to device
    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);

    // Launch configuration
    int threadsPerBlock = 10;   // GIVEN
    int blocks = (TOTAL_SIZE + threadsPerBlock - 1) / threadsPerBlock;

    vectorAdd<<<blocks, threadsPerBlock>>>(d_a, d_b, d_c);

    // Copy result back
    cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);

    // Print result
    printf("Resultant array C:\n");
    for (int i = 0; i < TOTAL_SIZE; i++) {
        printf("%d ", h_c[i]);
    }

    // Free memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
}