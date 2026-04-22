#include <stdio.h>
#include <cuda.h>

#define N 2048
#define THREADS 256

__device__ int isPrime(int x) {
    if (x <= 1) return 0;
    if (x == 2) return 1;
    if (x % 2 == 0) return 0;

    for (int i = 3; i * i <= x; i += 2)
        if (x % i == 0) return 0;

    return 1;
}

__global__ void primeCheckSingleBlock(int *arr) {
    int tid = threadIdx.x;

    for (int i = tid; i < N; i += THREADS) {
        arr[i] = isPrime(arr[i]);
    }
}

int main() {
    int h_arr[N];
    int *d_arr;

    for (int i = 0; i < N; i++)
        h_arr[i] = i + 1;

    cudaMalloc(&d_arr, N * sizeof(int));
    cudaMemcpy(d_arr, h_arr, N * sizeof(int), cudaMemcpyHostToDevice);

    primeCheckSingleBlock<<<1, THREADS>>>(d_arr);

    cudaMemcpy(h_arr, d_arr, N * sizeof(int), cudaMemcpyDeviceToHost);

    printf("Output:\n");
    for (int i = 0; i < 50; i++)
        printf("%d ", h_arr[i]);

    cudaFree(d_arr);
    return 0;
}