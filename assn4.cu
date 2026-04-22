#include <stdio.h>
#include <cuda.h>

#define N 1024
#define THREADS 128

__device__ int digitSum(int x) {
    int sum = 0;
    x = abs(x);
    while (x > 0) {
        sum += x % 10;
        x /= 10;
    }
    return sum;
}

__global__ void processSingleBlock(int *arr) {
    int tid = threadIdx.x;

    for (int i = tid; i < N; i += THREADS) {
        int s = digitSum(arr[i]);

        if (s <= 50)
            arr[i] = 50;
        else if (s <= 100)
            arr[i] = 100;
        else
            arr[i] = 101;
    }
}

int main() {
    int h_arr[N];
    int *d_arr;

    // Initialize
    for (int i = 0; i < N; i++)
        h_arr[i] = i * 37;  // arbitrary data

    cudaMalloc(&d_arr, N * sizeof(int));
    cudaMemcpy(d_arr, h_arr, N * sizeof(int), cudaMemcpyHostToDevice);

    processSingleBlock<<<1, THREADS>>>(d_arr);

    cudaMemcpy(h_arr, d_arr, N * sizeof(int), cudaMemcpyDeviceToHost);

    printf("Output:\n");
    for (int i = 0; i < 50; i++)
        printf("%d ", h_arr[i]);

    cudaFree(d_arr);
    return 0;
}