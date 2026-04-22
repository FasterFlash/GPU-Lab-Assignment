#include <stdio.h>
#include <cuda.h>

#define ROW_A 2
#define COL_A 3
#define COL_B 2

__global__ void matMul_case2(int *A, int *B, int *C) {
    int row = threadIdx.y;
    int col = threadIdx.x;

    int sum = 0;

    for (int k = 0; k < COL_A; k++) {
        sum += A[row * COL_A + k] * B[k * COL_B + col];
    }

    C[row * COL_B + col] = sum;
}

int main() {
    int h_A[ROW_A][COL_A] = {{1,2,3},{4,5,6}};
    int h_B[COL_A][COL_B] = {{7,8},{9,10},{11,12}};
    int h_C[ROW_A][COL_B];

    int *d_A, *d_B, *d_C;

    cudaMalloc(&d_A, sizeof(h_A));
    cudaMalloc(&d_B, sizeof(h_B));
    cudaMalloc(&d_C, sizeof(h_C));

    cudaMemcpy(d_A, h_A, sizeof(h_A), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeof(h_B), cudaMemcpyHostToDevice);

    dim3 grid(1,1);               // single block
    dim3 block(COL_B, ROW_A);     // (2,2) threads

    matMul_case2<<<grid, block>>>(d_A, d_B, d_C);

    cudaMemcpy(h_C, d_C, sizeof(h_C), cudaMemcpyDeviceToHost);

    printf("Result (Case 2):\n");
    for(int i=0;i<ROW_A;i++){
        for(int j=0;j<COL_B;j++)
            printf("%d ", h_C[i][j]);
        printf("\n");
    }

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return 0;
}