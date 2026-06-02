// Лабораторная CUDA
// Задача 1: масштабирование вектора (CPU + GPU)
// Задача 2: пороговая фильтрация изображения (CPU + GPU)

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA: " << cudaGetErrorString(err) << "\n";          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

using Clock = std::chrono::high_resolution_clock;

// ---------- Задача 1 ----------
constexpr int N_VEC = 1'000'000;
constexpr float K_SCALE = 2.5f;

void scaleVectorCPU(const float* A, float* B, int N, float k) {
    for (int i = 0; i < N; ++i) {
        B[i] = A[i] * k;
    }
}

__global__ void scaleVectorCUDA(const float* A, float* B, int N, float k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        B[idx] = A[idx] * k;
    }
}

void runTask1() {
    std::cout << "\n========== Задача 1: масштабирование вектора ==========\n";
    std::cout << "N = " << N_VEC << ", k = " << K_SCALE << "\n";

    std::vector<float> A(N_VEC), B_cpu(N_VEC), B_gpu(N_VEC);
    for (int i = 0; i < N_VEC; ++i) {
        A[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    auto t0 = Clock::now();
    scaleVectorCPU(A.data(), B_cpu.data(), N_VEC, K_SCALE);
    double ms_cpu = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    float *d_A = nullptr, *d_B = nullptr;
    size_t bytes = N_VEC * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));

    int threadsPerBlock = 256;
    int blocksPerGrid = (N_VEC + threadsPerBlock - 1) / threadsPerBlock;

    CUDA_CHECK(cudaDeviceSynchronize());
    t0 = Clock::now();
    scaleVectorCUDA<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, N_VEC, K_SCALE);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double ms_gpu = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    CUDA_CHECK(cudaMemcpy(B_gpu.data(), d_B, bytes, cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < N_VEC; ++i) {
        if (std::fabs(B_cpu[i] - B_gpu[i]) > 1e-5f) {
            ++errors;
        }
    }

    std::cout << "CPU время:  " << ms_cpu << " мс\n";
    std::cout << "GPU время:  " << ms_gpu << " мс\n";
    std::cout << (errors == 0 ? "Сравнение: OK\n" : "Сравнение: ошибки\n");

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
}

// ---------- Задача 2 ----------
constexpr int IMG_W = 1024;
constexpr int IMG_H = 1024;
constexpr unsigned char THRESHOLD = 128;

void thresholdFilterCPU(unsigned char* input, unsigned char* output, int width,
                        int height, unsigned char threshold) {
    int total = width * height;
    for (int i = 0; i < total; ++i) {
        output[i] = (input[i] > threshold) ? 255 : 0;
    }
}

__global__ void thresholdFilterCUDA(unsigned char* input, unsigned char* output,
                                    int width, int height, unsigned char threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        int idx = y * width + x;
        output[idx] = (input[idx] > threshold) ? 255 : 0;
    }
}

void runTask2() {
    std::cout << "\n========== Задача 2: пороговая фильтрация ==========\n";
    std::cout << "Размер: " << IMG_W << " x " << IMG_H << ", T = " << (int)THRESHOLD << "\n";

    const int total = IMG_W * IMG_H;
    std::vector<unsigned char> input(total), out_cpu(total), out_gpu(total);
    for (int i = 0; i < total; ++i) {
        input[i] = static_cast<unsigned char>(rand() % 256);
    }

    auto t0 = Clock::now();
    thresholdFilterCPU(input.data(), out_cpu.data(), IMG_W, IMG_H, THRESHOLD);
    double ms_cpu = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    unsigned char *d_in = nullptr, *d_out = nullptr;
    size_t bytes = total * sizeof(unsigned char);
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, input.data(), bytes, cudaMemcpyHostToDevice));

    dim3 blockDim(16, 16);
    dim3 gridDim((IMG_W + blockDim.x - 1) / blockDim.x,
                 (IMG_H + blockDim.y - 1) / blockDim.y);

    CUDA_CHECK(cudaDeviceSynchronize());
    t0 = Clock::now();
    thresholdFilterCUDA<<<gridDim, blockDim>>>(d_in, d_out, IMG_W, IMG_H, THRESHOLD);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double ms_gpu = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    CUDA_CHECK(cudaMemcpy(out_gpu.data(), d_out, bytes, cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < total; ++i) {
        if (out_cpu[i] != out_gpu[i]) {
            ++errors;
        }
    }

    std::cout << "CPU время:  " << ms_cpu << " мс\n";
    std::cout << "GPU время:  " << ms_gpu << " мс\n";
    std::cout << (errors == 0 ? "Сравнение: OK\n" : "Сравнение: ошибки\n");

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

int main() {
    std::cout << "=== Лабораторная CUDA ===\n";

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        std::cout << "GPU: " << prop.name << "\n";
    }

    srand(42);
    runTask1();
    runTask2();

    std::cout << "\nГотово. Нажмите Enter...\n";
    std::cin.get();
    return 0;
}
