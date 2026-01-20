#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <sstream>
#include <omp.h> // OpenMP Header

const int WIDTH = 1024;
const int SIZE = WIDTH * WIDTH;

std::string loadShader(const char* filename) {
    std::ifstream file(filename);
    if (!file) return "";
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

// 1. Single Threaded CPU
void cpu_single(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C) {
    for (int row = 0; row < WIDTH; row++) {
        for (int col = 0; col < WIDTH; col++) {
            float sum = 0.0f;
            for (int k = 0; k < WIDTH; k++) {
                sum += A[row * WIDTH + k] * B[k * WIDTH + col];
            }
            C[row * WIDTH + col] = sum;
        }
    }
}

// 2. OpenMP Multi-Threaded CPU
void cpu_omp(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C) {
    // "collapse(2)" means parallelize both the row and col loops together
    #pragma omp parallel for collapse(2)
    for (int row = 0; row < WIDTH; row++) {
        for (int col = 0; col < WIDTH; col++) {
            float sum = 0.0f;
            for (int k = 0; k < WIDTH; k++) {
                sum += A[row * WIDTH + k] * B[k * WIDTH + col];
            }
            C[row * WIDTH + col] = sum;
        }
    }
}

int main() {
    std::cout << "Processing " << WIDTH << "x" << WIDTH << " Matrix." << std::endl;
    std::cout << "CPU Cores Available (OpenMP): " << omp_get_max_threads() << std::endl;
    
    std::vector<float> A(SIZE);
    std::vector<float> B(SIZE);
    std::vector<float> C_Ref(SIZE); // Result for validation
    std::vector<float> C_OMP(SIZE);
    std::vector<float> C_GPU(SIZE);

    for (int i = 0; i < SIZE; i++) {
        A[i] = static_cast<float>(rand()) / RAND_MAX;
        B[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    // --- Bench 1: Single Thread ---
    std::cout << "\n1. Starting CPU Single-Thread..." << std::endl;
    auto t1 = std::chrono::high_resolution_clock::now();
    cpu_single(A, B, C_Ref);
    auto t2 = std::chrono::high_resolution_clock::now();
    double msSingle = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::cout << "   Time: " << msSingle << " ms" << std::endl;

    // --- Bench 2: OpenMP ---
    std::cout << "\n2. Starting CPU OpenMP (" << omp_get_max_threads() << " threads)..." << std::endl;
    t1 = std::chrono::high_resolution_clock::now();
    cpu_omp(A, B, C_OMP);
    t2 = std::chrono::high_resolution_clock::now();
    double msOMP = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::cout << "   Time: " << msOMP << " ms" << std::endl;

    // --- Bench 3: GPU ---
    if (!glfwInit()) return -1;
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow* window = glfwCreateWindow(640, 480, "Hidden", NULL, NULL);
    glfwMakeContextCurrent(window);
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) return -1;

    std::string sourceStr = loadShader("compute.glsl");
    const char* src = sourceStr.c_str();
    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader, 1, &src, NULL);
    glCompileShader(shader);
    GLuint program = glCreateProgram();
    glAttachShader(program, shader);
    glLinkProgram(program);
    glUseProgram(program);

    std::cout << "\n3. Starting GPU..." << std::endl;
    t1 = std::chrono::high_resolution_clock::now();

    GLuint ssboA, ssboB, ssboC;
    glGenBuffers(1, &ssboA); glGenBuffers(1, &ssboB); glGenBuffers(1, &ssboC);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboA);
    glBufferData(GL_SHADER_STORAGE_BUFFER, SIZE * sizeof(float), A.data(), GL_STATIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssboA);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboB);
    glBufferData(GL_SHADER_STORAGE_BUFFER, SIZE * sizeof(float), B.data(), GL_STATIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ssboB);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboC);
    glBufferData(GL_SHADER_STORAGE_BUFFER, SIZE * sizeof(float), NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, ssboC);

    glUniform1i(glGetUniformLocation(program, "WIDTH"), WIDTH);
    glDispatchCompute(WIDTH / 32, WIDTH / 32, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    float* ptr = (float*)glMapBuffer(GL_SHADER_STORAGE_BUFFER, GL_READ_ONLY);
    memcpy(C_GPU.data(), ptr, SIZE * sizeof(float));
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);

    t2 = std::chrono::high_resolution_clock::now();
    double msGPU = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::cout << "   Time: " << msGPU << " ms" << std::endl;

    std::cout << "---------------------------------" << std::endl;
    std::cout << "OpenMP Speedup vs Single: " << msSingle / msOMP << "x" << std::endl;
    std::cout << "GPU Speedup vs OpenMP:    " << msOMP / msGPU << "x" << std::endl;
    
    glfwTerminate();
    return 0;
}