cmake_minimum_required(VERSION 3.15)
project(GPGPU_vs_OpenMP)

find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)

# --- FIND OPENMP ---
find_package(OpenMP REQUIRED)

add_executable(gpgpu_vs_omp main.cpp)

target_link_libraries(gpgpu_vs_omp PRIVATE glfw glad::glad OpenMP::OpenMP_CXX)
set_property(TARGET gpgpu_vs_omp PROPERTY CXX_STANDARD 17)

add_custom_command(TARGET gpgpu_vs_omp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/compute.glsl"
        $<TARGET_FILE_DIR:gpgpu_vs_omp>
)