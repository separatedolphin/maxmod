cmake_minimum_required(VERSION 3.20)
project(maxmod_serve LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(CORE_SOURCES
    src/hardware_probe.cpp
    src/mmpack.cpp
    src/elastic_router.cpp
    src/nvme_ring.cpp
    src/c_api.cpp
)

if(APPLE)
    enable_language(OBJCXX)
    list(APPEND CORE_SOURCES src/backend_metal.mm)
    add_library(maxmod_core SHARED ${CORE_SOURCES})
    target_include_directories(maxmod_core PUBLIC include)
    target_link_libraries(maxmod_core PRIVATE "-framework Metal" "-framework Foundation" pthread)

    # Compile Metal shader library (.metallib)
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/maxmod_metal.air
        COMMAND xcrun -sdk macosx metal -O3 -c ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/maxmod_metal.metal -o ${CMAKE_CURRENT_BINARY_DIR}/maxmod_metal.air
        DEPENDS src/metal/maxmod_metal.metal
    )
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/maxmod_metal.metallib
        COMMAND xcrun -sdk macosx metallib ${CMAKE_CURRENT_BINARY_DIR}/maxmod_metal.air -o ${CMAKE_CURRENT_BINARY_DIR}/maxmod_metal.metallib
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/maxmod_metal.air
    )
    add_custom_target(maxmod_metal_shaders ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/maxmod_metal.metallib)
else()
    find_package(CUDAToolkit QUIET)
    add_library(maxmod_core SHARED ${CORE_SOURCES})
    target_include_directories(maxmod_core PUBLIC include)
    target_link_libraries(maxmod_core PRIVATE pthread)
    if(CUDAToolkit_FOUND)
        target_compile_definitions(maxmod_core PRIVATE MAXMOD_HAS_CUDA=1)
        target_include_directories(maxmod_core PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(maxmod_core PRIVATE CUDA::cudart)
    endif()
endif()
