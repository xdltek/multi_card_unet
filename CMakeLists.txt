# NGS UNet demo: OpenCV + RppRT.
cmake_minimum_required(VERSION 3.10)
project(ngs_unet_demo_workspace VERSION 1.0)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0 -Wno-write-strings -Wno-error=deprecated-declarations -Wno-deprecated-declarations -Werror")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-rpath -Wl,$ORIGIN")

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

set(RPP_DIR /usr/local/rpp)
link_directories(${RPP_DIR}/lib)

add_executable(ngs_unet_demo
    ngs_unet/main.cpp
    ngs_unet/unet.cpp
    common/logger.cpp
    common/logging.cpp
)

target_include_directories(ngs_unet_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/3rd_party
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/ngs_unet
    ${RPP_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(ngs_unet_demo PRIVATE
    ${OpenCV_LIBS}
    RppRT nvonnxparser caffeparser urpp
    pthread
)

file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/models")
foreach(model_file unet_cluster.onnx unet_cluster.onnx.data base_cnn.onnx base_cnn.onnx.data)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models/${model_file}")
        configure_file("models/${model_file}" "${CMAKE_BINARY_DIR}/models/${model_file}" COPYONLY)
    endif()
endforeach()
