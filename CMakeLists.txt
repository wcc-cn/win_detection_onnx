cmake_minimum_required (VERSION 3.10)

project ("win_detection_onnx")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(OpenCV_DIR "D:/code/envs/c++/opencv/build/x64/vc16/lib")
set(ONNXRUNTIME_DIR "D:/code/envs/c++/onnxruntime-1.23.2")

find_package(OpenCV REQUIRED)

file(GLOB CPP_SOURCE "./src/*.cpp")

add_executable (win_detection_onnx  ${CPP_SOURCE})

target_include_directories(win_detection_onnx PRIVATE 
	${CMAKE_CURRENT_SOURCE_DIR}/include
	${ONNXRUNTIME_DIR}/include
	${OpenCV_INCLUDE_DIRS}
)

target_link_directories(win_detection_onnx PRIVATE 
	${ONNXRUNTIME_DIR}/lib
)

target_link_libraries(win_detection_onnx PRIVATE 
	${OpenCV_LIBS}
	onnxruntime
	onnxruntime_providers_shared
)

