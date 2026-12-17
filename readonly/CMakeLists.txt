cmake_minimum_required(VERSION 3.20)
project(cr35_readonly LANGUAGES CXX)

if(NOT DEFINED XCORE_ROOT)
  message(FATAL_ERROR "Pass -DXCORE_ROOT=D:/code/CR35/xCoreSDK-CPP")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_library(xcore_sdk_readonly SHARED IMPORTED GLOBAL)
set_target_properties(xcore_sdk_readonly PROPERTIES
  IMPORTED_IMPLIB "${XCORE_ROOT}/lib/Windows/Release/64bit/xCoreSDK.lib"
  IMPORTED_LOCATION "${XCORE_ROOT}/lib/Windows/Release/64bit/xCoreSDK.dll"
)

add_executable(cr35_readonly cr35_readonly.cpp)
target_include_directories(cr35_readonly PRIVATE "${XCORE_ROOT}/include")
target_include_directories(cr35_readonly PRIVATE "${XCORE_ROOT}/external")
target_link_libraries(cr35_readonly PRIVATE xcore_sdk_readonly)
target_compile_definitions(cr35_readonly PRIVATE _USE_MATH_DEFINES)

add_custom_command(TARGET cr35_readonly POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${XCORE_ROOT}/lib/Windows/Release/64bit/xCoreSDK.dll"
    "$<TARGET_FILE_DIR:cr35_readonly>/xCoreSDK.dll"
)
