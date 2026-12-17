cmake_minimum_required(VERSION 3.20)
project(cr35_workspace LANGUAGES CXX)
include(CTest)

set(XCORE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/xCoreSDK-CPP" CACHE PATH
    "xCoreSDK-CPP source root")
set(RUCKIG_ROOT "D:/code/motion_control/.venv/Lib/site-packages" CACHE PATH
    "Ruckig package root")

add_subdirectory(controller)

set(XCORE_ROOT "${XCORE_ROOT}" CACHE PATH "xCoreSDK-CPP source root" FORCE)
add_subdirectory(readonly readonly_build)
