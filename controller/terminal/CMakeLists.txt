cmake_minimum_required(VERSION 3.20)
project(cr35_terminal LANGUAGES CXX)
# Standalone simulation build. Reuse controller checks without linking the robot SDK.
set(RUCKIG_ROOT "D:/code/motion_control/.venv/Lib/site-packages" CACHE PATH "Ruckig 0.15.3")
add_library(cr35_terminal SHARED terminal_controller.cpp ../src/safety_supervisor.cpp
    ../src/dsac_action_adapter.cpp ../src/ruckig_joint_trajectory.cpp)
target_compile_features(cr35_terminal PRIVATE cxx_std_17)
target_compile_definitions(cr35_terminal PRIVATE _USE_MATH_DEFINES NOMINMAX)
target_include_directories(cr35_terminal PRIVATE ../include ../../xCoreSDK-CPP/external "${RUCKIG_ROOT}/include")
target_link_libraries(cr35_terminal PRIVATE "${RUCKIG_ROOT}/lib/ruckig.lib")
enable_testing()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME terminal_checks COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test_terminal.py" "$<TARGET_FILE:cr35_terminal>")
