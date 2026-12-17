cmake_minimum_required(VERSION 3.20)
project(cr35_controller_core LANGUAGES CXX)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(XCORE_ROOT "D:/code/CR35/xCoreSDK-CPP" CACHE PATH "xCoreSDK-CPP source root")
set(RUCKIG_ROOT "D:/code/motion_control/.venv/Lib/site-packages" CACHE PATH "Ruckig package root")

add_library(xcore_sdk SHARED IMPORTED GLOBAL)
set_target_properties(xcore_sdk PROPERTIES
  IMPORTED_IMPLIB "${XCORE_ROOT}/lib/Windows/Release/64bit/xCoreSDK.lib"
  IMPORTED_LOCATION "${XCORE_ROOT}/lib/Windows/Release/64bit/xCoreSDK.dll"
)

add_library(cr35_controller_core STATIC
  src/dsac_action_adapter.cpp
  src/realtime_joint_driver.cpp
  src/shared_control.cpp
  src/ruckig_joint_trajectory.cpp
  src/safety_supervisor.cpp
)
add_library(cr35_ipc SHARED src/shared_memory_bridge.cpp)
target_include_directories(cr35_ipc PUBLIC include)
target_compile_definitions(cr35_ipc PRIVATE CR35_IPC_BUILD NOMINMAX WIN32_LEAN_AND_MEAN)
add_library(ruckig INTERFACE)
target_include_directories(ruckig INTERFACE "${RUCKIG_ROOT}/include")
target_link_libraries(ruckig INTERFACE "${RUCKIG_ROOT}/lib/ruckig.lib")
target_include_directories(cr35_controller_core PUBLIC
  include "${XCORE_ROOT}/include" "${XCORE_ROOT}/external"
  "${RUCKIG_ROOT}/include"
)
target_link_libraries(cr35_controller_core PUBLIC xcore_sdk ruckig cr35_ipc)
target_compile_definitions(cr35_controller_core PUBLIC _USE_MATH_DEFINES XCORESDK_DLL NOMINMAX)

add_executable(cr35_state_monitor src/cr35_state_monitor.cpp)
target_include_directories(cr35_state_monitor PRIVATE
  include
  "${XCORE_ROOT}/include"
  "${XCORE_ROOT}/external"
)
target_link_libraries(cr35_state_monitor PRIVATE xcore_sdk)
target_compile_definitions(cr35_state_monitor PRIVATE _USE_MATH_DEFINES)

add_executable(ruckig_joint_trajectory_test tests/ruckig_joint_trajectory_test.cpp)
target_include_directories(ruckig_joint_trajectory_test PRIVATE include)
target_link_libraries(ruckig_joint_trajectory_test PRIVATE cr35_controller_core)

add_library(cr35_sim SHARED src/simulation_api.cpp)
target_link_libraries(cr35_sim PRIVATE cr35_controller_core)
add_executable(controller_simulation tests/controller_simulation.cpp)
target_link_libraries(controller_simulation PRIVATE cr35_controller_core)
add_executable(cr35_ipc_simulation tests/ipc_simulation.cpp)
target_link_libraries(cr35_ipc_simulation PRIVATE cr35_controller_core)
add_executable(cr35_stop_replay tests/stop_replay.cpp)
target_link_libraries(cr35_stop_replay PRIVATE cr35_controller_core)
add_executable(async_pipeline_validation tests/async_pipeline_validation.cpp)
target_link_libraries(async_pipeline_validation PRIVATE cr35_controller_core)
add_test(NAME controller_cycle COMMAND controller_simulation)
set_tests_properties(controller_cycle PROPERTIES ENVIRONMENT "CR35_TEST_EARLY_RETURN=1")
add_test(NAME trajectory_10hz COMMAND ruckig_joint_trajectory_test)
add_test(NAME async_pipeline_validation COMMAND async_pipeline_validation
  "${CMAKE_CURRENT_BINARY_DIR}/async_pipeline_metrics.json")
set_tests_properties(async_pipeline_validation PROPERTIES TIMEOUT 30)
find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND AND WIN32)
  add_test(NAME windows_ipc COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../tools/validate_controller_ipc.py"
    --exe "$<TARGET_FILE:cr35_ipc_simulation>")
  set_tests_properties(windows_ipc PROPERTIES TIMEOUT 45)
endif()

foreach(app IN ITEMS cr35_state_monitor controller_simulation)
  add_custom_command(TARGET ${app} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${XCORE_ROOT}/lib/Windows/Release/64bit/xCoreSDK.dll"
      "$<TARGET_FILE_DIR:${app}>/xCoreSDK.dll"
  )
endforeach()
