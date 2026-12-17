cmake_minimum_required(VERSION 3.20)
project(cr35_jerk_sweep LANGUAGES CXX)
set(RUCKIG_ROOT "D:/code/motion_control/.venv/Lib/site-packages" CACHE PATH "Ruckig 0.15.3")
set(ctrl "${CMAKE_CURRENT_SOURCE_DIR}/../..")
add_library(checks STATIC "${ctrl}/src/dsac_action_adapter.cpp" "${ctrl}/src/safety_supervisor.cpp"
                          "${ctrl}/src/ruckig_joint_trajectory.cpp")
target_include_directories(checks PUBLIC "${ctrl}/include" "${ctrl}/../xCoreSDK-CPP/external" "${RUCKIG_ROOT}/include")
target_compile_definitions(checks PUBLIC _USE_MATH_DEFINES NOMINMAX)
target_compile_features(checks PUBLIC cxx_std_17)
target_link_libraries(checks PUBLIC "${RUCKIG_ROOT}/lib/ruckig.lib")
# Keep the archived source and its original binary untouched. Generate one common
# source in the build directory. The same two roundoff guards apply to all groups.
set(src "${ctrl}/terminal/terminal_controller.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
file(READ "${src}" content)
set(original "const RuckigLimits limits{filled(1.),filled(2.),filled(10.)};")
string(FIND "${content}" "${original}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "Expected frozen v5 terminal controller")
endif()
string(REPLACE "${original}" "const RuckigLimits limits{filled(1.),filled(2.),filled(JERK_LIMIT)};" varied "${content}")
# A floating endpoint a few ulps above the grid can still return the last
# acceleration plateau at the final sample of a second-order stop.
set(guard [=[
    if (kind!=Segment::Track && i+1==n && out.time<duration && duration-out.time<=1.e-12) {
      std::size_t section=0;
      out.trajectory.at_time(duration,out.new_position,out.new_velocity,
          out.new_acceleration,out.new_jerk,section);
    }
    RuckigSample next{]=])
string(REPLACE "    RuckigSample next{" "${guard}" varied "${varied}")
# Match a saturated acceleration from the preceding segment within 1e-12.
# Reject larger excesses and clamp only this tiny numerical overshoot.
set(boundary [=[
    double normalized[18];
    std::copy_n(x,18,normalized);
    for (int i=12;i<18;++i)
      if (std::abs(normalized[i])>2. && std::abs(normalized[i])-2.<=1.e-12)
        normalized[i]=std::copysign(2.,normalized[i]);
    x=normalized;
    Map<const Vec> current(x);]=])
string(REPLACE "    Map<const Vec> current(x);" "${boundary}" varied "${varied}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/sweep.cpp" "#include <limits>\n${varied}\nextern \"C\" __declspec(dllexport) double jerk_limit(){return limits.max_jerk_rad_s3[0];}\n")
function(add_group group value)
  add_library(jerk_${group} SHARED "${CMAKE_CURRENT_BINARY_DIR}/sweep.cpp")
  target_compile_definitions(jerk_${group} PRIVATE "JERK_LIMIT=${value}")
  target_link_libraries(jerk_${group} PRIVATE checks)
endfunction()
add_group(A 10.)
add_group(B 20.)
add_group(C 30.)
add_group(D 50.)
add_group(E 100.)
add_group(F "std::numeric_limits<double>::infinity()")
