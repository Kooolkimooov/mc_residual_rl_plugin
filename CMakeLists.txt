cmake_minimum_required(VERSION 3.22)
project(mc_residual_rl_plugin VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(mc_rtc REQUIRED)
find_package(eigen-quadprog REQUIRED)
find_package(sch-core REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
include(CTest)

# An observation source without a compute case is a build error, not a silent zero.
add_compile_options(-Werror=switch)

set(RESIDUAL_POLICY_EXPORT "${PROJECT_SOURCE_DIR}/exports/g1-52a2258-37kg-credit-walk-heading-s42-rerun-1999"
    CACHE PATH "mc_mjlab deploy export (deploy.json, deploy.h, policy.onnx) the plugin is built for; empty builds the core only")
set(RESIDUAL_POLICY_RLQP_ROOT "$ENV{HOME}/git/new-rl-qp-controller"
    CACHE PATH "Checkout of isri-aist/new-rl-qp-controller (inference wrapper and ONNX Runtime)")

add_library(residual_policy_core STATIC
  src/observation.cpp
  src/position_residual.cpp
  src/safety_filter.cpp
  src/closest_safe_filter.cpp
  src/mc_rtc_qp_filter.cpp
  src/provenance_check.cpp
  src/sha256.cpp)
target_include_directories(residual_policy_core PUBLIC src)
target_link_libraries(residual_policy_core PUBLIC mc_rtc::mc_control mc_rtc::mc_solver mc_rtc::mc_tasks
  eigen-quadprog::eigen-quadprog sch-core::sch-core OpenSSL::Crypto ${CMAKE_DL_LIBS})
set_target_properties(residual_policy_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
  # exported.h's compile-time checks on a small deploy.h in the exporter's format: the valid
  # one builds, and each broken one fails with its rule's message.
  function(export_check name break expect)
    add_executable(export_check_${name} EXCLUDE_FROM_ALL tests/export_check.cpp)
    target_include_directories(export_check_${name} PRIVATE src tests/export_fixture)
    target_compile_definitions(export_check_${name} PRIVATE FIXTURE_BREAK=${break})
    add_test(NAME export_check_${name}
      COMMAND "${CMAKE_COMMAND}" --build "${CMAKE_BINARY_DIR}" --target export_check_${name})
    if(expect)
      set_tests_properties(export_check_${name} PROPERTIES PASS_REGULAR_EXPRESSION "${expect}")
    endif()
  endfunction()
  export_check(valid 0 "")
  export_check(unknown_source 1 "real_root_acceleration[^ ]* is not a member of")
  export_check(frame_dim 2 "frame_dim differs from what its source computes")
  export_check(residual_offset 3 "residual offsets must be zero")
  export_check(action_order 4 "executed_residual must list the residual joints in action order")
  export_check(effort_limit 5 "joint_torque_fraction needs one positive effort limit per joint")

  add_executable(test_safety_filter tests/test_safety_filter.cpp)
  target_link_libraries(test_safety_filter PRIVATE residual_policy_core)
  add_test(NAME safety_filter COMMAND test_safety_filter)
endif()

if(NOT RESIDUAL_POLICY_EXPORT)
  message(STATUS "Building the core only. Set RESIDUAL_POLICY_EXPORT to build the ResidualPolicy plugin.")
  return()
endif()

set(DEPLOY_JSON "${RESIDUAL_POLICY_EXPORT}/deploy.json")
if(NOT EXISTS "${DEPLOY_JSON}")
  message(FATAL_ERROR "${RESIDUAL_POLICY_EXPORT} has no deploy.json; write one with mc_mjlab's scripts/export_policy.py")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${DEPLOY_JSON}")
file(READ "${DEPLOY_JSON}" DEPLOY)
string(JSON DEPLOY_FORMAT GET "${DEPLOY}" format_version)
if(NOT DEPLOY_FORMAT EQUAL 4)
  message(FATAL_ERROR "${DEPLOY_JSON} has format_version ${DEPLOY_FORMAT}, this plugin reads 4; re-export it")
endif()
string(JSON RESIDUAL_POLICY_MAIN_ROBOT GET "${DEPLOY}" robot mc_rtc_module)
string(JSON RESIDUAL_POLICY_BASE GET "${DEPLOY}" provenance base_controller_provenance controller_name)
string(JSON MODEL_FILE GET "${DEPLOY}" model file)
string(JSON MODEL_SHA256 GET "${DEPLOY}" model sha256)
file(SHA256 "${RESIDUAL_POLICY_EXPORT}/${MODEL_FILE}" MODEL_FILE_SHA256)
if(NOT MODEL_FILE_SHA256 STREQUAL MODEL_SHA256)
  message(FATAL_ERROR "${RESIDUAL_POLICY_EXPORT}/${MODEL_FILE} is not the model deploy.json was exported with")
endif()

# deploy.h is the export the plugin compiles; it must be the one written with this deploy.json.
set(DEPLOY_HEADER "${RESIDUAL_POLICY_EXPORT}/deploy.h")
if(NOT EXISTS "${DEPLOY_HEADER}")
  message(FATAL_ERROR "${RESIDUAL_POLICY_EXPORT} has no deploy.h; re-export it with mc_mjlab's scripts/export_policy.py")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${DEPLOY_HEADER}")
file(SHA256 "${DEPLOY_JSON}" DEPLOY_SHA256)
file(STRINGS "${DEPLOY_HEADER}" HEADER_DEPLOY_SHA256 REGEX "deploy_json_sha256\\[\\] = ")
string(REGEX MATCH "\"([0-9a-f]+)\"" HEADER_DEPLOY_SHA256 "${HEADER_DEPLOY_SHA256}")
if(NOT CMAKE_MATCH_1 STREQUAL DEPLOY_SHA256)
  message(FATAL_ERROR "${DEPLOY_HEADER} was not written with this deploy.json; re-export both together")
endif()

# mc_mjlab versions can use different enclosing namespaces for the exported constants.
# Adapt the declaration in a build-local copy, leaving the original export untouched.
file(READ "${DEPLOY_HEADER}" header)
string(REGEX REPLACE "(^|\n)namespace [A-Za-z_][A-Za-z_0-9]*::exported"
  "\\1namespace residual_policy::exported" header "${header}")
set(EXPORT_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(CONFIGURE OUTPUT "${EXPORT_INCLUDE_DIR}/deploy.h" CONTENT "@header@" @ONLY)
add_library(residual_policy_export INTERFACE)
target_include_directories(residual_policy_export INTERFACE "${EXPORT_INCLUDE_DIR}")
target_compile_definitions(residual_policy_export INTERFACE RESIDUAL_POLICY_EXPORT_DIR="${RESIDUAL_POLICY_EXPORT}")
message(STATUS "ResidualPolicy for ${RESIDUAL_POLICY_EXPORT}: ${RESIDUAL_POLICY_BASE} on ${RESIDUAL_POLICY_MAIN_ROBOT}")

# RL-QP's inference wrapper, compiled as is, and the ONNX Runtime it ships. Not cached,
# so a new RESIDUAL_POLICY_RLQP_ROOT takes effect on the next configure.
set(RLQP_SOURCE "${RESIDUAL_POLICY_RLQP_ROOT}/src/policy/RLPolicyInterface.cpp")
if(NOT EXISTS "${RLQP_SOURCE}")
  message(FATAL_ERROR "Set RESIDUAL_POLICY_RLQP_ROOT to a new-rl-qp-controller checkout (see README)")
endif()
set(ORT_ROOT "${RESIDUAL_POLICY_RLQP_ROOT}/ext/onnxruntime")
find_path(ORT_INCLUDE onnxruntime_cxx_api.h PATHS "${ORT_ROOT}/include" NO_DEFAULT_PATH NO_CACHE REQUIRED)
find_library(ORT_LIBRARY NAMES onnxruntime PATHS "${ORT_ROOT}/lib" NO_DEFAULT_PATH NO_CACHE REQUIRED)

add_library(residual_policy_inference STATIC src/onnx_policy.cpp "${RLQP_SOURCE}")
target_include_directories(residual_policy_inference PUBLIC src)
target_include_directories(residual_policy_inference SYSTEM PRIVATE "${RESIDUAL_POLICY_RLQP_ROOT}/include" "${ORT_INCLUDE}")
target_link_libraries(residual_policy_inference PUBLIC residual_policy_core mc_rtc::mc_rtc_utils PRIVATE "${ORT_LIBRARY}")
set_target_properties(residual_policy_inference PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The plugin loader dlopens every library in a plugin path, so the plugin gets a
# directory of its own. Its default configuration sits in etc/ next to it, in the build
# and in the install (add_plugin installs only the library).
set(PLUGIN_DIR "${CMAKE_BINARY_DIR}/plugins")
add_plugin(ResidualPolicy src/plugin.cpp src/plugin.h)
target_link_libraries(ResidualPolicy PRIVATE residual_policy_inference residual_policy_export)
# The installed plugin keeps the runtime path to ONNX Runtime in the RL-QP checkout.
set_target_properties(ResidualPolicy PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${PLUGIN_DIR}"
  INSTALL_RPATH_USE_LINK_PATH TRUE)
configure_file(etc/ResidualPolicy.in.yaml "${PLUGIN_DIR}/etc/ResidualPolicy.yaml" COPYONLY)
install(FILES "${PLUGIN_DIR}/etc/ResidualPolicy.yaml" DESTINATION "${MC_PLUGINS_RUNTIME_INSTALL_PREFIX}/etc")

if(BUILD_TESTING AND EXISTS "${RESIDUAL_POLICY_EXPORT}/trace.json")
  add_executable(test_policy tests/test_policy.cpp)
  target_link_libraries(test_policy PRIVATE residual_policy_inference residual_policy_export)
  add_test(NAME policy_parity COMMAND test_policy "${RESIDUAL_POLICY_EXPORT}/trace.json")
endif()

if(BUILD_TESTING AND RESIDUAL_POLICY_MAIN_ROBOT MATCHES "G1")
  include(tests/g1.cmake)
endif()
