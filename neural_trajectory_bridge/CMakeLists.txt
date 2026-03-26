cmake_minimum_required(VERSION 3.8)
project(neural_trajectory_bridge)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ROS 2 Dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(controller_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(realtime_tools REQUIRED)
find_package(std_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)

# Find the ONNX Runtime system library (installed via apt)
find_library(ONNXRUNTIME_LIB onnxruntime REQUIRED)

# Compile the C++ Controller into a shared library
add_library(${PROJECT_NAME} SHARED
  src/neural_upscaler_controller.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE include)

# Link the ROS 2 dependencies
ament_target_dependencies(${PROJECT_NAME}
  rclcpp
  controller_interface
  pluginlib
  hardware_interface
  realtime_tools
  std_msgs
  ament_index_cpp
)

# Link the ONNX Runtime library
target_link_libraries(${PROJECT_NAME} ${ONNXRUNTIME_LIB})

# Export the plugin XML
pluginlib_export_plugin_description_file(controller_interface neural_upscaler_plugin.xml)

# Install the binaries
install(
  TARGETS ${PROJECT_NAME}
  DESTINATION lib
)

# Install the headers and the model directory!
install(
  DIRECTORY include/ model
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()