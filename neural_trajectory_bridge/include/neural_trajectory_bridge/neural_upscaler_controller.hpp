#ifndef NEURAL_TRAJECTORY_BRIDGE__NEURAL_UPSCALER_CONTROLLER_HPP_
#define NEURAL_TRAJECTORY_BRIDGE__NEURAL_UPSCALER_CONTROLLER_HPP_

#include <memory>
#include <string>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "rclcpp/rclcpp.hpp"
#include "realtime_tools/realtime_buffer.h"
#include "std_msgs/msg/float64_multi_array.hpp"
#include <onnxruntime_cxx_api.h>

namespace neural_trajectory_bridge
{

// The SpatialTrajectory structure holds the 4 spatial waypoints for both joints
struct SpatialTrajectory {
  double start[2];
  double w1[2];
  double w2[2];
  double target[2];
  double start_time;
  double duration;
};

class NeuralUpscalerController : public controller_interface::ControllerInterface
{
public:
  NeuralUpscalerController() = default;

  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;

  controller_interface::CallbackReturn on_init() override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::return_type update(const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  // THREAD A: Neural Network Inference (Non-Real-Time)
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr target_subscriber_;
  void target_callback(const std_msgs::msg::Float64MultiArray::SharedPtr msg);

  // ONNX Runtime objects
  Ort::Env ort_env_{ORT_LOGGING_LEVEL_WARNING, "NeuralUpscaler"};
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo memory_info_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  
  // Pre-allocated buffers
  std::vector<float> input_data_;
  std::vector<float> output_data_;
  std::unique_ptr<Ort::Value> input_tensor_;
  std::unique_ptr<Ort::Value> output_tensor_;

  realtime_tools::RealtimeBuffer<SpatialTrajectory> trajectory_buffer_;

  // THREAD B: The Hard Real-Time control loop (Runs at 100Hz+)
  std::vector<std::string> joint_names_;
  double internal_time_;
};

}  // namespace neural_trajectory_bridge

#endif  // NEURAL_TRAJECTORY_BRIDGE__NEURAL_UPSCALER_CONTROLLER_HPP_