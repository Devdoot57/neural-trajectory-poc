#include "neural_trajectory_bridge/neural_upscaler_controller.hpp"

#include <cmath>
#include <algorithm>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace neural_trajectory_bridge
{

controller_interface::CallbackReturn NeuralUpscalerController::on_init()
{
  joint_names_ = {"shoulder_joint", "elbow_joint"};
  internal_time_ = 0.0;

  // Initialize buffer with zeros
  SpatialTrajectory init_traj = {};
  trajectory_buffer_.initRT(init_traj);

  // ONNX memory: [start_1, start_2, target_1, target_2, obs_x, obs_y] -> [w1_1, w1_2, w2_1, w2_2]
  input_data_.resize(6, 0.0f);
  output_data_.resize(4, 0.0f);

  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration NeuralUpscalerController::command_interface_configuration() const
{
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & joint : joint_names_) {
    config.names.push_back(joint + "/" + hardware_interface::HW_IF_POSITION);
  }
  return config;
}

controller_interface::InterfaceConfiguration NeuralUpscalerController::state_interface_configuration() const
{
  return controller_interface::InterfaceConfiguration{
    controller_interface::interface_configuration_type::NONE};
}

controller_interface::CallbackReturn NeuralUpscalerController::on_configure(const rclcpp_lifecycle::State &)
{
  target_subscriber_ = get_node()->create_subscription<std_msgs::msg::Float64MultiArray>(
    "~/target_waypoints", 10,
    std::bind(&NeuralUpscalerController::target_callback, this, std::placeholders::_1));

  // Load the new spatial planner model
  std::string pkg_share = ament_index_cpp::get_package_share_directory("neural_trajectory_bridge");
  std::string model_path = pkg_share + "/model/waypoint_planner.onnx";
  
  RCLCPP_INFO(get_node()->get_logger(), "Loading ONNX model from: %s", model_path.c_str());
  
  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(1); 
  session_ = std::make_unique<Ort::Session>(ort_env_, model_path.c_str(), session_options);

  // Bind ONNX Tensors
  std::vector<int64_t> input_shape = {1, 6};
  input_tensor_ = std::make_unique<Ort::Value>(
    Ort::Value::CreateTensor<float>(memory_info_, input_data_.data(), input_data_.size(), input_shape.data(), input_shape.size()));

  std::vector<int64_t> output_shape = {1, 4};
  output_tensor_ = std::make_unique<Ort::Value>(
    Ort::Value::CreateTensor<float>(memory_info_, output_data_.data(), output_data_.size(), output_shape.data(), output_shape.size()));

  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn NeuralUpscalerController::on_activate(const rclcpp_lifecycle::State &)
{
  internal_time_ = 0.0;
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn NeuralUpscalerController::on_deactivate(const rclcpp_lifecycle::State &)
{
  return controller_interface::CallbackReturn::SUCCESS;
}

// Catmull-Rom Spline Interpolator
double catmull_rom(double p0, double p1, double p2, double p3, double t) {
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t);
}

// Shortest-path angular difference
double shortest_angular_distance(double from, double to) {
  double delta = to - from;
  while (delta > M_PI) delta -= 2.0 * M_PI;
  while (delta < -M_PI) delta += 2.0 * M_PI;
  return delta;
}

// THREAD A: Neural Network Inference (Non-Real-Time)
void NeuralUpscalerController::target_callback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
{
  if (msg->data.size() != 3) {
    RCLCPP_WARN(get_node()->get_logger(), "Expected 3 values: [j1_target, j2_target, time]");
    return;
  }

  auto current_traj = *(trajectory_buffer_.readFromNonRT());
  SpatialTrajectory new_traj = {};
  new_traj.start_time = internal_time_;
  new_traj.duration = msg->data[2];

  double tau = 0.0;
  if (current_traj.duration > 0.001) {
    tau = std::clamp((internal_time_ - current_traj.start_time) / current_traj.duration, 0.0, 1.0);
  }

  for (int i = 0; i < 2; ++i) {
    double p0 = current_traj.start[i]; 
    double p1 = current_traj.w1[i];
    double p2 = current_traj.w2[i];    
    double p3 = current_traj.target[i];
    
    double p_minus1 = 2 * p0 - p1;       
    double p_four = 2 * p3 - p2;

    double q_start = 0.0;
    if (tau <= 0.333333) {
        q_start = catmull_rom(p_minus1, p0, p1, p2, tau * 3.0);
    }
    else if (tau <= 0.666667) {
        q_start = catmull_rom(p0, p1, p2, p3, (tau - 0.333333) * 3.0);
    }
    else {
        q_start = catmull_rom(p1, p2, p3, p_four, (tau - 0.666667) * 3.0);
    }

    new_traj.start[i] = q_start;
    new_traj.target[i] = msg->data[i];
  }

  // Load the input Tensor
  input_data_[0] = static_cast<float>(new_traj.start[0]);
  input_data_[1] = static_cast<float>(new_traj.start[1]);
  input_data_[2] = static_cast<float>(new_traj.target[0]);
  input_data_[3] = static_cast<float>(new_traj.target[1]);
  input_data_[4] = 0.5f; // Hardcoded obstacle X from URDF (For now)
  input_data_[5] = 0.5f; // Hardcoded obstacle Y from URDF (For now)

  const char* input_names[] = {"spatial_state"};
  const char* output_names[] = {"waypoints"};

  session_->Run(Ort::RunOptions{nullptr}, input_names, input_tensor_.get(), 1, output_names, output_tensor_.get(), 1);

  // Update wayoints in the new trajectory
  new_traj.w1[0] = output_data_[0];
  new_traj.w1[1] = output_data_[1];
  new_traj.w2[0] = output_data_[2];
  new_traj.w2[1] = output_data_[3];

  trajectory_buffer_.writeFromNonRT(new_traj);
  RCLCPP_INFO(get_node()->get_logger(), "AI generated safe via-points. Pushing to Hardware loop.");
}


// THREAD B: The Hard Real-Time control loop (Runs at 100Hz+)
controller_interface::return_type NeuralUpscalerController::update(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & period)
{
  internal_time_ += period.seconds();

  auto active_traj = *(trajectory_buffer_.readFromRT());

  double tau = 0.0;
  if (active_traj.duration > 0.001) {
    tau = std::clamp((internal_time_ - active_traj.start_time) / active_traj.duration, 0.0, 1.0);
  }

  for (size_t i = 0; i < 2; ++i) {
    double p0 = active_traj.start[i];
    
    double p1 = p0 + shortest_angular_distance(p0, active_traj.w1[i]);
    double p2 = p1 + shortest_angular_distance(p1, active_traj.w2[i]);
    double p3 = p2 + shortest_angular_distance(p2, active_traj.target[i]);

    // To ensure smooth starting and ending velocities
    double p_minus1 = 2 * p0 - p1;
    double p_four   = 2 * p3 - p2;

    double target_pos = 0.0;

    if (tau <= 0.333333) {
        double local_t = tau * 3.0;
        target_pos = catmull_rom(p_minus1, p0, p1, p2, local_t);
    }
    else if (tau <= 0.666667) {
        double local_t = (tau - 0.333333) * 3.0;
        target_pos = catmull_rom(p0, p1, p2, p3, local_t);
    }
    else {
        double local_t = (tau - 0.666667) * 3.0;
        target_pos = catmull_rom(p1, p2, p3, p_four, local_t);
    }

    command_interfaces_[i].set_value(target_pos);
  }

  return controller_interface::return_type::OK;
}

}  // namespace neural_trajectory_bridge

PLUGINLIB_EXPORT_CLASS(
  neural_trajectory_bridge::NeuralUpscalerController, controller_interface::ControllerInterface)