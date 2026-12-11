cmake_minimum_required(VERSION 3.8)
project(sway_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(action_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/Grasp.action"
  "action/Place.action"
  "action/Nudge.action"
  "action/LookCloser.action"
  "srv/Hold.srv"
  DEPENDENCIES geometry_msgs action_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
