# Bundled planning inputs that the TFv6 vision-only model needs each tick.
# Produced by the upstream route node (already in ego frame).

std_msgs/Header header

# Three target points in the ego frame:
#   x = forward of the rear axle [m]
#   y = left of the rear axle    [m]
#   z is unused.
geometry_msgs/Point32 target_point_previous
geometry_msgs/Point32 target_point
geometry_msgs/Point32 target_point_next

# CARLA RoadOption for the current and the following target point.
#   1=LEFT, 2=RIGHT, 3=STRAIGHT, 4=LANEFOLLOW, 5=CHANGELANELEFT, 6=CHANGELANERIGHT
uint8 command
uint8 next_command
