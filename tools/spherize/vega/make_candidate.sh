#!/bin/bash
# The Vega 1 Pro candidate cover.   make_candidate.sh OUT.urdf
PY=/Users/tlp/Documents/GitHub/NQR/.pixi/envs/nhpn-ik/bin/python
cd "$(dirname "$0")"
D=""
for s in L R; do
  for l in robotiq_85_left_finger_tip_link robotiq_85_right_finger_tip_link robotiq_85_left_finger_link robotiq_85_right_finger_link \
           robotiq_85_left_inner_knuckle_link robotiq_85_right_inner_knuckle_link robotiq_85_left_knuckle_link robotiq_85_right_knuckle_link; do D="$D ${s}_$l=6"; done
  D="$D ${s}_robotiq_85_base_link=8 ${s}_arm_l8=8 ${s}_arm_l7=8 ${s}_arm_l6=8 ${s}_arm_l5=10 ${s}_arm_l4=12 ${s}_arm_l3=12 ${s}_arm_l2=12 ${s}_arm_l1=15"
  D="$D ${s}_wheel_l1=15 ${s}_wheel_l2=10 ${s}_base_cam=8"
done
D="$D B_wheel_l1=15 B_wheel_l2=10 F_base_cam=8 B_base_cam=8 front_lidar=10 back_lidar=10 base=15 torso_l1=20 torso_l2=20 torso_l3=15 head_l3=15"
# default delta 12 mm, radius pad 1 mm, cover targets every 3 mm
$PY respherize.py template.urdf "$1" 12 $D --pad=1 --spacing=3
