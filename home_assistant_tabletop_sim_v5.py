import os
os.environ["MUJOCO_GL"] = "egl"

import math
import numpy as np
import mujoco
import mediapy as media

XML_TABLETOP_V5 = """
<mujoco model="home_assistant_tabletop_v5">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" noslip_iterations="3"/>

  <visual>
    <map znear="0.05" zfar="30.0"/>
    <quality shadowsize="4096"/>
  </visual>

  <default>
    <joint damping="1.5" armature="0.05"/>
    <geom friction="1.0 0.02 0.01" solref="0.01 1" solimp="0.9 0.95 0.001"/>
    <default class="damiao_joint">
      <joint damping="2.0" armature="0.08"/>
    </default>
    <default class="feetech_joint">
      <joint damping="0.5" armature="0.015"/>
    </default>
  </default>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.86 0.90 0.95" rgb2="0.22 0.27 0.32" width="512" height="512"/>
    <material name="floor_mat" rgba="0.88 0.89 0.91 1" reflectance="0.05"/>
    <material name="damiao_blue" rgba="0.12 0.42 0.82 1"/>
    <material name="carbon_black" rgba="0.16 0.18 0.20 1"/>
    <material name="so101_orange" rgba="0.92 0.45 0.12 1"/>
    <material name="gripper_gray" rgba="0.40 0.43 0.47 1"/>
    <material name="wood_table" rgba="0.76 0.56 0.36 1"/>
    <material name="cup_red" rgba="0.85 0.18 0.18 1"/>
    <material name="cloth_blue" rgba="0.20 0.72 0.92 1"/>
  </asset>

  <worldbody>
    <light pos="0.5 -0.8 3.2" dir="-0.15 0.25 -0.95" directional="true"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="floor_mat"/>

    <camera name="observer_cam" pos="1.55 -1.35 1.35" xyaxes="0.65 0.76 0 -0.26 0.22 0.94" fovy="50"/>

    <!-- ==================== 1. 家庭餐桌 (桌面高度 0.75m, 前沿 x = 0.46m) ==================== -->
    <body name="dining_table" pos="0.86 0 0">
      <geom name="table_top" type="box" pos="0 0 0.735" size="0.40 0.65 0.015" material="wood_table"/>
      <geom name="leg_fl" type="cylinder" pos="-0.35 0.58 0.36" size="0.022 0.36" material="carbon_black"/>
      <geom name="leg_fr" type="cylinder" pos="-0.35 -0.58 0.36" size="0.022 0.36" material="carbon_black"/>
      <geom name="leg_bl" type="cylinder" pos="0.35 0.58 0.36" size="0.022 0.36" material="carbon_black"/>
      <geom name="leg_br" type="cylinder" pos="0.35 -0.58 0.36" size="0.022 0.36" material="carbon_black"/>
    </body>

    <!-- ==================== 2. 可抓取防滑水杯 (x=0.58, y=-0.22, 桌面 z=0.751) ==================== -->
    <body name="water_cup" pos="0.58 -0.22 0.806">
      <freejoint name="cup_freejoint"/>
      <inertial pos="0 0 -0.01" mass="0.32" diaginertia="0.0004 0.0004 0.0002"/>
      <geom name="cup_geom" type="cylinder" size="0.032 0.055" friction="1.5 0.02 0.01" material="cup_red"/>
      <geom name="cup_band" type="cylinder" pos="0 0 0.01" size="0.0325 0.012" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>
      <site name="cup_grasp_site" pos="0 0 0.005" size="0.01" rgba="1 1 0 0.8"/>
    </body>

    <!-- ==================== 3. 柔性折叠抹布 (x=0.58, y=+0.20, 桌面 z=0.751) ==================== -->
    <body name="cleaning_cloth" pos="0.58 0.20 0.756">
      <freejoint name="cloth_freejoint"/>
      <inertial pos="0 0 0" mass="0.08" diaginertia="0.0002 0.0002 0.0004"/>
      <geom name="cloth_center" type="box" size="0.045 0.065 0.004" friction="0.45 0.01 0.005" material="cloth_blue"/>
      <site name="cloth_wipe_site" pos="0 0 0.005" size="0.01" rgba="0 1 1 0.8"/>
      <body name="cloth_flap_f" pos="0.045 0 0">
        <joint name="cloth_hinge_f" type="hinge" axis="0 1 0" range="-0.8 0.8" damping="0.05" stiffness="0.02"/>
        <inertial pos="0.022 0 0" mass="0.03" diaginertia="0.00005 0.00005 0.0001"/>
        <geom type="box" pos="0.022 0 0" size="0.022 0.065 0.0035" friction="0.45 0.01 0.005" material="cloth_blue"/>
      </body>
      <body name="cloth_flap_b" pos="-0.045 0 0">
        <joint name="cloth_hinge_b" type="hinge" axis="0 1 0" range="-0.8 0.8" damping="0.05" stiffness="0.02"/>
        <inertial pos="-0.022 0 0" mass="0.03" diaginertia="0.00005 0.00005 0.0001"/>
        <geom type="box" pos="-0.022 0 0" size="0.022 0.065 0.0035" friction="0.45 0.01 0.005" material="cloth_blue"/>
      </body>
    </body>

    <!-- ==================== 4. 轮式移动底盘 (精确贴地零悬空: 轮半径0.10, 轮心z=-0.02 => chassis pos z=0.12 修正为 wheel z=0.10) ==================== -->
    <body name="chassis" pos="0.14 0 0.12">
      <freejoint name="root_free"/>
      <inertial pos="0 0 -0.02" mass="18.0" diaginertia="0.50 0.50 0.70"/>
      <geom name="chassis_body" type="cylinder" size="0.27 0.08" material="carbon_black"/>

      <body name="left_wheel" pos="0 0.25 -0.02">
        <joint name="left_wheel_joint" type="hinge" axis="0 1 0" damping="0.5"/>
        <geom type="cylinder" size="0.10 0.025" euler="1.5708 0 0" rgba="0.08 0.08 0.08 1"/>
      </body>
      <body name="right_wheel" pos="0 -0.25 -0.02">
        <joint name="right_wheel_joint" type="hinge" axis="0 1 0" damping="0.5"/>
        <geom type="cylinder" size="0.10 0.025" euler="1.5708 0 0" rgba="0.08 0.08 0.08 1"/>
      </body>
      <geom name="front_caster" type="sphere" pos="0.21 0 -0.07" size="0.05" friction="0.02 0.001 0.001" rgba="0.5 0.5 0.5 1"/>
      <geom name="rear_caster" type="sphere" pos="-0.21 0 -0.07" size="0.05" friction="0.02 0.001 0.001" rgba="0.5 0.5 0.5 1"/>

      <!-- ==================== 5. 双层对称 Z 字形垂直升降躯干 ==================== -->
      <body name="lower_link" pos="0 0 0.10">
        <inertial pos="0 0 0.225" mass="1.0" diaginertia="0.025 0.025 0.01"/>
        <joint name="z_lift_motor" type="hinge" axis="0 1 0" range="-1.15 0.0"/>
        <geom type="box" pos="0 0.09 0.225" size="0.015 0.015 0.225" material="damiao_blue"/>
        <geom type="box" pos="0 -0.09 0.225" size="0.015 0.015 0.225" material="damiao_blue"/>
        <geom type="capsule" fromto="-0.07 0.09 0 -0.07 0.09 0.45" size="0.01" rgba="0.65 0.68 0.72 1"/>
        <geom type="capsule" fromto="-0.07 -0.09 0 -0.07 -0.09 0.45" size="0.01" rgba="0.65 0.68 0.72 1"/>

        <body name="upper_link" pos="0 0 0.45">
          <inertial pos="0 0 0.225" mass="0.9" diaginertia="0.022 0.022 0.01"/>
          <joint name="z_elbow_sync" type="hinge" axis="0 1 0" range="0.0 2.30"/>
          <geom type="box" pos="0 0.09 0.225" size="0.015 0.015 0.225" material="damiao_blue"/>
          <geom type="box" pos="0 -0.09 0.225" size="0.015 0.015 0.225" material="damiao_blue"/>
          <geom type="capsule" fromto="0.07 0.09 0 0.07 0.09 0.45" size="0.01" rgba="0.65 0.68 0.72 1"/>
          <geom type="capsule" fromto="0.07 -0.09 0 0.07 -0.09 0.45" size="0.01" rgba="0.65 0.68 0.72 1"/>

          <!-- ==================== 6. 顶部肩部平台与低头俯视头部 ==================== -->
          <body name="torso_platform" pos="0 0 0.45">
            <inertial pos="0 0 0.15" mass="3.5" diaginertia="0.10 0.10 0.08"/>
            <joint name="torso_level_joint" type="hinge" axis="0 1 0" range="-1.2 0.0"/>
            <geom name="shoulder_bar" type="box" pos="0 0 0.14" size="0.08 0.21 0.14" material="carbon_black"/>

            <!-- 头部俯视 31.5 度，完整框住整张桌面 -->
            <body name="head" pos="0.04 0 0.34" euler="0 0.55 0">
              <geom type="box" size="0.065 0.085 0.055" rgba="0.92 0.94 0.96 1"/>
              <geom type="box" pos="0.065 0 0" size="0.008 0.05 0.015" rgba="0.1 0.1 0.1 1"/>
              <camera name="head_camera" pos="0.08 0 0" euler="0 -1.5708 -1.5708" fovy="68"/>
            </body>

            <!-- ==================== 7A. 左臂 (擦拭抹布) ==================== -->
            <body name="L_shoulder_base" pos="0 0.22 0.22">
              <inertial pos="0 0.03 0" mass="0.6" diaginertia="0.002 0.002 0.002"/>
              <geom type="cylinder" size="0.045 0.03" euler="1.5708 0 0" material="damiao_blue"/>
              <joint name="L_j1_shoulder_pitch" class="damiao_joint" type="hinge" axis="0 1 0" range="-2.5 1.5"/>

              <body name="L_upper_arm" pos="0 0.05 0">
                <inertial pos="0 0 -0.14" mass="0.7" diaginertia="0.008 0.008 0.002"/>
                <joint name="L_j2_shoulder_roll" class="damiao_joint" type="hinge" axis="1 0 0" range="-0.4 2.2"/>
                <geom type="cylinder" size="0.042 0.028" euler="0 1.5708 0" material="damiao_blue"/>
                <geom type="capsule" fromto="0 0 0 0 0 -0.28" size="0.024" material="carbon_black"/>

                <body name="L_elbow" pos="0 0 -0.28">
                  <inertial pos="0 0 -0.08" mass="0.45" diaginertia="0.003 0.003 0.001"/>
                  <joint name="L_j3_elbow_pitch" class="damiao_joint" type="hinge" axis="0 1 0" range="-2.5 0.1"/>
                  <geom type="cylinder" size="0.036 0.025" euler="1.5708 0 0" material="damiao_blue"/>
                  <geom type="capsule" fromto="0 0 0 0 0 -0.14" size="0.020" material="carbon_black"/>

                  <body name="L_wrist_roll_link" pos="0 0 -0.14">
                    <inertial pos="0 0 -0.05" mass="0.12" diaginertia="0.0005 0.0005 0.0005"/>
                    <joint name="L_j4_wrist_roll" class="feetech_joint" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                    <geom type="box" pos="0 0 -0.04" size="0.022 0.018 0.035" material="so101_orange"/>

                    <body name="L_wrist_pitch_link" pos="0 0 -0.08">
                      <inertial pos="0 0 -0.03" mass="0.10" diaginertia="0.0004 0.0004 0.0004"/>
                      <joint name="L_j5_wrist_pitch" class="feetech_joint" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
                      <geom type="box" pos="0 0 -0.025" size="0.020 0.022 0.025" material="so101_orange"/>

                      <body name="L_gripper_base" pos="0 0 -0.055">
                        <inertial pos="0 0 -0.03" mass="0.12" diaginertia="0.0004 0.0004 0.0004"/>
                        <joint name="L_j6_wrist_yaw" class="feetech_joint" type="hinge" axis="1 0 0" range="-1.8 1.8"/>
                        <geom type="box" pos="0 0 -0.02" size="0.024 0.028 0.02" material="so101_orange"/>
                        <site name="L_ee_site" pos="0 0 -0.075" size="0.012" rgba="0 1 0 0.8"/>

                        <body name="L_finger_left" pos="0 0.015 -0.04">
                          <joint name="L_gripper_joint" class="feetech_joint" type="slide" axis="0 1 0" range="0.0 0.032"/>
                          <geom type="box" pos="0 0 -0.035" size="0.014 0.004 0.035" material="gripper_gray"/>
                        </body>
                        <body name="L_finger_right" pos="0 -0.015 -0.04">
                          <joint name="L_gripper_mirror" class="feetech_joint" type="slide" axis="0 -1 0" range="0.0 0.032"/>
                          <geom type="box" pos="0 0 -0.035" size="0.014 0.004 0.035" material="gripper_gray"/>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>

            <!-- ==================== 7B. 右臂 (抓取端起水杯) ==================== -->
            <body name="R_shoulder_base" pos="0 -0.22 0.22">
              <inertial pos="0 -0.03 0" mass="0.6" diaginertia="0.002 0.002 0.002"/>
              <geom type="cylinder" size="0.045 0.03" euler="1.5708 0 0" material="damiao_blue"/>
              <joint name="R_j1_shoulder_pitch" class="damiao_joint" type="hinge" axis="0 1 0" range="-2.5 1.5"/>

              <body name="R_upper_arm" pos="0 -0.05 0">
                <inertial pos="0 0 -0.14" mass="0.7" diaginertia="0.008 0.008 0.002"/>
                <joint name="R_j2_shoulder_roll" class="damiao_joint" type="hinge" axis="1 0 0" range="-2.2 0.4"/>
                <geom type="cylinder" size="0.042 0.028" euler="0 1.5708 0" material="damiao_blue"/>
                <geom type="capsule" fromto="0 0 0 0 0 -0.28" size="0.024" material="carbon_black"/>

                <body name="R_elbow" pos="0 0 -0.28">
                  <inertial pos="0 0 -0.08" mass="0.45" diaginertia="0.003 0.003 0.001"/>
                  <joint name="R_j3_elbow_pitch" class="damiao_joint" type="hinge" axis="0 1 0" range="-2.5 0.1"/>
                  <geom type="cylinder" size="0.036 0.025" euler="1.5708 0 0" material="damiao_blue"/>
                  <geom type="capsule" fromto="0 0 0 0 0 -0.14" size="0.020" material="carbon_black"/>

                  <body name="R_wrist_roll_link" pos="0 0 -0.14">
                    <inertial pos="0 0 -0.05" mass="0.12" diaginertia="0.0005 0.0005 0.0005"/>
                    <joint name="R_j4_wrist_roll" class="feetech_joint" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                    <geom type="box" pos="0 0 -0.04" size="0.022 0.018 0.035" material="so101_orange"/>

                    <body name="R_wrist_pitch_link" pos="0 0 -0.08">
                      <inertial pos="0 0 -0.03" mass="0.10" diaginertia="0.0004 0.0004 0.0004"/>
                      <joint name="R_j5_wrist_pitch" class="feetech_joint" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
                      <geom type="box" pos="0 0 -0.025" size="0.020 0.022 0.025" material="so101_orange"/>

                      <body name="R_gripper_base" pos="0 0 -0.055">
                        <inertial pos="0 0 -0.03" mass="0.12" diaginertia="0.0004 0.0004 0.0004"/>
                        <joint name="R_j6_wrist_yaw" class="feetech_joint" type="hinge" axis="1 0 0" range="-1.8 1.8"/>
                        <geom type="box" pos="0 0 -0.02" size="0.024 0.028 0.02" material="so101_orange"/>
                        <site name="R_ee_site" pos="0 0 -0.075" size="0.012" rgba="1 0 0 0.8"/>

                        <body name="R_finger_left" pos="0 0.015 -0.04">
                          <joint name="R_gripper_joint" class="feetech_joint" type="slide" axis="0 1 0" range="0.0 0.032"/>
                          <geom type="box" pos="0 0 -0.035" size="0.014 0.004 0.035" friction="1.8 0.02 0.01" material="gripper_gray"/>
                        </body>
                        <body name="R_finger_right" pos="0 -0.015 -0.04">
                          <joint name="R_gripper_mirror" class="feetech_joint" type="slide" axis="0 -1 0" range="0.0 0.032"/>
                          <geom type="box" pos="0 0 -0.035" size="0.014 0.004 0.035" friction="1.8 0.02 0.01" material="gripper_gray"/>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>

          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <equality>
    <joint joint1="z_elbow_sync" joint2="z_lift_motor" polycoef="0 -2 0 0 0" solref="0.002 1"/>
    <joint joint1="torso_level_joint" joint2="z_lift_motor" polycoef="0 1 0 0 0" solref="0.002 1"/>
    <joint joint1="L_gripper_mirror" joint2="L_gripper_joint" polycoef="0 1 0 0 0" solref="0.002 1"/>
    <joint joint1="R_gripper_mirror" joint2="R_gripper_joint" polycoef="0 1 0 0 0" solref="0.002 1"/>
  </equality>

  <actuator>
    <velocity name="left_wheel_vel" joint="left_wheel_joint" kv="40.0" ctrlrange="-15 15"/>
    <velocity name="right_wheel_vel" joint="right_wheel_joint" kv="40.0" ctrlrange="-15 15"/>
    <position name="z_lift_pos" joint="z_lift_motor" kp="800" kv="60" forcerange="-80 80" ctrlrange="-1.1 0.0"/>

    <position name="L_j1" joint="L_j1_shoulder_pitch" kp="150" kv="10" forcerange="-35 35" ctrlrange="-2.5 1.5"/>
    <position name="L_j2" joint="L_j2_shoulder_roll"  kp="150" kv="10" forcerange="-35 35" ctrlrange="-0.4 2.2"/>
    <position name="L_j3" joint="L_j3_elbow_pitch"   kp="100" kv="7"  forcerange="-18 18" ctrlrange="-2.5 0.1"/>
    <position name="L_j4" joint="L_j4_wrist_roll"    kp="30"  kv="2"  forcerange="-5 5"   ctrlrange="-2.8 2.8"/>
    <position name="L_j5" joint="L_j5_wrist_pitch"   kp="30"  kv="2"  forcerange="-5 5"   ctrlrange="-1.8 1.8"/>
    <position name="L_j6" joint="L_j6_wrist_yaw"     kp="30"  kv="2"  forcerange="-5 5"   ctrlrange="-1.8 1.8"/>
    <position name="L_grip" joint="L_gripper_joint"  kp="60"  kv="3"  forcerange="-80 80" ctrlrange="0.0 0.032"/>

    <position name="R_j1" joint="R_j1_shoulder_pitch" kp="150" kv="10" forcerange="-35 35" ctrlrange="-2.5 1.5"/>
    <position name="R_j2" joint="R_j2_shoulder_roll"  kp="150" kv="10" forcerange="-35 35" ctrlrange="-2.2 0.4"/>
    <position name="R_j3" joint="R_j3_elbow_pitch"   kp="100" kv="7"  forcerange="-18 18" ctrlrange="-2.5 0.1"/>
    <position name="R_j4" joint="R_j4_wrist_roll"    kp="30"  kv="2"  forcerange="-5 5"   ctrlrange="-2.8 2.8"/>
    <position name="R_j5" joint="R_j5_wrist_pitch"   kp="30"  kv="2"  forcerange="-5 5"   ctrlrange="-1.8 1.8"/>
    <position name="R_j6" joint="R_j6_wrist_yaw"     kp="30"  kv="2"  forcerange="-5 5"   ctrlrange="-1.8 1.8"/>
    <position name="R_grip" joint="R_gripper_joint"  kp="60"  kv="3"  forcerange="-80 80" ctrlrange="0.0 0.032"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML_TABLETOP_V5)
data = mujoco.MjData(model)

# 初始化为安全准备姿态（双臂前屈高于桌面 0.75m，躯干微蹲保持充裕肘部弯曲余量）
init_qpos = {
    "z_lift_motor": -0.42,
    "z_elbow_sync": 0.84,
    "torso_level_joint": -0.42,
    "R_j1_shoulder_pitch": -0.85,
    "R_j3_elbow_pitch": -1.15,
    "R_j5_wrist_pitch": 0.45,
    "L_j1_shoulder_pitch": -0.85,
    "L_j3_elbow_pitch": -1.15,
    "L_j5_wrist_pitch": 0.45,
}
for jname, val in init_qpos.items():
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    data.qpos[model.jnt_qposadr[jid]] = val

mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(model, height=480, width=640)

def set_ctrl(name, value):
    act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    data.ctrl[act_id] = value

def step_jacobian_ik(site_name, target_pos, joint_names, act_names, target_down_align=True, gain=0.45):
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    ee_pos = data.site_xpos[site_id].copy()
    ee_mat = data.site_xmat[site_id].reshape(3, 3)

    pos_err = target_pos - ee_pos
    # 保持夹爪垂直朝下对准桌面 (site局部Z轴对齐世界-Z)
    rot_err = np.cross(ee_mat[:, 2], np.array([0.0, 0.0, -1.0])) if target_down_align else np.zeros(3)
    err = np.concatenate([pos_err, 0.35 * rot_err])

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    J_full = np.vstack([jacp, jacr])

    dof_ids = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in joint_names]
    qpos_ids = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in joint_names]

    J = J_full[:, dof_ids]
    damping = 0.04
    dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * np.eye(6), err)

    for i, act_name in enumerate(act_names):
        q_target = data.qpos[qpos_ids[i]] + gain * dq[i]
        set_ctrl(act_name, q_target)

R_joints = ["R_j1_shoulder_pitch", "R_j2_shoulder_roll", "R_j3_elbow_pitch", "R_j4_wrist_roll", "R_j5_wrist_pitch", "R_j6_wrist_yaw"]
R_acts   = ["R_j1", "R_j2", "R_j3", "R_j4", "R_j5", "R_j6"]
L_joints = ["L_j1_shoulder_pitch", "L_j2_shoulder_roll", "L_j3_elbow_pitch", "L_j4_wrist_roll", "L_j5_wrist_pitch", "L_j6_wrist_yaw"]
L_acts   = ["L_j1", "L_j2", "L_j3", "L_j4", "L_j5", "L_j6"]

cup_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cup_grasp_site")
cloth_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cloth_wipe_site")

duration = 8.0
fps = 30
frames_observer = []
frames_head = []

print("开始运行桌面交互仿真 v5（水杯端取 + 抹布擦拭）...")

while data.time < duration:
    t = data.time
    cup_pos = data.site_xpos[cup_site_id].copy()
    cloth_pos = data.site_xpos[cloth_site_id].copy()

    # 底盘微调前移贴近桌沿并稳稳刹停
    if t < 1.0:
        set_ctrl("left_wheel_vel", 1.2)
        set_ctrl("right_wheel_vel", 1.2)
    else:
        set_ctrl("left_wheel_vel", 0.0)
        set_ctrl("right_wheel_vel", 0.0)

    # 阶段 1 (0 ~ 2.0s): 移动至水杯和抹布正上方预备位，张开右夹爪
    if t < 2.0:
        set_ctrl("z_lift_pos", -0.42)
        set_ctrl("R_grip", 0.030)
        set_ctrl("L_grip", 0.002)
        step_jacobian_ik("R_ee_site", cup_pos + np.array([0.0, 0.0, 0.14]), R_joints, R_acts)
        step_jacobian_ik("L_ee_site", cloth_pos + np.array([0.0, 0.0, 0.12]), L_joints, L_acts)

    # 阶段 2 (2.0 ~ 3.8s): 垂直下降精准套住水杯，左夹爪下压贴紧蓝色抹布
    elif t < 3.8:
        set_ctrl("z_lift_pos", -0.45)
        set_ctrl("R_grip", 0.030)
        set_ctrl("L_grip", 0.002)
        step_jacobian_ik("R_ee_site", cup_pos + np.array([0.0, 0.0, 0.015]), R_joints, R_acts)
        step_jacobian_ik("L_ee_site", cloth_pos + np.array([0.0, 0.0, 0.005]), L_joints, L_acts)

    # 阶段 3 (3.8 ~ 5.0s): 右夹爪闭合夹紧水杯
    elif t < 5.0:
        set_ctrl("z_lift_pos", -0.45)
        set_ctrl("R_grip", 0.012)
        set_ctrl("L_grip", 0.002)
        step_jacobian_ik("R_ee_site", cup_pos + np.array([0.0, 0.0, 0.015]), R_joints, R_acts)
        step_jacobian_ik("L_ee_site", cloth_pos + np.array([0.0, 0.0, 0.005]), L_joints, L_acts)

    # 阶段 4 (5.0 ~ 8.0s): 躯干垂直升高端起水杯离开桌面，同时左臂按压抹布往复擦拭
    else:
        lift_progress = min(1.0, (t - 5.0) / 2.0)
        set_ctrl("z_lift_pos", -0.45 + 0.25 * lift_progress)
        set_ctrl("R_grip", 0.012)
        set_ctrl("L_grip", 0.002)
        step_jacobian_ik("R_ee_site", np.array([0.55, -0.22, 0.81 + 0.14 * lift_progress]), R_joints, R_acts)
        wipe_offset_y = 0.09 * math.sin((t - 5.0) * 3.5)
        step_jacobian_ik("L_ee_site", np.array([0.58, 0.20 + wipe_offset_y, 0.758]), L_joints, L_acts)

    mujoco.mj_step(model, data)

    if len(frames_observer) < t * fps:
        renderer.update_scene(data, camera="observer_cam")
        frames_observer.append(renderer.render())
        renderer.update_scene(data, camera="head_camera")
        frames_head.append(renderer.render())

renderer.close()

media.write_video("videos/tabletop_interaction_v5.mp4", frames_observer, fps=fps)
media.write_video("videos/head_pov_v5.mp4", frames_head, fps=fps)
print("仿真完成！已保存 videos/tabletop_interaction_v5.mp4 和 videos/head_pov_v5.mp4")
media.show_video(frames_observer, fps=fps)
