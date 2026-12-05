import math
import numpy as np
import mujoco

XML_SCENE = """
<mujoco model="home_assistant_17dof">
  <compiler angle="radian" autolimits="true" inertiafromgeom="auto"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <map znear="0.05" zfar="30.0"/>
    <quality shadowsize="4096"/>
  </visual>
  <default>
    <joint damping="1.2" armature="0.04"/>
    <geom friction="0.9 0.02 0.01"/>
    <default class="damiao_joint"><joint damping="1.5" armature="0.06"/></default>
    <default class="feetech_joint"><joint damping="0.4" armature="0.01"/></default>
  </default>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.88 0.92 0.96" rgb2="0.2 0.25 0.3" width="512" height="512"/>
    <material name="floor_mat" rgba="0.86 0.88 0.90 1" reflectance="0.05"/>
    <material name="table_wood" rgba="0.76 0.56 0.36 1"/>
    <material name="damiao_blue" rgba="0.12 0.42 0.82 1"/>
    <material name="carbon_black" rgba="0.16 0.18 0.20 1"/>
    <material name="so101_orange" rgba="0.92 0.45 0.12 1"/>
    <material name="gripper_gray" rgba="0.45 0.48 0.52 1"/>
    <material name="cup_red" rgba="0.85 0.18 0.18 1"/>
    <material name="cloth_blue" rgba="0.20 0.65 0.92 1"/>
  </asset>
  <worldbody>
    <light pos="0.2 -0.5 3.2" dir="0 0.2 -1" directional="true"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="floor_mat"/>
    <camera name="observer_cam" pos="1.65 -1.35 1.38" xyaxes="0.62 0.78 0 -0.28 0.22 0.93" fovy="52"/>

    <body name="dining_table" pos="0.82 0 0">
      <geom name="table_top" type="box" pos="0 0 0.73" size="0.40 0.65 0.02" material="table_wood"/>
      <geom type="cylinder" pos="0.35 0.58 0.355" size="0.025 0.355" material="carbon_black"/>
      <geom type="cylinder" pos="0.35 -0.58 0.355" size="0.025 0.355" material="carbon_black"/>
      <geom type="cylinder" pos="-0.35 0.58 0.355" size="0.025 0.355" material="carbon_black"/>
      <geom type="cylinder" pos="-0.35 -0.58 0.355" size="0.025 0.355" material="carbon_black"/>
    </body>

    <body name="water_cup" pos="0.56 -0.20 0.805">
      <freejoint name="cup_free"/>
      <inertial pos="0 0 -0.01" mass="0.35" diaginertia="0.0005 0.0005 0.0003"/>
      <geom name="cup_geom" type="cylinder" size="0.036 0.052" friction="1.4 0.05 0.02" material="cup_red"/>
    </body>

    <body name="cleaning_cloth" pos="0.56 0.20 0.758">
      <freejoint name="cloth_free"/>
      <inertial pos="0 0 0" mass="0.08" diaginertia="0.0002 0.0002 0.0004"/>
      <geom name="cloth_geom" type="box" size="0.075 0.065 0.006" friction="0.6 0.02 0.01" material="cloth_blue"/>
    </body>

    <body name="chassis" pos="0.14 0 0.100">
      <freejoint name="root_free"/>
      <inertial pos="0 0 0" mass="22.0" diaginertia="0.55 0.55 0.75"/>
      <geom name="chassis_body" type="cylinder" size="0.26 0.07" material="carbon_black"/>
      <body name="left_wheel" pos="0 0.24 0.0">
        <joint name="left_wheel_joint" type="hinge" axis="0 1 0" damping="0.3"/>
        <geom type="cylinder" size="0.10 0.025" euler="1.5708 0 0" rgba="0.08 0.08 0.08 1"/>
      </body>
      <body name="right_wheel" pos="0 -0.24 0.0">
        <joint name="right_wheel_joint" type="hinge" axis="0 1 0" damping="0.3"/>
        <geom type="cylinder" size="0.10 0.025" euler="1.5708 0 0" rgba="0.08 0.08 0.08 1"/>
      </body>
      <geom type="sphere" pos="0.20 0 -0.05" size="0.05" friction="0.01 0.001 0.001" rgba="0.5 0.5 0.5 1"/>
      <geom type="sphere" pos="-0.20 0 -0.05" size="0.05" friction="0.01 0.001 0.001" rgba="0.5 0.5 0.5 1"/>

      <body name="lower_link" pos="0 0 0.08">
        <inertial pos="0 0 0.225" mass="1.0" diaginertia="0.025 0.025 0.01"/>
        <joint name="z_lift_motor" type="hinge" axis="0 1 0" range="-1.15 0.0"/>
        <geom type="box" pos="0 0.09 0.225" size="0.015 0.015 0.225" material="damiao_blue"/>
        <geom type="box" pos="0 -0.09 0.225" size="0.015 0.015 0.225" material="damiao_blue"/>
        <body name="upper_link" pos="0 0 0.45">
          
          <joint name="z_elbow_sync" type="hinge" axis="0 1 0" range="0.0 2.30"/>
          <geom type="box" pos="0 0.09 0.225" size="0.015 0.015 0.225" material="damiao_blue"/>
          <geom type="box" pos="0 -0.09 0.225" size="0.015 0.015 0.225" material="damiao_blue"/>

          <body name="torso_platform" pos="0 0 0.45">
            <inertial pos="0 0 0.15" mass="3.2" diaginertia="0.10 0.10 0.08"/>
            <joint name="torso_level_joint" type="hinge" axis="0 1 0" range="-1.2 0.0"/>
            <geom type="box" pos="0 0 0.14" size="0.08 0.21 0.14" material="carbon_black"/>
            <body name="head" pos="0.04 0 0.34" euler="0 0.55 0">
              <geom type="box" size="0.065 0.085 0.055" rgba="0.92 0.94 0.96 1"/>
              <camera name="head_camera" pos="0.08 0 0" euler="0 -1.5708 -1.5708" fovy="68"/>
            </body>

            <body name="L_shoulder_base" pos="0 0.22 0.22">
              <joint name="L_j1" class="damiao_joint" type="hinge" axis="0 1 0" range="-2.5 1.5"/>
              <geom type="cylinder" size="0.042 0.028" euler="1.5708 0 0" material="damiao_blue"/>
              <body name="L_upper_arm" pos="0 0.05 0">
                <joint name="L_j2" class="damiao_joint" type="hinge" axis="1 0 0" range="-0.4 2.2"/>
                <geom type="capsule" fromto="0 0 0 0 0 -0.28" size="0.022" material="carbon_black"/>
                <body name="L_elbow" pos="0 0 -0.28">
                  <joint name="L_j3" class="damiao_joint" type="hinge" axis="0 1 0" range="-2.4 0.1"/>
                  <geom type="capsule" fromto="0 0 0 0 0 -0.14" size="0.018" material="carbon_black"/>
                  <body name="L_wrist_roll" pos="0 0 -0.14">
                    <joint name="L_j4" class="feetech_joint" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                    <geom type="box" pos="0 0 -0.04" size="0.02 0.018 0.035" material="so101_orange"/>
                    <body name="L_wrist_pitch" pos="0 0 -0.08">
                      <joint name="L_j5" class="feetech_joint" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
                      <geom type="box" pos="0 0 -0.025" size="0.018 0.02 0.025" material="so101_orange"/>
                      <body name="L_gripper_base" pos="0 0 -0.055">
                        <inertial pos="0 0 -0.02" mass="0.12" diaginertia="0.0005 0.0005 0.0005"/>
                        
                        <joint name="L_j6" class="feetech_joint" type="hinge" axis="1 0 0" range="-1.8 1.8"/>
                        <site name="L_ee_site" pos="0 0 -0.075" size="0.01" rgba="0 1 0 0.6"/>
                        <body name="L_finger_l" pos="0 0.022 -0.04">
                          <joint name="L_grip" class="feetech_joint" type="slide" axis="0 1 0" range="-0.015 0.028"/>
                          <geom type="box" pos="0 0 -0.035" size="0.012 0.004 0.035" material="gripper_gray"/>
                        </body>
                        <body name="L_finger_r" pos="0 -0.022 -0.04">
                          <joint name="L_grip_m" class="feetech_joint" type="slide" axis="0 -1 0" range="-0.015 0.028"/>
                          <geom type="box" pos="0 0 -0.035" size="0.012 0.004 0.035" material="gripper_gray"/>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>

            <body name="R_shoulder_base" pos="0 -0.22 0.22">
              <joint name="R_j1" class="damiao_joint" type="hinge" axis="0 1 0" range="-2.5 1.5"/>
              <geom type="cylinder" size="0.042 0.028" euler="1.5708 0 0" material="damiao_blue"/>
              <body name="R_upper_arm" pos="0 -0.05 0">
                <joint name="R_j2" class="damiao_joint" type="hinge" axis="1 0 0" range="-2.2 0.4"/>
                <geom type="capsule" fromto="0 0 0 0 0 -0.28" size="0.022" material="carbon_black"/>
                <body name="R_elbow" pos="0 0 -0.28">
                  <joint name="R_j3" class="damiao_joint" type="hinge" axis="0 1 0" range="-2.4 0.1"/>
                  <geom type="capsule" fromto="0 0 0 0 0 -0.14" size="0.018" material="carbon_black"/>
                  <body name="R_wrist_roll" pos="0 0 -0.14">
                    <joint name="R_j4" class="feetech_joint" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                    <geom type="box" pos="0 0 -0.04" size="0.02 0.018 0.035" material="so101_orange"/>
                    <body name="R_wrist_pitch" pos="0 0 -0.08">
                      <joint name="R_j5" class="feetech_joint" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
                      <geom type="box" pos="0 0 -0.025" size="0.018 0.02 0.025" material="so101_orange"/>
                      <body name="R_gripper_base" pos="0 0 -0.055">
                        <inertial pos="0 0 -0.02" mass="0.12" diaginertia="0.0005 0.0005 0.0005"/>
                        
                        <joint name="R_j6" class="feetech_joint" type="hinge" axis="1 0 0" range="-1.8 1.8"/>
                        <site name="R_ee_site" pos="0 0 -0.075" size="0.01" rgba="1 0 0 0.6"/>
                        <body name="R_finger_l" pos="0 0.022 -0.04">
                          <joint name="R_grip" class="feetech_joint" type="slide" axis="0 1 0" range="-0.015 0.028"/>
                          <geom type="box" pos="0 0 -0.035" size="0.012 0.004 0.035" material="gripper_gray"/>
                        </body>
                        <body name="R_finger_r" pos="0 -0.022 -0.04">
                          <joint name="R_grip_m" class="feetech_joint" type="slide" axis="0 -1 0" range="-0.015 0.028"/>
                          <geom type="box" pos="0 0 -0.035" size="0.012 0.004 0.035" material="gripper_gray"/>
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
    <joint joint1="L_grip_m" joint2="L_grip" polycoef="0 1 0 0 0" solref="0.002 1"/>
    <joint joint1="R_grip_m" joint2="R_grip" polycoef="0 1 0 0 0" solref="0.002 1"/>
  </equality>

  <actuator>
    <velocity name="left_wheel_vel" joint="left_wheel_joint" kv="25.0" ctrlrange="-10 10"/>
    <velocity name="right_wheel_vel" joint="right_wheel_joint" kv="25.0" ctrlrange="-10 10"/>
    <position name="z_lift_pos" joint="z_lift_motor" kp="800" kv="55" forcerange="-65 65" ctrlrange="-1.1 0.0"/>
    <position name="L_j1" joint="L_j1" kp="90" kv="7" forcerange="-27 27" ctrlrange="-2.5 1.5"/>
    <position name="L_j2" joint="L_j2" kp="90" kv="7" forcerange="-27 27" ctrlrange="-0.4 2.2"/>
    <position name="L_j3" joint="L_j3" kp="60" kv="5" forcerange="-12 12" ctrlrange="-2.4 0.1"/>
    <position name="L_j4" joint="L_j4" kp="20" kv="1.5" forcerange="-4 4" ctrlrange="-2.8 2.8"/>
    <position name="L_j5" joint="L_j5" kp="20" kv="1.5" forcerange="-4 4" ctrlrange="-2.0 2.0"/>
    <position name="L_j6" joint="L_j6" kp="20" kv="1.5" forcerange="-4 4" ctrlrange="-1.8 1.8"/>
    <position name="L_grip" joint="L_grip" kp="60" kv="3.0" forcerange="-50 50" ctrlrange="-0.015 0.028"/>
    <position name="R_j1" joint="R_j1" kp="90" kv="7" forcerange="-27 27" ctrlrange="-2.5 1.5"/>
    <position name="R_j2" joint="R_j2" kp="90" kv="7" forcerange="-27 27" ctrlrange="-2.2 0.4"/>
    <position name="R_j3" joint="R_j3" kp="60" kv="5" forcerange="-12 12" ctrlrange="-2.4 0.1"/>
    <position name="R_j4" joint="R_j4" kp="20" kv="1.5" forcerange="-4 4" ctrlrange="-2.8 2.8"/>
    <position name="R_j5" joint="R_j5" kp="20" kv="1.5" forcerange="-4 4" ctrlrange="-2.0 2.0"/>
    <position name="R_j6" joint="R_j6" kp="20" kv="1.5" forcerange="-4 4" ctrlrange="-1.8 1.8"/>
    <position name="R_grip" joint="R_grip" kp="60" kv="3.0" forcerange="-50 50" ctrlrange="-0.015 0.028"/>
  </actuator>
</mujoco>
"""


class HomeTabletopEnv:
    def __init__(self, img_size=(128, 128)):
        self.model = mujoco.MjModel.from_xml_string(XML_SCENE)
        self.data = mujoco.MjData(self.model)
        self.img_size = img_size
        self.renderer = mujoco.Renderer(self.model, height=img_size[0], width=img_size[1])

        self.act_names = [
            "left_wheel_vel", "right_wheel_vel", "z_lift_pos",
            "L_j1", "L_j2", "L_j3", "L_j4", "L_j5", "L_j6", "L_grip",
            "R_j1", "R_j2", "R_j3", "R_j4", "R_j5", "R_j6", "R_grip",
        ]
        self.act_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.act_names]
        self.joint_names = [
            "left_wheel_joint", "right_wheel_joint", "z_lift_motor",
            "L_j1", "L_j2", "L_j3", "L_j4", "L_j5", "L_j6", "L_grip",
            "R_j1", "R_j2", "R_j3", "R_j4", "R_j5", "R_j6", "R_grip",
        ]
        self.qpos_adr = [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in self.joint_names]
        self.dof_adr = [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in self.joint_names]

        self.cup_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "water_cup")
        self.cloth_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cleaning_cloth")
        self.r_ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "R_ee_site")
        self.l_ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "L_ee_site")

    def reset(self, randomize=True):
        mujoco.mj_resetData(self.model, self.data)
        if randomize:
            cup_qadr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cup_free")]
            cloth_qadr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cloth_free")]
            self.data.qpos[cup_qadr:cup_qadr+2] = [np.random.uniform(0.52, 0.62), np.random.uniform(-0.26, -0.14)]
            self.data.qpos[cloth_qadr:cloth_qadr+2] = [np.random.uniform(0.52, 0.62), np.random.uniform(0.14, 0.26)]
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def get_obs(self):
        qpos = np.array([self.data.qpos[a] for a in self.qpos_adr], dtype=np.float32)
        qvel = np.array([self.data.qvel[a] for a in self.dof_adr], dtype=np.float32)
        proprio = np.concatenate([qpos, qvel], axis=0)
        self.renderer.update_scene(self.data, camera="head_camera")
        rgb = self.renderer.render().copy()
        return {"rgb": rgb, "proprio": proprio}

    def step(self, action, substeps=10):
        for idx, act_id in enumerate(self.act_ids):
            self.data.ctrl[act_id] = float(action[idx])
        for _ in range(substeps):
            mujoco.mj_step(self.model, self.data)
        return self.get_obs()

    def _ik_step(self, site_id, target_pos, arm_prefix, step_scale=0.35):
        jacp = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, None, site_id)
        j_names = [f"{arm_prefix}_j{i}" for i in range(1, 7)]
        dofs = [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in j_names]
        qadrs = [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in j_names]
        J = jacp[:, dofs]
        err = target_pos - self.data.site_xpos[site_id]
        dq = J.T @ np.linalg.solve(J @ J.T + 0.04 * np.eye(3), err)
        q_cur = np.array([self.data.qpos[a] for a in qadrs])
        return q_cur + step_scale * dq

    def collect_expert_demos(self, num_episodes=24, max_steps=160):
        demos = []
        tasks = ["Pick up the red water cup steadily.", "Wipe the table with the blue cloth."]
        for ep in range(num_episodes):
            print(f'  [MuJoCo Env] Collecting episode {ep+1}/{num_episodes}...', flush=True)
            task_id = ep % 2
            prompt = tasks[task_id]
            obs = self.reset(randomize=True)
            ep_rgb, ep_prop, ep_act = [], [], []
            for step in range(max_steps):
                t = step * 0.02
                action = np.zeros(17, dtype=np.float32)
                action[2] = -0.38 if t > 0.3 else 0.0
                cup_pos = self.data.xpos[self.cup_id].copy()
                cloth_pos = self.data.xpos[self.cloth_id].copy()

                if task_id == 0:
                    if t < 1.2:
                        r_target = cup_pos + np.array([0.0, 0.0, 0.14])
                        action[16] = 0.024
                    elif t < 2.2:
                        r_target = cup_pos + np.array([0.0, 0.0, 0.01])
                        action[16] = 0.024 if t < 1.8 else -0.008
                    else:
                        r_target = cup_pos + np.array([-0.04, 0.0, 0.16])
                        action[16] = -0.008
                    action[10:16] = self._ik_step(self.r_ee_id, r_target, "R")
                    action[3:10] = [0.2, 0.25, -1.2, 0.0, 0.5, 0.0, 0.0]
                else:
                    if t < 1.2:
                        l_target = cloth_pos + np.array([0.0, 0.0, 0.08])
                    else:
                        wipe_y = 0.07 * math.sin((t - 1.2) * 3.5)
                        l_target = cloth_pos + np.array([0.0, wipe_y, 0.012])
                    action[3:9] = self._ik_step(self.l_ee_id, l_target, "L")
                    action[9] = -0.005
                    action[10:17] = [0.2, -0.25, -1.2, 0.0, 0.5, 0.0, 0.0]

                ep_rgb.append(obs["rgb"])
                ep_prop.append(obs["proprio"])
                ep_act.append(action)
                obs = self.step(action)
            demos.append({
                "prompt": prompt,
                "task_id": task_id,
                "rgb": np.stack(ep_rgb),
                "proprio": np.stack(ep_prop),
                "actions": np.stack(ep_act),
            })
        return demos
