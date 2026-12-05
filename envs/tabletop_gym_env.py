import os
import math
import numpy as np
import mujoco


class HomeTabletopEnv:
    def __init__(self, img_size=(128, 128), xml_path=None):
        if xml_path is None:
            xml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "home_assistant_tabletop_v5.xml")
        self.xml_path = xml_path
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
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
            "L_j1_shoulder_pitch", "L_j2_shoulder_roll", "L_j3_elbow_pitch",
            "L_j4_wrist_roll", "L_j5_wrist_pitch", "L_j6_wrist_yaw", "L_gripper_joint",
            "R_j1_shoulder_pitch", "R_j2_shoulder_roll", "R_j3_elbow_pitch",
            "R_j4_wrist_roll", "R_j5_wrist_pitch", "R_j6_wrist_yaw", "R_gripper_joint",
        ]
        self.qpos_adr = [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in self.joint_names]
        self.dof_adr = [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in self.joint_names]

        self.r_arm_joints = [
            "R_j1_shoulder_pitch", "R_j2_shoulder_roll", "R_j3_elbow_pitch",
            "R_j4_wrist_roll", "R_j5_wrist_pitch", "R_j6_wrist_yaw",
        ]
        self.l_arm_joints = [
            "L_j1_shoulder_pitch", "L_j2_shoulder_roll", "L_j3_elbow_pitch",
            "L_j4_wrist_roll", "L_j5_wrist_pitch", "L_j6_wrist_yaw",
        ]

        self.cup_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "water_cup")
        self.cloth_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cleaning_cloth")
        self.cup_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "cup_grasp_site")
        self.cloth_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "cloth_wipe_site")
        self.r_ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "R_ee_site")
        self.l_ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "L_ee_site")

        self.init_qpos = {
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

    def reset(self, randomize=True):
        mujoco.mj_resetData(self.model, self.data)
        for jname, val in self.init_qpos.items():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            self.data.qpos[self.model.jnt_qposadr[jid]] = val

        if randomize:
            cup_qadr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cup_freejoint")]
            cloth_qadr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cloth_freejoint")]
            self.data.qpos[cup_qadr:cup_qadr+2] = [np.random.uniform(0.55, 0.61), np.random.uniform(-0.25, -0.18)]
            self.data.qpos[cloth_qadr:cloth_qadr+2] = [np.random.uniform(0.55, 0.61), np.random.uniform(0.16, 0.24)]

        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def get_obs(self):
        qpos = np.array([self.data.qpos[a] for a in self.qpos_adr], dtype=np.float32)
        qvel = np.array([self.data.qvel[a] for a in self.dof_adr], dtype=np.float32)
        proprio = np.concatenate([qpos, qvel], axis=0)
        self.renderer.update_scene(self.data, camera="head_camera")
        rgb = self.renderer.render().copy()
        return {"rgb": rgb, "proprio": proprio}

    def step(self, action, substeps=25):
        for idx, act_id in enumerate(self.act_ids):
            self.data.ctrl[act_id] = float(action[idx])
        for _ in range(substeps):
            mujoco.mj_step(self.model, self.data)
        return self.get_obs()

    def _ik_step(self, site_id, target_pos, arm_prefix, target_down_align=True, gain=0.45):
        ee_pos = self.data.site_xpos[site_id].copy()
        ee_mat = self.data.site_xmat[site_id].reshape(3, 3)

        pos_err = target_pos - ee_pos
        rot_err = np.cross(ee_mat[:, 2], np.array([0.0, 0.0, -1.0])) if target_down_align else np.zeros(3)
        err = np.concatenate([pos_err, 0.35 * rot_err])

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, site_id)
        J_full = np.vstack([jacp, jacr])

        j_names = self.r_arm_joints if arm_prefix == "R" else self.l_arm_joints
        dofs = [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in j_names]
        qadrs = [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in j_names]

        J = J_full[:, dofs]
        damping = 0.04
        dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(6), err)
        q_cur = np.array([self.data.qpos[a] for a in qadrs], dtype=np.float32)
        return q_cur + gain * dq

    def collect_expert_demos(self, num_episodes=24, max_steps=160):
        demos = []
        tasks = ["Pick up the red water cup steadily.", "Wipe the table with the blue cloth."]
        for ep in range(num_episodes):
            task_id = ep % 2
            prompt = tasks[task_id]
            obs = self.reset(randomize=True)
            init_cup_z = float(self.data.xpos[self.cup_id][2])
            peak_cup_z = init_cup_z

            ep_rgb, ep_prop, ep_act = [], [], []
            for step in range(max_steps):
                t = step * 0.05
                action = np.zeros(17, dtype=np.float32)

                if t < 1.0:
                    action[0] = 1.2
                    action[1] = 1.2
                else:
                    action[0] = 0.0
                    action[1] = 0.0

                cup_pos = self.data.site_xpos[self.cup_site_id].copy()
                cloth_pos = self.data.site_xpos[self.cloth_site_id].copy()

                if task_id == 0:
                    action[3:10] = [-0.85, 0.0, -1.15, 0.0, 0.45, 0.0, 0.002]

                    if t < 2.0:
                        action[2] = -0.42
                        action[16] = 0.030
                        r_target = cup_pos + np.array([0.0, 0.0, 0.14])
                    elif t < 3.8:
                        action[2] = -0.45
                        action[16] = 0.030
                        r_target = cup_pos + np.array([0.0, 0.0, 0.015])
                    elif t < 5.0:
                        action[2] = -0.45
                        action[16] = 0.012
                        r_target = cup_pos + np.array([0.0, 0.0, 0.015])
                    else:
                        lift_progress = min(1.0, (t - 5.0) / 2.0)
                        action[2] = -0.45 + 0.25 * lift_progress
                        action[16] = 0.012
                        r_target = np.array([cup_pos[0] - 0.03, cup_pos[1], 0.81 + 0.14 * lift_progress])

                    action[10:16] = self._ik_step(self.r_ee_id, r_target, "R")
                else:
                    action[10:17] = [-0.85, 0.0, -1.15, 0.0, 0.45, 0.0, 0.030]
                    action[9] = 0.002

                    if t < 2.0:
                        action[2] = -0.42
                        l_target = cloth_pos + np.array([0.0, 0.0, 0.12])
                    elif t < 5.0:
                        action[2] = -0.45
                        l_target = cloth_pos + np.array([0.0, 0.0, 0.005])
                    else:
                        action[2] = -0.45
                        wipe_offset_y = 0.09 * math.sin((t - 5.0) * 3.5)
                        l_target = np.array([cloth_pos[0], cloth_pos[1] + wipe_offset_y, 0.758])

                    action[3:9] = self._ik_step(self.l_ee_id, l_target, "L")

                ep_rgb.append(obs["rgb"])
                ep_prop.append(obs["proprio"])
                ep_act.append(action)
                obs = self.step(action)
                peak_cup_z = max(peak_cup_z, float(self.data.xpos[self.cup_id][2]))

            lift_cm = (peak_cup_z - init_cup_z) * 100.0
            print(f"  [MuJoCo Env] Episode {ep+1}/{num_episodes} ({prompt}) | Cup Lift: {lift_cm:.2f} cm", flush=True)
            demos.append({
                "prompt": prompt,
                "task_id": task_id,
                "rgb": np.stack(ep_rgb),
                "proprio": np.stack(ep_prop),
                "actions": np.stack(ep_act),
            })
        return demos
