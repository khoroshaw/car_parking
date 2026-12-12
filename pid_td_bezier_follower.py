import importlib.util
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon as PlotPolygon

ENV_DIR = Path(__file__).parent
CANDIDATES = [ENV_DIR / "ParkingEnv.py"]
ENV_FILE = next((p for p in CANDIDATES if p.exists()), CANDIDATES[0])
ROUTE_FILE = ENV_DIR / "trajectories/pso_bezier_trajectory_37.npz"
ENV_CONFIG = {
    "parkSize": 25,
    "wheelbase": 2.495,
    "carWidth": 1.970,
    "carHeight": 3.876,
    "velMin": -1.5,
    "velMax": 1.5,
    "delMin": -np.pi / 4,
    "delMax": np.pi / 4,
    "accMin": -3,
    "accMax": 3,
    "omgMin": -np.pi / 6,
    "omgMax": np.pi / 6,
    "timestep": 0.1,
}
MAX_STEPS = 3000
# Longitudinal speed loop: desired velocity -> acceleration
KP_SPEED, KI_SPEED, KD_SPEED = 2.2, 0.08, 0.04
# Steering loop: desired steering angle -> steering rate
KP_STEER, KI_STEER, KD_STEER = 5.0, 0.0, 0.10
# Path tracking guidance
K_HEADING = 6.0
K_CROSS_TRACK = 1.4
CRUISE_SPEED = 0.25
LOOKAHEAD = 1.30  # 前瞻控制
GEAR_STOP_SPEED = 0.035  # 换挡停车速度阈值，换挡时大于其值必停车

R_SPEED, N_SPEED = 0.5, 0.5
R_DELTA, N_DELTA = 0.5, 0.5


spec = importlib.util.spec_from_file_location("parking_env_module", ENV_FILE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
ParkingEnv = module.ParkingEnv
data = np.load(ROUTE_FILE)
ref_xy = data["trajectory"][:, :2]
ref_theta = data["trajectory"][:, 2]
ref_kappa = data["trajectory"][:, 3]
ref_steering = data["trajectory"][:, -2]
ref_gear = data["trajectory"][:, -1]
# 轨迹弧长已有值
ref_s = np.concatenate(
    [
        np.array([0.0]),
        np.cumsum(np.linalg.norm(np.diff(ref_xy, axis=0), ord=2, axis=-1), axis=0),
    ]
)
seed = int(data["seed"])
start_saved = data["start_pose"]
goal_saved = data["goal_pose"]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def polygon(center, theta, length, width):
    local = np.array(
        [
            [length / 2, width / 2],
            [-length / 2, width / 2],
            [-length / 2, -width / 2],
            [length / 2, -width / 2],
        ]
    )
    c, s = np.cos(theta), np.sin(theta)
    return local @ np.array([[c, -s], [s, c]]).T + center


def norm(x, lo, hi):
    return 2 * (x - lo) / (hi - lo) - 1


def denorm(x, lo, hi):
    return (x + 1) * (hi - lo) / 2 + lo


class DualLoopPID:
    def __init__(self, env):
        self.e = env
        self.dt = env.timestep
        self.vi = 0.0
        self.vprev = 0.0
        self.di = 0.0
        self.dprev = 0.0

    def pid(self, error, integral, previous, kp, ki, kd, lo, hi):
        integral = np.clip(integral + error * self.dt, -1.0, 1.0)
        derivative = (error - previous) / self.dt
        out = np.clip(kp * error + ki * integral + kd * derivative, lo, hi)
        return out, integral, error

    def command(
        self,
        desired_speed,
        desired_delta,
    ):
        e = self.e
        acc, self.vi, self.vprev = self.pid(
            desired_speed - e.vel,
            self.vi,
            self.vprev,
            KP_SPEED,
            KI_SPEED,
            KD_SPEED,
            e.accMin,
            e.accMax,
        )
        omega, self.di, self.dprev = self.pid(
            wrap(desired_delta - e.deltta),
            self.di,
            self.dprev,
            KP_STEER,
            KI_STEER,
            KD_STEER,
            e.omgMin,
            e.omgMax,
        )
        # 两个PID调节的结果
        return np.array(
            [norm(acc, e.accMin, e.accMax), norm(omega, e.omgMin, e.omgMax)]
        )


class ATP:
    def __init__(self, h, r, n):
        self.x1 = 0.0
        self.x2 = 0.0
        self.h = h
        self.r = r
        self.h0 = n * self.h
        self.d = self.r * self.h0
        self.d0 = self.h0 * self.d

    def set_x1(self, x1_val):
        self.x1 = x1_val

    def fhan(self, x1, x2):
        y = x1 + self.h0 * x2
        a0 = np.sqrt(self.d * self.d + 8 * self.r * np.abs(y))
        a = (
            x2 + y / self.h0
            if np.abs(y) <= self.h0
            else x2 + (a0 - self.d) * np.sign(y) / 2
        )
        fhan_val = (
            -self.r * a / self.d if np.abs(a) <= self.d0 else -self.r * np.sign(a)
        )
        return fhan_val

    def update(self, desired_val):
        self.x1 = self.x1 + self.h * self.x2
        self.x2 = self.x2 + self.h * self.fhan(self.x1 - desired_val, self.x2)
        return self.x1, self.x2


class ATPDualLoopPID:
    def __init__(self, env):
        self.e = env
        self.dt = env.timestep
        self.vi = 0.0
        self.vprev = 0.0
        self.di = 0.0
        self.dprev = 0.0

    def pid(self, error, integral, derivative, kp, ki, kd, lo, hi):
        integral = np.clip(integral + error * self.dt, -1.0, 1.0)
        # derivative = (error - previous) / self.dt
        out = np.clip(kp * error + ki * integral + kd * derivative, lo, hi)
        return out, integral, error

    def command(
        self, desired_speed, desired_delta, desired_speed_dot, desired_delta_dot
    ):
        e = self.e
        acc, self.vi, self.vprev = self.pid(
            desired_speed - e.vel,
            self.vi,
            # self.vprev,
            desired_speed_dot,
            KP_SPEED,
            KI_SPEED,
            KD_SPEED,
            e.accMin,
            e.accMax,
        )
        omega, self.di, self.dprev = self.pid(
            wrap(desired_delta - e.deltta),
            self.di,
            # self.dprev,
            desired_delta_dot,
            KP_STEER,
            KI_STEER,
            KD_STEER,
            e.omgMin,
            e.omgMax,
        )
        # 两个PID调节的结果
        return np.array(
            [norm(acc, e.accMin, e.accMax), norm(omega, e.omgMin, e.omgMax)]
        )


def nearest_index(position, last_index):
    # Restrict search to forward indices to prevent jumping backwards along path.
    # 找上次点附近未来时间步中，离当前车的位置最近的点的idx作为新的目标值的索引
    # 毕竟车子不一定严格地按照Bezier曲线开
    end = min(last_index + 50, len(ref_s) - 1)
    candidates = ref_xy[last_index:end]
    return last_index + int(np.argmin(np.sum((candidates - position) ** 2, axis=1)))


def run(env):
    env.reset(seed=seed)
    actual_start = np.array([*env.carGeoLoc.reshape(2), env.theta])
    if np.linalg.norm(actual_start[:2] - start_saved[:2]) > 1e-5:
        raise RuntimeError(
            "Environment reset does not match saved PSO start. Keep seed/config identical."
        )
    pid = DualLoopPID(env)
    atp_speed = ATP(env.timestep, R_SPEED, N_SPEED)
    atp_delta = ATP(env.timestep, R_DELTA, N_DELTA)
    atp_pid = ATPDualLoopPID(env)
    idx = 0

    # 通过acc和omg，控制vel和deltta
    # 最开始的env.deltta为什么不能是一个最大值？为什么一定要从0开始？
    # 在车子开启前，根据未来轨迹的走向打方向
    steering_init_val = np.clip(ref_steering[0], env.delMin, env.delMax)
    env.set_deltta(steering_init_val)
    atp_delta.set_x1(steering_init_val)

    poses = [actual_start]
    vhist = [env.vel]
    dhist = [env.deltta]
    ahist = [env.acc]
    ohist = [env.omega]
    dspeedhist = [[0.0, 0.0]]
    ddeltahist = [[0.0, steering_init_val]]
    tidxhist = [0]
    idxhist = [0]
    result = "Step limit"
    # 哈哈哈原来那么多相同的gear值用在这里了
    # 按我的理解，gear_change_indices + 1开始变档（包括+1）
    gear_change_indices = [idx_array for idx_array in np.where(np.diff(ref_gear) != 0)]
    # gear_change_indices_array中的值，是已经换好档gear的时刻
    gear_change_indices_array = (
        np.array(gear_change_indices) + 1 if len(gear_change_indices) else None
    )

    # 开始控制
    # 我能直接改变的是acc和omg
    # 二者能直接控制vel和del
    # 我需要控制的是xy和theta
    # 需要构造vel与xy；del与theta的关系
    for step in range(MAX_STEPS):
        pos = env.carGeoLoc.reshape(2)
        idx = nearest_index(pos, idx)  # 找最近的轨迹目标点，每次往后找，所以idx值不会增
        # Small lookahead in arc length, maintaining monotonic progress.
        # target_s和LOOKAHEAD的存在，是为了观测稍微提前点的目标值
        target_s = ref_s[idx] + LOOKAHEAD
        target_idx = min(np.searchsorted(ref_s, target_s), len(ref_s) - 1)
        gear = int(ref_gear[target_idx])

        # 计算环路1目标值desired_speed
        # 停车时，用的是carGeoLoc和TargetLoc之间的误差
        # 过程中，用的是当前的ref deltta和本阶段的目标ref deltta之间的误差
        # 只有在停车时，用到了当前的位置信息，其他时刻没有用到任何车子的实时信息
        # Stop at the cusp, then switch gear only after nearly stopping.
        # 若未来存在换挡且未发生
        if len(gear_change_indices_array):
            change_idx = (
                int(gear_change_indices_array[gear_change_indices_array - idx > 0][0])
                if len(gear_change_indices_array[gear_change_indices_array - idx > 0])
                else None
            )
        else:
            change_idx = None

        # 利用omgMax定义一个速度上限
        # 速度太大，导致方向打不过来
        # omega = d_delta / dt = d_delta / ds * v，因此可以设置一个约束
        ds = ref_s[min(idx + 1, len(ref_s) - 1)] - ref_s[idx]
        d_delta = ref_steering[min(idx + 1, len(ref_s) - 1)] - ref_steering[idx]
        v_max_from_omg = np.abs(env.omgMax * ds / max(np.abs(d_delta), 1e-6))

        # print(idx, change_idx)
        if change_idx is not None and idx + 3 < change_idx:
            # 距换挡时刻的轨迹弧长偏移量
            cusp_dist = ref_s[change_idx] - ref_s[idx]
            # gear是target_idx的档位，已经是用未来值做目标值
            desired_speed = gear * min(
                min(CRUISE_SPEED, max(0.06, 0.65 * cusp_dist)), v_max_from_omg
            )
            if cusp_dist < 0.8:
                # 此时的目标位置target_idx应切换成change_idx，
                # 顺利完成交接后再执行之前的target_idx
                target_idx = change_idx
                gear = ref_gear[change_idx - 1]
                desired_speed = GEAR_STOP_SPEED

        else:  # 未来不存在换挡
            remaining = ref_s[-1] - ref_s[idx]  # 剩余轨迹弧长作为偏移量
            desired_speed = gear * min(
                min(CRUISE_SPEED, max(0.025, 0.8 * remaining)), v_max_from_omg
            )

        # Stop and settle at the final target.
        # 快到的时候直接设置为停车
        if idx >= len(ref_xy) - 3:
            desired_speed = 0.0

        # # 计算环路2目标值desired_delta
        # # 计算偏移bezier course的偏移量
        theta_ref = ref_theta[target_idx]
        tangent = np.array([np.cos(theta_ref), np.sin(theta_ref)])
        # normal与tangent成+90度，位于tangent左侧
        normal = np.array([-tangent[1], tangent[0]])
        # cross表示实际pos与ref_xy的偏移量与参考点的法向有向距离
        cross = float(np.dot(pos - ref_xy[target_idx], normal))

        heading_error = wrap(theta_ref - env.theta)
        # Desired yaw rate = path feedforward + feedback.
        # Convert yaw-rate command to steering using signed vehicle velocity.
        # v_for_steer：实现转向的car运行速度，存在下限
        v_for_steer = env.vel if abs(env.vel) > 0.07 else (gear * 0.07)
        # kappa * abs(v) = theta_dot，严格的数学定义
        # 理想速度的绝对值 * 理想kappa，得到理想theta_dot，即yaw-rate，作为前馈项
        yaw_ff = abs(desired_speed) * ref_kappa[target_idx]
        # 关于- gear * K_CROSS_TRACK * cross这一项：
        # D档时，若cross > 0，车位于参考轨迹左侧，表示车头向左转太大，需要往右转点，即减小theta
        # 其他三种情况以此类推
        yaw_cmd = yaw_ff + K_HEADING * heading_error - gear * K_CROSS_TRACK * cross

        # 根据数学公式计算desired_delta
        desired_delta = np.arctan(env.wheelbase * yaw_cmd / v_for_steer)
        desired_delta = np.clip(desired_delta, env.delMin, env.delMax)

        # # Pure Pursuit计算desired_delta
        # Ld = np.linalg.norm(ref_xy[target_idx] - env.agentLoc.T[0])
        # alpha = wrap(np.atan2(*(ref_xy[target_idx] - env.agentLoc.T[0])) - env.theta)
        # desired_delta = np.arctan(2 * env.wheelbase * np.sin(gear * alpha) / Ld)
        # desired_delta = np.clip(desired_delta, env.delMin, env.delMax)

        # # ATP/TD-PID
        # desired_speed_td, desired_speed_dot_td = atp_speed.update(desired_speed)
        # desired_delta_td, desired_delta_dot_td = atp_delta.update(desired_delta)
        # desired_delta_td = np.clip(desired_delta_td, env.delMin, env.delMax)
        # ## PID
        # action_normed = atp_pid.command(
        #     desired_speed_td,
        #     desired_delta_td,
        #     desired_speed_dot_td,
        #     desired_delta_dot_td,
        # )

        # PID
        desired_speed_td, desired_delta_td = desired_speed, desired_delta
        action_normed = pid.command(desired_speed_td, desired_delta_td)

        # 不再是强化学习算法，只在乎截断和终止
        _, _, terminated, truncated, _ = env.step(action_normed)
        pose = np.array([*env.carGeoLoc.reshape(2), env.theta])
        poses.append(pose)
        vhist.append(env.vel)
        dhist.append(env.deltta)
        ahist.append(denorm(action_normed[0], env.accMin, env.accMax))
        ohist.append(denorm(action_normed[1], env.omgMin, env.omgMax))
        dspeedhist.append([desired_speed, desired_speed_td])
        ddeltahist.append([desired_delta, desired_delta_td])
        tidxhist.append(target_idx)
        idxhist.append(idx)
        if env.two_car_collide():
            result = "Collision with parked car"
            break
        if env.wall_collide():
            result = "Wall collision"
            break
        if terminated or truncated:
            break

    # 判断停车是否成功
    # 我的ParkingEnv里面没有为success专门写函数，这里是基本上照抄了我的success标准
    final_pos = np.linalg.norm(env.targetLoc.reshape(2) - env.carGeoLoc.reshape(2))
    final_heading = abs(wrap(env.targetTheta - env.theta))
    if final_pos <= 0.5 and final_heading <= np.deg2rad(15) and abs(env.vel) < 0.03:
        result = "Success"

    return (
        np.asarray(poses),
        np.asarray(vhist),
        np.asarray(dhist),
        np.asarray(ahist),
        np.asarray(ohist),
        np.asarray(dspeedhist),
        np.asarray(ddeltahist),
        np.asarray(tidxhist),
        np.asarray(idxhist),
        result,
    )


def animate(env, poses, vhist, dhist, idxhist, tidxhist, dspeedhist, result):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set(
        xlim=(0, env.parkSize),
        ylim=(0, env.parkSize),
        aspect="equal",
        title="Bezier reference vs PID tracking",
        xlabel="x",
        ylabel="y",
    )
    ax.grid(True, alpha=0.3)
    for v, col in [
        (env.fourVertTarget, "limegreen"),
        (env.fourVertObs1, "gray"),
        (env.fourVertObs2, "gray"),
    ]:
        ax.add_patch(
            PlotPolygon(v.T, closed=True, facecolor=col, edgecolor="k", alpha=0.4)
        )
    ax.plot(
        ref_xy[:, 0], ref_xy[:, 1], "--", color="tab:orange", label="Bezier reference"
    )
    (actual,) = ax.plot([], [], color="tab:blue", lw=2, label="Actual path")
    car = PlotPolygon(
        polygon(poses[0, :2], poses[0, 2], env.carHeight, env.carWidth),
        closed=True,
        facecolor="royalblue",
        edgecolor="black",
        alpha=0.75,
    )
    ax.add_patch(car)
    (heading,) = ax.plot([], [], "r-", lw=2)
    (target,) = ax.plot([], [], "mo", ms=7)
    (target_next,) = ax.plot([], [], color="pink", marker="o", ms=7)
    info = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        va="top",
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
        fontsize=9,
    )
    ax.legend(fontsize=8)

    def update(i):
        x, y, th = poses[i]
        car.set_xy(polygon([x, y], th, env.carHeight, env.carWidth))
        actual.set_data(poses[: i + 1, 0], poses[: i + 1, 1])
        front = np.array([x, y]) + 0.5 * env.carHeight * np.array(
            [np.cos(th), np.sin(th)]
        )
        heading.set_data([x, front[0]], [y, front[1]])
        j = min(idxhist[i], len(ref_xy) - 1)
        k = min(tidxhist[i], len(ref_xy) - 1)
        target.set_data([ref_xy[j, 0]], [ref_xy[j, 1]])
        target_next.set_data([ref_xy[k, 0]], [ref_xy[k, 1]])
        err = np.linalg.norm(ref_xy[j] - [x, y])
        info.set_text(
            f"Step: {i}/{len(poses)-1}\nReference index: {j}\n"
            f"Position: ({x:.2f}, {y:.2f})\nHeading: {np.rad2deg(th):.1f} deg\n"
            f"Velocity: {vhist[i]:.2f} m/s\nSteering: {np.rad2deg(dhist[i]):.1f} deg\n"
            f"Desired Speed: {dspeedhist[i, 0]:.2f} m/s\n"
            f"Ref Steering: {np.rad2deg(ref_steering[idxhist[i]]):.1f} deg\n"
            f"Cross-track distance: {err:.3f} m\nResult: {result}"
        )
        return car, actual, heading, target, info

    ani = FuncAnimation(
        fig, update, frames=len(poses), interval=50, repeat=False, blit=False
    )
    fig.tight_layout()
    plt.show()
    return ani


if __name__ == "__main__":
    env = ParkingEnv(**ENV_CONFIG)
    (
        poses,
        vhist,
        dhist,
        ahist,
        ohist,
        dspeedhist,
        ddeltahist,
        tidxhist,
        idxhist,
        result,
    ) = run(env)
    print("PID result:", result)
    print("Steps:", len(poses) - 1)
    print(
        "Final position error:",
        np.linalg.norm(env.targetLoc.reshape(2) - env.carGeoLoc.reshape(2)),
    )
    print(
        "Final heading error (deg):", abs(np.rad2deg(wrap(env.targetTheta - env.theta)))
    )
    ani = animate(env, poses, vhist, dhist, idxhist, tidxhist, dspeedhist, result)

    # # static_results
    # t = np.arange(len(poses)) * env.timestep
    # fig, (signal_vel, signal_acc) = plt.subplots(2, 1, figsize=(13, 12))

    # signal_vel.plot(t, vhist, label="Velocity (m/s)")
    # signal_vel.plot(t, dspeedhist[:, 0], label="Desired velocity (m/s)")
    # signal_vel.plot(t, dspeedhist[:, 1], label="Desired TD velocity (m/s)")
    # signal_vel.set(title="Car velocity", xlabel="Time (s)")
    # signal_vel.grid(True, alpha=0.3)
    # signal_vel.legend()

    # signal_acc.plot(t, ahist, label="Acceleration (m/s^2)")
    # signal_acc.set(title="Car acceleration", xlabel="Time (s)")
    # signal_acc.grid(True, alpha=0.3)
    # signal_acc.legend()

    # plt.show()

    # fig, (signal_del, signal_omg) = plt.subplots(2, 1, figsize=(13, 12))

    # signal_del.plot(t, np.rad2deg(dhist), label="Steering angle (deg)")
    # signal_del.plot(
    #     t, np.rad2deg(ddeltahist[:, 0]), label="Desired steering angle (deg)"
    # )
    # signal_del.plot(
    #     t, np.rad2deg(ddeltahist[:, 1]), label="Desired TD steering angle (deg)"
    # )
    # signal_del.set(title="Car steering angle", xlabel="Time (s)")
    # signal_del.grid(True, alpha=0.3)
    # signal_del.legend()

    # signal_omg.plot(t, np.rad2deg(ohist), label="Steering angle rate (deg/s)")
    # signal_omg.set(title="Car steering angle rate", xlabel="Time (s)")
    # signal_omg.grid(True, alpha=0.3)
    # signal_omg.legend()

    # plt.show()

    # fig, (signal_x, signal_y, signal_theta) = plt.subplots(1, 3, figsize=(19.5, 6))

    # signal_x.plot(t, poses[:, 0], label="Car x position (m)")
    # signal_x.plot(t, [ref_xy[i, 0] for i in idxhist], label="Target car x position (m)")
    # signal_x.set(title="Car Position Y", xlabel="Time (s)")
    # signal_x.grid(True, alpha=0.3)
    # signal_x.legend()

    # signal_y.plot(t, poses[:, 1], label="Car y position (m)")
    # signal_y.plot(t, [ref_xy[i, 1] for i in idxhist], label="Target car y position (m)")
    # signal_y.set(title="Car Position Y", xlabel="Time (s)")
    # signal_y.grid(True, alpha=0.3)
    # signal_y.legend()

    # signal_theta.plot(t, np.rad2deg(poses[:, 2]), label="Car yaw angle (deg)")
    # signal_theta.plot(
    #     t,
    #     [np.rad2deg(ref_theta[i]) for i in idxhist],
    #     label="Target car yaw angle (deg)",
    # )
    # signal_theta.set(title="Controller signals", xlabel="Time (s)")
    # signal_theta.grid(True, alpha=0.3)
    # signal_theta.legend()

    # plt.show()

    env.close()
