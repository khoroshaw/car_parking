"""
Two-segment cubic Bezier PSO parking planner.
Run once to generate pso_bezier_trajectory.npz.
"""

import importlib.util
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as PlotPolygon

ENV_CANDIDATES = [
    Path(__file__).with_name("ParkingEnv.py"),
]
ENV_FILE = next((p for p in ENV_CANDIDATES if p.exists()), ENV_CANDIDATES[0])
OUTPUT_FILE = Path(__file__).with_name("pso_bezier_trajectory.npz")

ENV_CONFIG = {
    "parkSize": 15,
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
SEED = 1018  # 1018
N_PARTICLES = 48
N_ITERATIONS = 50
N_SAMPLES_PER_SEGMENT = 300
SAFETY_DISTANCE = 0.1
RNG = np.random.default_rng(SEED)


def load_environment():
    if not ENV_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find ParkingEnv.py beside this script: {ENV_FILE}"
        )
    spec = importlib.util.spec_from_file_location("parking_env_module", ENV_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ParkingEnv


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def bezier(control, u):
    # Bezier曲线的相关点在control中，传给p0~p3
    # u为[0, 1]的离散取值数轴
    # 返回这一段Bezier曲线的(x, y)坐标值
    p0, p1, p2, p3 = control  # (4, 2) -> (2, )
    return (
        ((1 - u) ** 3) * p0
        + 3 * ((1 - u) ** 2) * u * p1
        + 3 * (1 - u) * (u**2) * p2
        + (u**3) * p3
    )  # (n, 2)


def bezier_d1(c, u):
    # Bezier曲线对u的一阶导
    # 直接用作对应的theta切向值
    p0, p1, p2, p3 = c
    return (
        3 * (1 - u) ** 2 * (p1 - p0)
        + 6 * (1 - u) * u * (p2 - p1)
        + 3 * u**2 * (p3 - p2)
    )  # (n, 2)


def bezier_d2(c, u):
    # Bezier曲线对u的二阶导
    # 用于计算曲率，与delta的计算有关
    p0, p1, p2, p3 = c
    # (n, 2)
    return 6 * (1 - u) * (p2 - 2 * p1 + p0) + 6 * u * (p3 - 2 * p2 + p1)


def sample_curve(control, gear, bezier_num):
    # 根据control给出的四个坐标点，和gear给出的D档或者R档模式
    # 计算出这一段四点定义的Bezier曲线的：
    # 坐标xy，车辆朝向角theta（即heading），曲率curvature，转向角steering，以及D或R档
    us = np.linspace(0, 1, N_SAMPLES_PER_SEGMENT // bezier_num)  # (n, )
    xy = np.array([bezier(control, u) for u in us])  # 坐标值，(n, 2)
    d1 = np.array([bezier_d1(control, u) for u in us])  # (n, 2)
    d2 = np.array([bezier_d2(control, u) for u in us])  # (n, 2)
    speed2 = np.sum(d1 * d1, axis=1)  # 速度大小平方, (n, )
    theta = np.arctan2(d1[:, 1], d1[:, 0])  # 曲线切向角, (n, )
    if gear < 0:  # R挡，运动方向（即曲线切向角）与车辆朝向角相差180度
        theta = wrap(theta + np.pi)
    # 曲率计算公式，(n, )
    denom = np.maximum(speed2, 1e-8) ** 1.5  # 曲率kappa分母
    curvature = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / denom
    # For reverse motion, body yaw-rate has opposite sign to path curvature.
    # 由曲率的数学定义，kappa = dphi / ds；此处，phi是车子的等效车头朝向角
    # D档时，phi = theta，R档时，phi = theta + pi
    # 故有theta_dot = phi_dot = kappa * v；
    # 但是，根据这个定义，遍历一条曲线AB，从A到B与从B到A得到的kappa值相反，因为此处定义的ds恒正
    # 所以实际上是theta_dot = phi_dot = kappa * abs(v)，即kappa = theta_dot / abs(v)
    # 但是我们想用kappa替代theta_dot / v，因此需要在倒档R，即v < 0，时，给kappa取负
    # 如此，计算得到的steering才是符合car物理的steering
    # 比如开车倒车时，向左后转要将方向盘向左打；但同一条曲线如果是相同运动的正开，则需要向右打方向
    body_curvature = gear * curvature
    # 从而有：
    # tan(delta) = L * kappa' = L * theta_dot / v，与老师题目给出的公式一致
    steering = np.arctan(ENV_CONFIG["wheelbase"] * body_curvature)  # 转向角，(n, )
    # 所有(n, )转置.T之后再horizontal stack，(n, 6)，注意xy是2维
    return np.column_stack([xy, theta, curvature, steering, np.full(len(us), gear)])


def build_controls(start, goal, params, gears):  # 小改
    # params为PSO的一个粒子选定的一个解
    # start，goal和gears均为已知
    # 某种程度上，gears（两曲线的档位）也可以认为是解的一维
    # params拆解成：jx, jy, join_angle, l0, l1, l2, l3s
    # 其中，两条Bezier曲线的连接点为(jx, jy)，切向角为join_angle
    # l1，l2，l3，l4分别与8个点其中的四个的位置判定有关
    # 简化版总结：PSO决定了从start到goal的轨迹
    start_list = [start[:2]]
    end_list = []
    joint_angle_list = [start[2]]
    l0_list = [params[0]]
    l1_list = [params[1]]

    # 多条Bezier
    bezier_num = len(params[2:]) // 5 + 1
    for i in range(bezier_num - 1):
        params_bezier_i = params[2 + i * 5 : 2 + (i + 1) * 5]
        jx, jy, join_angle, l0, l1 = params_bezier_i
        join = np.array([jx, jy])
        start_list.append(join)
        end_list.append(join)
        joint_angle_list.append(join_angle)
        l0_list.append(l0)
        l1_list.append(l1)
    end_list.append(goal[:2])
    joint_angle_list.append(goal[2])

    # 构建多条Bezier曲线
    # 两条Bezier曲线的起始点，共四个点所
    # 对应的汽车朝向角heading，即theta
    c_list = []
    for i in range(bezier_num):
        t0 = joint_angle_list[i] if gears[i] > 0 else wrap(joint_angle_list[i] + np.pi)
        t1 = (
            joint_angle_list[i + 1]
            if gears[i] > 0
            else wrap(joint_angle_list[i + 1] + np.pi)
        )

        # 两条Bezier曲线的8个点的确立，分别送入c1与c2
        unit = lambda a: np.array([np.cos(a), np.sin(a)])
        c1 = np.array(
            [
                start_list[i],
                start_list[i] + l0_list[i] * unit(t0),
                end_list[i] - l1_list[i] * unit(t1),
                end_list[i],
            ]
        )
        c_list.append(c1)
    return c_list


def vehicle_corners(x, y, theta):
    # car的四个坐标点在世界坐标系中的位置
    # 至于为什么不用env.fourVert，结合下面route_collision不难发现：
    # 这里的x，y，theta不是env的，而是PSO生成的，是在用这些判断PSO的轨迹是否会产生碰撞
    L = ENV_CONFIG["carHeight"]
    W = ENV_CONFIG["carWidth"]
    local = np.array(
        [[L / 2, W / 2], [-L / 2, W / 2], [-L / 2, -W / 2], [L / 2, -W / 2]]
    )
    c, s = np.cos(theta), np.sin(theta)
    # ChatGPT写成横坐标形式，但没问题，local转global
    return local @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def route_collision_and_safety(env, samples):
    # 返回PSO生成的轨迹与wall和obsCar的碰撞次数
    from shapely.geometry import Polygon, box

    boundary = box(0, 0, env.parkSize, env.parkSize)
    obstacles = [Polygon(env.fourVertObs1.T), Polygon(env.fourVertObs2.T)]
    count = 0
    minimum_safety = 0.0
    for row in samples:
        # 判断碰撞
        footprint = Polygon(vehicle_corners(*row[:3]))  # 即x，y，theta
        if not boundary.contains(footprint) or any(
            footprint.intersects(o) for o in obstacles
        ):
            count += 1
        # else:  # 无碰撞
        #     # 计算距离障碍物的最小距离
        #     x, y, theta = row[:3]
        #     four_vert = vehicle_corners(x, y, theta)
        #     to_obs_car = env.calcCarObs(four_vert.T)
        #     x_min = np.min(four_vert[:, 0])
        #     x_max = np.max(four_vert[:, 0])
        #     y_min = np.min(four_vert[:, 1])
        #     y_max = np.max(four_vert[:, 1])
        #     to_wall = np.array(
        #         [x_min, env.parkSize - x_max, y_min, env.parkSize - y_max]
        #     )
        #     to_obs_dis = np.concatenate((to_wall, to_obs_car))
        #     not_safe_terms = to_obs_dis < SAFETY_DISTANCE
        #     min_disance = (
        #         -np.min(to_obs_dis[not_safe_terms] - SAFETY_DISTANCE)
        #         if len(to_obs_dis[not_safe_terms])
        #         else 0
        #     )
        #     minimum_safety += min_disance

    return count, minimum_safety


def evaluate(env, start, goal, params, gears):
    # 返回此套params&gears下，得到的Bezier曲线的代价cost，以及曲线本身和相关的control
    c_list = build_controls(start, goal, params, gears)
    if len(c_list) != len(gears):
        raise RuntimeError(
            f"Contorls ({len(c_list)}) and gears ({len(gears)}) do not match. "
        )

    bezier_num = len(c_list)
    curve_list = []
    for i in range(bezier_num):
        a = sample_curve(c_list[i], gears[i], bezier_num)
        curve_list.append(a)

    # Remove duplicate join sample.
    # samples：两半拼成一条轨迹，vertical stack，(2 * n, 6)，注意xy是2维
    samples = np.vstack((curve_list[0], *[curve[1:] for curve in curve_list[1:]]))
    # collision：与障碍物的碰撞次数
    collision, safety_dis = route_collision_and_safety(env, samples)
    # length：近似轨道的总长度
    length = np.sum(np.linalg.norm(np.diff(samples[:, :2], axis=0), axis=1))

    # 以下全和转向角steering相关-----------------------------------------
    # max_steer：最大转向角
    max_steer = np.max(np.abs(samples[:, 4]))
    # Penalize curvature/steering variation and excessive curvature.
    # dsteer每一个-1维的值均为转向角差分值，近似转向角的梯度
    dsteer = np.diff(samples[:, 4])
    # smooth值是转向角梯度的平方，作为cost的一部分，是在抑制比较大的转向，从而实现平滑的轨迹曲线
    smooth = np.sum(dsteer * dsteer)
    # curvature_excess作为cost的一部分，抑制最大转向角，使之不要超过限制范围
    # 个人认为原因是Bezier曲线很容易出现实际真车做不到的曲率
    curvature_excess = max(0.0, max_steer - abs(ENV_CONFIG["delMax"]))
    # Discourage degenerate curves and control handles.
    # 无效轨迹
    if np.min(np.linalg.norm(np.diff(samples[:, :2], axis=0), axis=1)) < 1e-6:
        return (
            1e7,
            samples,
            c_list,
            length,
            smooth,
            collision,
            safety_dis,
            curvature_excess,
        )
    # 这里可以看出，ChatGPT狠狠地抑制了碰撞和越界的情况
    cost = (
        length
        + 1.2 * smooth
        + 100 * safety_dis
        + 1000 * collision
        + 2000 * curvature_excess**2
    )
    return (
        cost,
        samples,
        c_list,
        length,
        smooth,
        collision,
        safety_dis,
        curvature_excess,
    )


def main():
    ParkingEnv = load_environment()
    env = ParkingEnv(**ENV_CONFIG)
    env.reset(seed=SEED)
    # 初始值和终止值
    start = np.array([*env.carGeoLoc.reshape(2), float(env.theta)])
    goal = np.array([*env.targetLoc.reshape(2), float(env.targetTheta)])
    rng = np.random.default_rng(SEED)
    best_overall = None

    # 多加一个单Bezier曲线的loop；实际上感觉可以一直搞下去
    bezier_num = 0
    feasible = False
    while 1:
        bezier_num += 1
        if bezier_num > 4:
            print("Too many Beziers, using suboptimal trajectories.")
            break

        # 建立上下界
        # 拼接点坐标及朝向角
        # 第一条Bezier的上下界
        lower_list = [0.08, 0.08]
        upper_list = [1.6, 1.6]
        for i in range(bezier_num - 1):
            lower_list.extend([0.15, 0.15, -np.pi])
            upper_list.extend([env.parkSize - 0.15, env.parkSize - 0.15, np.pi])
        # 每条Bezier曲线需要的另外两个点的l的范围
        for i in range(bezier_num - 1):
            lower_list.extend([0.08, 0.08])
            upper_list.extend([1.6, 1.6])

        # Bounds around the parking lot. Handle lengths are constrained positive.
        # jx, jy, join_angle, l0, l1, l2, l3，均与Bezier曲线的轨迹有关
        lower = np.array(lower_list)
        upper = np.array(upper_list)

        # 建立档位模式，保证最后一档为倒档R
        gear_options = []
        for i in range(2 ** (bezier_num - 1)):
            gear_i = []
            t_i = i
            for j in range(bezier_num - 1):
                gear_i.append(1 if (t_i % 2 == 1) else -1)
                t_i = t_i // 2
            gear_i.append(-1)
            gear_options.append(gear_i)

        for gears in gear_options:
            pos = rng.uniform(lower, upper, (N_PARTICLES, len(lower_list)))
            vel = rng.uniform(-0.12, 0.12, pos.shape)

            # 跟课上教的一样，分别定义每个个体的最优解pbest，对应的适应度函数值pcost（第0维索引对应每个个体）
            # 以及集体的最优解gbest和适应度函数值gcost
            pbest = pos.copy()
            pcost = np.array([evaluate(env, start, goal, x, gears)[0] for x in pos])
            gi = int(np.argmin(pcost))
            gbest = pbest[gi].copy()
            gcost = float(pcost[gi])
            history = [gcost]
            for it in range(N_ITERATIONS):
                r1 = rng.random(pos.shape)
                r2 = rng.random(pos.shape)
                # PSO更新公式，ChatGPT在这里加了clipping的处理
                vel = 0.72 * vel + 1.45 * r1 * (pbest - pos) + 1.45 * r2 * (gbest - pos)
                vel = np.clip(vel, -0.25, 0.25)
                pos = np.clip(pos + vel, lower, upper)
                costs = np.array([evaluate(env, start, goal, x, gears)[0] for x in pos])
                # 代价更小的更新pbest和pcost
                mask = costs < pcost
                # 切片赋值，直接从pos的地址赋值给pbest的地址，无需copy
                pbest[mask] = pos[mask]
                pcost[mask] = costs[mask]
                gi = int(np.argmin(pcost))
                if pcost[gi] < gcost:
                    gcost = float(pcost[gi])
                    # 变量赋值，仍然需要copy，否则只是对pbest[gi]的引用
                    gbest = pbest[gi].copy()
                history.append(gcost)
            (
                cost,
                samples,
                controls,
                best_len,
                best_smooth,
                best_collision,
                best_safety,
                best_curv,
            ) = evaluate(env, start, goal, gbest, gears)
            feasible = (
                best_collision == 0  # 无碰撞
                and np.max(np.abs(samples[:, 4]))
                <= abs(env.delMax)
                + 1e-5  # 无过limit的转向，因为Bezier曲线的圆弧真实汽车不一定可实现
            )
            print(
                f"Number of Bezier curves: {bezier_num}\n"
                f"Gear {gears}: cost={cost:.3f}, feasible={feasible}\n"
                f"Cost details: length={best_len:.2f}, smooth={best_smooth:.2f}, "
                f"collision={best_collision:.2f}, safety_disance={best_safety:.2f}, "
                f"curvature_excess={best_curv:.2f}\n"
                f"Feasibility details: collision avoidance: {best_collision == 0}, "
                f"steering limit observed: {np.max(np.abs(samples[:, 4])) <= abs(env.delMax) + 1e-5}"
            )
            if (
                best_overall is None  # 刚开始
                or (feasible and not best_overall["feasible"])  # 第一个可行解
                or (
                    feasible == best_overall["feasible"] and cost < best_overall["cost"]
                )  # 最优解，在存在可行解的条件下是最优可行解
            ):
                best_overall = {
                    "cost": cost,
                    "samples": samples,
                    "controls": controls,
                    "gears": gears,
                    "history": history,
                    "feasible": feasible,
                    "beziers": bezier_num,
                }
        if best_overall["feasible"]:
            print(f"Found feasible solution with {bezier_num} Bezier(s).")
            break
        print(f"No feasible solution with {bezier_num} Bezier(s).")

    result = best_overall
    samples = result["samples"]
    np.savez(
        "./2nd_small_success/pso_bezier_trajectory_" + str(SEED) + ".npz",
        trajectory=samples,
        beziers=result["beziers"],
        start_pose=start,
        goal_pose=goal,
        gears=np.asarray(result["gears"]),
        cost=np.array(result["cost"]),
        feasible=np.array(result["feasible"]),
        cost_history=np.asarray(result["history"]),
        seed=np.array(SEED),
        env_config=np.array(ENV_CONFIG, dtype=object),
    )
    np.savez(
        OUTPUT_FILE,
        trajectory=samples,
        beziers=result["beziers"],
        start_pose=start,
        goal_pose=goal,
        gears=np.asarray(result["gears"]),
        cost=np.array(result["cost"]),
        feasible=np.array(result["feasible"]),
        cost_history=np.asarray(result["history"]),
        seed=np.array(SEED),
        env_config=np.array(ENV_CONFIG, dtype=object),
    )
    print(f"\nSelected gear sequence: {result['gears']}")
    print(
        f"Cost: {result['cost']:.3f}; collision/steering feasible: {result['feasible']}"
    )
    print(f"Saved {len(samples)} trajectory samples to {OUTPUT_FILE}")

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_title("Two-segment cubic Bezier PSO plan")
    ax.set_xlim(0, env.parkSize)
    ax.set_ylim(0, env.parkSize)
    ax.set_aspect("equal")
    ax.grid(True)
    for v, col in [
        (env.fourVert, "royalblue"),
        (env.fourVertTarget, "limegreen"),
        (env.fourVertObs1, "gray"),
        (env.fourVertObs2, "gray"),
    ]:
        ax.add_patch(
            PlotPolygon(v.T, closed=True, facecolor=col, edgecolor="black", alpha=0.35)
        )
    ax.plot(samples[:, 0], samples[:, 1], "b-", lw=2, label="Bezier trajectory")
    ax.quiver(
        samples[::12, 0],
        samples[::12, 1],
        np.cos(samples[::12, 2]),
        np.sin(samples[::12, 2]),
        scale=15,
        color="darkorange",
        label="Body heading",
    )
    ax.scatter(start[0], start[1], c="green", label="Start")
    ax.scatter(goal[0], goal[1], c="red", marker="*", s=130, label="Goal")
    ax.legend()
    plt.tight_layout()
    plt.show()
    env.close()


if __name__ == "__main__":
    main()
