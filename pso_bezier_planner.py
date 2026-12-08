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
    "parkSize": 5,
    "wheelbase": 0.8,
    "carWidth": 0.5,
    "carHeight": 1.0,
    "velMin": -0.5,
    "velMax": 0.5,
    "delMin": -np.pi / 4,
    "delMax": np.pi / 4,
    "accMin": -3,
    "accMax": 3,
    "omgMin": -np.pi / 8,
    "omgMax": np.pi / 8,
    "timestep": 0.1,
}
SEED = 406  # 406, 613
N_PARTICLES = 48
N_ITERATIONS = 120
N_SAMPLES_PER_SEGMENT = 150
# The planner evaluates all four two-segment gear combinations.
# 本算法只打算用2条Bezier曲线实现从随机初始点到理想终点
# 所以换挡只可能有4种情况，同时又是个倒车算法，因此只剩2种
GEAR_OPTIONS = [(1, -1), (-1, -1)]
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


def sample_curve(control, gear):
    # 根据control给出的四个坐标点，和gear给出的D档或者R档模式
    # 计算出这一段四点定义的Bezier曲线的：
    # 坐标xy，车辆朝向角theta（即heading），曲率curvature，转向角steering，以及D或R档
    us = np.linspace(0, 1, N_SAMPLES_PER_SEGMENT)  # (n, )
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


def build_controls(start, goal, params, gears):
    # params为PSO的一个粒子选定的一个解
    # start，goal和gears均为已知
    # 某种程度上，gears（两曲线的档位）也可以认为是解的一维
    # params拆解成：jx, jy, join_angle, l0, l1, l2, l3
    # c1，c2，分别对应了，两条四点定义的Bezier曲线的四个点，所以一共定义了8个点
    # 其中，两条Bezier曲线的连接点为(jx, jy)，切向角为join_angle
    # l1，l2，l3，l4分别与8个点其中的四个的位置判定有关
    # 简化版总结：PSO决定了从start到goal的轨迹
    jx, jy, join_angle, l0, l1, l2, l3 = params
    join = np.array([jx, jy])
    start_xy = start[:2]
    goal_xy = goal[:2]
    # 两条Bezier曲线的起始点，共四个点所
    # 对应的汽车朝向角heading，即theta
    t0 = start[2] if gears[0] > 0 else wrap(start[2] + np.pi)
    t1 = join_angle
    t2 = join_angle if gears[0] == gears[1] else wrap(join_angle + np.pi)
    t3 = goal[2] if gears[1] > 0 else wrap(goal[2] + np.pi)

    # 两条Bezier曲线的8个点的确立，分别送入c1与c2
    unit = lambda a: np.array([np.cos(a), np.sin(a)])
    c1 = np.array([start_xy, start_xy + l0 * unit(t0), join - l1 * unit(t1), join])
    c2 = np.array([join, join + l2 * unit(t2), goal_xy - l3 * unit(t3), goal_xy])
    return c1, c2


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


def route_collision(env, samples):
    # 返回PSO生成的轨迹与wall和obsCar的碰撞次数
    from shapely.geometry import Polygon, box

    boundary = box(0, 0, env.parkSize, env.parkSize)
    obstacles = [Polygon(env.fourVertObs1.T), Polygon(env.fourVertObs2.T)]
    count = 0
    for row in samples:
        footprint = Polygon(vehicle_corners(*row[:3]))  # 即x，y，theta
        if not boundary.contains(footprint) or any(
            footprint.intersects(o) for o in obstacles
        ):
            count += 1
    return count


def evaluate(env, start, goal, params, gears):
    # 返回此套params&gears下，得到的Bezier曲线的代价cost，以及曲线本身和相关的control
    # 估计是fitness function的一部分
    c1, c2 = build_controls(start, goal, params, gears)
    # a，b：build_controls生成的四点定义的Bezier曲线两部分的近似轨迹
    # gears的四种切换模式似乎是PSO试出来的
    a = sample_curve(c1, gears[0])
    b = sample_curve(c2, gears[1])
    # Remove duplicate join sample.
    # samples：两半拼成一条轨迹，vertical stack，(2 * n, 6)，注意xy是2维
    samples = np.vstack([a, b[1:]])
    # collision：与障碍物的碰撞次数
    collision = route_collision(env, samples)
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
        return 1e7, samples, (c1, c2)
    # 这里可以看出，ChatGPT狠狠地抑制了碰撞和越界的情况
    cost = length + 1.2 * smooth + 1000 * collision + 2000 * curvature_excess**2
    return cost, samples, (c1, c2), length, smooth, collision, curvature_excess


def main():
    ParkingEnv = load_environment()
    env = ParkingEnv(**ENV_CONFIG)
    env.reset(seed=SEED)
    # 初始值和终止值
    start = np.array([*env.carGeoLoc.reshape(2), float(env.theta)])
    goal = np.array([*env.targetLoc.reshape(2), float(env.targetTheta)])
    rng = np.random.default_rng(SEED)
    best_overall = None

    # Bounds around the parking lot. Handle lengths are constrained positive.
    # jx, jy, join_angle, l0, l1, l2, l3，均与Bezier曲线的轨迹有关
    lower = np.array([0.15, 0.15, -np.pi, 0.08, 0.08, 0.08, 0.08])
    upper = np.array(
        [env.parkSize - 0.15, env.parkSize - 0.15, np.pi, 1.6, 1.6, 1.6, 1.6]
    )

    for gears in GEAR_OPTIONS:
        pos = rng.uniform(lower, upper, (N_PARTICLES, 7))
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
        cost, samples, controls, best_len, best_smoo, best_coll, best_curv = evaluate(
            env, start, goal, gbest, gears
        )
        feasible = (
            route_collision(env, samples) == 0  # 无碰撞
            and np.max(np.abs(samples[:, 4]))
            <= abs(env.delMax)
            + 1e-5  # 无过limit的转向，因为Bezier曲线的圆弧真实汽车不一定可实现
        )
        print(
            f"Gear {gears}: cost={cost:.3f}, feasible={feasible}\n"
            f"cost details: length={best_len}, smooth={best_smoo}, "
            f"collision={best_coll}, curvature_excess={best_curv}"
        )
        if (
            best_overall is None  # 刚开始
            or (feasible and not best_overall["feasible"])  # 第一个可行解
            or (
                feasible == best_overall["feasible"] and cost < best_overall["cost"]
            )  # 最佳可行解
        ):
            best_overall = {
                "cost": cost,
                "samples": samples,
                "controls": controls,
                "gears": gears,
                "history": history,
                "feasible": feasible,
            }

    result = best_overall
    samples = result["samples"]
    np.savez(
        "./2nd_small_success/pso_bezier_trajectory_" + str(SEED) + ".npz",
        trajectory=samples,
        start_pose=start,
        goal_pose=goal,
        control1=result["controls"][0],
        control2=result["controls"][1],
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
        start_pose=start,
        goal_pose=goal,
        control1=result["controls"][0],
        control2=result["controls"][1],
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
