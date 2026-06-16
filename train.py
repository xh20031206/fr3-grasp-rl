"""Training script for the cube grasp RL agent.

Usage:
    # 阶段1: 刚性物体夹取训练
    python train.py --mode grasp --timesteps 50000
    # 模型保存到: ./models/stage1_grasp/

    # 阶段2: 刚性物体夹取+抬起训练
    python train.py --mode grasp_lift --timesteps 100000 --model ./models/stage1_grasp/final_model
    # 模型保存到: ./models/stage2_grasp_lift/

    # 阶段3: 柔性物体夹取训练
    python train.py --mode flexible_grasp --timesteps 100000 --model ./models/stage2_grasp_lift/final_model
    # 模型保存到: ./models/stage3_flexible_grasp/

    # 阶段4: 柔性物体抓取+抬起训练（推荐）
    python train.py --mode flexible_grasp_lift --timesteps 200000 --model ./models/stage3_flexible_grasp/final_model
    # 模型保存到: ./models/stage4_flexible_grasp_lift/

    # 阶段5: 多形状物体训练（新增）
    python train.py --mode multi_shape --timesteps 200000 --model ./models/stage4_flexible_grasp_lift/final_model
    # 模型保存到: ./models/stage5_multi_shape/

    # 评估和演示
    python train.py --mode evaluate --model ./models/stage4_flexible_grasp_lift/final_model
    python train.py --mode demo --model ./models/stage4_flexible_grasp_lift/final_model
"""

import argparse
import os
import sys
from cube_grasp_rl_env import CubeGraspRLEnv
from multi_shape_grasp_env import MultiShapeGraspEnv
from rl_agent import GraspRLAgent, GraspRLAgentWithCurriculum, create_agent


def train(args):
    """训练代理"""
    print("=" * 60)
    print("训练模式")
    print("=" * 60)

    # 创建环境
    env = CubeGraspRLEnv(render_mode='human', max_steps=500)

    # 创建代理
    if args.curriculum:
        agent = create_agent(env, agent_type="curriculum")
        agent.train_with_curriculum(
            timesteps_per_stage=args.timesteps // 3,
            eval_freq=args.eval_freq,
            save_freq=args.save_freq,
        )
    else:
        agent = create_agent(env, agent_type="basic",
                           learning_rate=args.learning_rate,
                           buffer_size=args.buffer_size,
                           batch_size=args.batch_size)
        agent.train(
            total_timesteps=args.timesteps,
            eval_freq=args.eval_freq,
            save_freq=args.save_freq,
        )

    env.close()


def train_grasp(args):
    """刚性物体夹取训练

    机械臂直接处于抓取位置，RL agent 只学习夹取动作。
    训练时间更短，收敛更快。
    """
    print("=" * 60)
    print("刚性物体夹取训练模式")
    print("=" * 60)
    print("特点:")
    print("  - 机械臂直接处于抓取位置（立方体上方 5mm）")
    print("  - RL agent 只学习夹爪力矩控制")
    print("  - 训练时间短，收敛快")
    print(f"  - 并行环境数: {args.n_envs}")
    print(f"  - 设备: {args.device}")
    if args.model:
        print(f"  - 加载模型继续训练: {args.model}")
    print("=" * 60)

    # 创建环境 (render_mode=None 关闭可视化，verbose=False 减少打印)
    env = CubeGraspRLEnv(render_mode=None, max_steps=200, grasp_only=True, flexible=False, verbose=False)

    # 创建代理
    agent = create_agent(env, agent_type="basic",
                       learning_rate=args.learning_rate,
                       buffer_size=args.buffer_size,
                       batch_size=args.batch_size,
                       n_envs=args.n_envs,
                       device=args.device)

    # 加载模型继续训练
    if args.model:
        print(f"加载模型: {args.model}")
        agent.load(args.model)

    # 训练 (保存到 stage1_grasp 文件夹)
    agent.train(
        total_timesteps=args.timesteps,
        eval_freq=args.eval_freq,
        save_freq=args.save_freq,
        model_dir="./models/stage1_grasp/",
        log_dir="./logs/stage1_grasp/",
    )

    env.close()


def train_grasp_and_lift(args):
    """刚性物体夹取+抬起训练

    夹取成功后自动抬起，测试抓取稳定性。
    """
    print("=" * 60)
    print("刚性物体夹取+抬起训练模式")
    print("=" * 60)
    print("特点:")
    print("  - 机械臂直接处于抓取位置（立方体上方 5mm）")
    print("  - RL agent 学习夹爪力矩控制")
    print("  - 夹取成功后自动抬起（10cm）")
    print("  - 测试抓取稳定性")
    print(f"  - 并行环境数: {args.n_envs}")
    print(f"  - 设备: {args.device}")
    if args.model:
        print(f"  - 加载模型继续训练: {args.model}")
    print("=" * 60)

    # 创建环境 (render_mode=None 关闭可视化，verbose=False 减少打印)
    env = CubeGraspRLEnv(render_mode=None, max_steps=300, grasp_only=False, flexible=False, verbose=False)

    # 创建代理
    agent = create_agent(env, agent_type="basic",
                       learning_rate=args.learning_rate,
                       buffer_size=args.buffer_size,
                       batch_size=args.batch_size,
                       n_envs=args.n_envs,
                       device=args.device)

    # 加载模型继续训练
    if args.model:
        print(f"加载模型: {args.model}")
        agent.load(args.model)

    # 训练 (保存到 stage2_grasp_lift 文件夹)
    agent.train(
        total_timesteps=args.timesteps,
        eval_freq=args.eval_freq,
        save_freq=args.save_freq,
        model_dir="./models/stage2_grasp_lift/",
        log_dir="./logs/stage2_grasp_lift/",
    )

    env.close()


def train_flexible_grasp(args):
    """柔性物体夹取训练

    物体参数随机化，增加形变约束与滑移检测。
    """
    print("=" * 60)
    print("柔性物体夹取训练模式")
    print("=" * 60)
    print("特点:")
    print("  - 物体参数随机化（刚度、摩擦、尺寸）")
    print("  - 增加形变约束与滑移检测")
    print("  - 训练稳定夹取策略")
    print(f"  - 并行环境数: {args.n_envs}")
    print(f"  - 设备: {args.device}")
    if args.model:
        print(f"  - 加载模型继续训练: {args.model}")
    print("=" * 60)

    # 创建环境 (render_mode=None 关闭可视化，verbose=False 减少打印)
    env = CubeGraspRLEnv(render_mode=None, max_steps=200, grasp_only=True, flexible=True, verbose=False)

    # 创建代理
    agent = create_agent(env, agent_type="basic",
                       learning_rate=args.learning_rate,
                       buffer_size=args.buffer_size,
                       batch_size=args.batch_size,
                       n_envs=args.n_envs,
                       device=args.device)

    # 加载模型继续训练
    if args.model:
        print(f"加载模型: {args.model}")
        agent.load(args.model)

    # 训练 (保存到 stage3_flexible_grasp 文件夹)
    agent.train(
        total_timesteps=args.timesteps,
        eval_freq=args.eval_freq,
        save_freq=args.save_freq,
        model_dir="./models/stage3_flexible_grasp/",
        log_dir="./logs/stage3_flexible_grasp/",
    )

    env.close()


def train_flexible_grasp_lift(args):
    """柔性物体抓取+抬起训练（推荐主训练模式）

    全流程随机化训练，目标：稳定抬起柔性物体。
    """
    print("=" * 60)
    print("柔性物体抓取+抬起训练模式（推荐）")
    print("=" * 60)
    print("特点:")
    print("  - 全流程随机化训练")
    print("  - 物体参数随机化（刚度、摩擦、尺寸）")
    print("  - 增加形变约束与滑移检测")
    print("  - 夹取成功后自动抬起（10cm）")
    print("  - 目标：稳定抬起柔性物体")
    print(f"  - 并行环境数: {args.n_envs}")
    print(f"  - 设备: {args.device}")
    if args.model:
        print(f"  - 加载模型继续训练: {args.model}")
    print("=" * 60)

    # 创建环境 (render_mode=None 关闭可视化，verbose=False 减少打印)
    env = CubeGraspRLEnv(render_mode=None, max_steps=300, grasp_only=False, flexible=True, verbose=False)

    # 创建代理
    agent = create_agent(env, agent_type="basic",
                       learning_rate=args.learning_rate,
                       buffer_size=args.buffer_size,
                       batch_size=args.batch_size,
                       n_envs=args.n_envs,
                       device=args.device)

    # 加载模型继续训练
    if args.model:
        print(f"加载模型: {args.model}")
        agent.load(args.model)

    # 训练 (保存到 stage4_flexible_grasp_lift 文件夹)
    agent.train(
        total_timesteps=args.timesteps,
        eval_freq=args.eval_freq,
        save_freq=args.save_freq,
        model_dir="./models/stage4_flexible_grasp_lift/",
        log_dir="./logs/stage4_flexible_grasp_lift/",
    )

    env.close()


def evaluate(args):
    """评估代理"""
    print("=" * 60)
    print("评估模式")
    print("=" * 60)

    if not args.model:
        print("错误: 请指定模型路径 (--model)")
        sys.exit(1)

    # 创建环境
    env = CubeGraspRLEnv(render_mode='human', max_steps=500,
                        grasp_only=args.grasp_only, flexible=args.flexible)

    # 创建代理并加载模型
    agent = create_agent(env, agent_type="basic")
    agent.load(args.model)

    # 评估（带详细信息）
    results = evaluate_with_details(
        agent=agent,
        env=env,
        n_episodes=args.eval_episodes,
        render=True
    )

    env.close()

    return results


def evaluate_with_details(agent, env, n_episodes=10, render=True):
    """带详细信息的评估

    打印每个episode的：
    - 抓取成功/失败
    - 滑落检测
    - 奖励分解
    - 力矩变化
    """
    import numpy as np
    results = {
        'episode_rewards': [],
        'episode_lengths': [],
        'grasp_success': [],
        'slip_detected': [],
        'final_deformation': [],
        'anomaly_counts': [],
    }

    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        grasp_success = False
        slip_count = 0
        slip_details = []

        print(f"\n{'='*60}")
        print(f"Episode {episode + 1}/{n_episodes}")
        print(f"  刚度: {info.get('stiffness', 0):.0f} N/m")
        print(f"  柔性模式: {info.get('flexible', False)}")
        print(f"{'='*60}")

        while True:
            action = agent.predict(obs)
            obs, reward, done, truncated, info = env.step(action)

            episode_reward += reward
            episode_length += 1

            # 检测抓取成功
            if info.get('grasp_success', False):
                grasp_success = True

            # 检测滑落（基于奖励变化）
            if reward < -5.0:  # 大惩罚通常表示滑落
                slip_count += 1
                if len(slip_details) < 3:  # 只记录前3次
                    slip_details.append(f"步骤{episode_length}: 奖励={reward:.2f}")

            # 记录异常检测次数
            anomaly_count = info.get('anomaly_count', 0)

            # 每50步打印一次状态（包括力矩、异常检测、触觉信息）
            if episode_length % 50 == 0:
                # 获取力矩信息
                torque_delta = info.get('torque_delta', 0)
                kp = info.get('kp', 0)
                target_torque = info.get('target_torque', 0)
                # 异常检测信息
                anomaly = info.get('anomaly_detected', False)
                anomaly_count = info.get('anomaly_count', 0)

                # 获取右侧触觉传感器数据
                finger_info = env.tactile_sensor.get_finger_contact_info()
                right_forces = [
                    finger_info['right']['forces']['center'],
                    finger_info['right']['forces']['top'],
                    finger_info['right']['forces']['bottom'],
                    finger_info['right']['forces']['left'],
                    finger_info['right']['forces']['right'],
                ]

                print(f"  步骤 {episode_length}: 奖励={reward:.2f}, 累计={episode_reward:.2f}, "
                      f"力矩={target_torque:.1f}N·m, "
                      f"异常={'✓' if anomaly else '✗'}({anomaly_count}次), "
                      f"右指触觉=[{right_forces[0]:.1f},{right_forces[1]:.1f},{right_forces[2]:.1f},{right_forces[3]:.1f},{right_forces[4]:.1f}]N")

            if done or truncated:
                break

        # 记录结果
        results['episode_rewards'].append(episode_reward)
        results['episode_lengths'].append(episode_length)
        results['grasp_success'].append(grasp_success)
        results['slip_detected'].append(slip_count > 0)
        results['final_deformation'].append(info.get('deformation', 0))
        results['anomaly_counts'].append(anomaly_count)

        # 打印episode总结
        print(f"\nEpisode {episode + 1} 总结:")
        print(f"  总奖励: {episode_reward:.2f}")
        print(f"  步数: {episode_length}")
        print(f"  抓取成功: {'✓' if grasp_success else '✗'}")
        print(f"  滑落检测: {'✓ 检测到' if slip_count > 0 else '✗ 未检测到'} ({slip_count}次)")
        if slip_details:
            print(f"  滑落详情: {', '.join(slip_details)}")
        print(f"  最终变形: {info.get('deformation', 0):.6f} m")
        print(f"  最终力矩增量: {info.get('torque_delta', 0):.3f}")
        print(f"  最终kp: {info.get('kp', 0):.1f}")
        # 计算最终实际力矩
        final_torque = info.get('kp', 0) * 0.04 * (1.0 - action[0]) if len(action) > 0 else 0
        print(f"  最终实际力矩: {final_torque:.2f} N·m")
        # 异常检测统计
        print(f"  异常检测次数: {info.get('anomaly_count', 0)}次")
        print(f"  最终异常状态: {'✓ 检测到' if info.get('anomaly_detected', False) else '✗ 未检测到'}")

    # 计算统计信息
    results['mean_reward'] = np.mean(results['episode_rewards'])
    results['std_reward'] = np.std(results['episode_rewards'])
    results['mean_length'] = np.mean(results['episode_lengths'])
    results['success_rate'] = np.mean(results['grasp_success'])
    results['slip_rate'] = np.mean(results['slip_detected'])
    results['mean_deformation'] = np.mean(results['final_deformation'])

    print("\n" + "=" * 60)
    print("评估结果汇总:")
    print("=" * 60)
    print(f"  平均奖励: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"  平均长度: {results['mean_length']:.1f}")
    print(f"  抓取成功率: {results['success_rate']:.1%}")
    print(f"  滑落检测率: {results['slip_rate']:.1%}")
    print(f"  平均变形量: {results['mean_deformation']:.6f} m")
    # 异常检测统计
    if 'anomaly_counts' in results:
        avg_anomaly = np.mean(results['anomaly_counts'])
        print(f"  平均异常检测次数: {avg_anomaly:.1f}次/episode")
    print("=" * 60)

    return results


def demo(args):
    """演示模式"""
    print("=" * 60)
    print("演示模式")
    print("=" * 60)

    if not args.model:
        print("错误: 请指定模型路径 (--model)")
        sys.exit(1)

    # 创建环境
    env = CubeGraspRLEnv(render_mode='human', max_steps=500,
                        grasp_only=args.grasp_only, flexible=args.flexible)

    # 创建代理并加载模型
    agent = create_agent(env, agent_type="basic")
    agent.load(args.model)

    # 演示不同刚度
    stiffness_values = [100, 1000, 10000, 50000]

    for stiffness in stiffness_values:
        print(f"\n刚度: {stiffness} N/m")
        env.set_stiffness(stiffness)

        obs, info = env.reset()
        total_reward = 0

        for step in range(500):
            action = agent.predict(obs)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            if done or truncated:
                break

        print(f"  总奖励: {total_reward:.2f}")
        print(f"  抓取成功: {info.get('grasp_success', False)}")
        print(f"  变形量: {info.get('deformation', 0):.6f} m")

        import time
        time.sleep(1)

    env.close()


def random_demo(args):
    """随机策略演示"""
    print("=" * 60)
    print("随机策略演示")
    print("=" * 60)

    # 创建环境
    env = CubeGraspRLEnv(render_mode='human', max_steps=500,
                        grasp_only=args.grasp_only, flexible=args.flexible)

    # 测试不同刚度
    stiffness_values = [100, 1000, 10000, 50000]

    for stiffness in stiffness_values:
        print(f"\n刚度: {stiffness} N/m")
        env.set_stiffness(stiffness)

        obs, info = env.reset()
        total_reward = 0

        for step in range(200):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            if done or truncated:
                break

        print(f"  总奖励: {total_reward:.2f}")
        print(f"  抓取成功: {info.get('grasp_success', False)}")

        import time
        time.sleep(1)

    env.close()


def train_multi_shape(args):
    """多形状物体训练

    使用多种物体形状进行训练，提升策略的泛化能力。
    支持的形状：cube, sphere, cylinder, small_cube, large_cube, rectangular, ellipsoid
    """
    print("=" * 60)
    print("多形状物体训练模式")
    print("=" * 60)
    print("特点:")
    print("  - 支持7种不同物体形状")
    print("  - 训练时随机化形状")
    print("  - 提升策略泛化能力")
    print("  - 纯触觉感知，不依赖物体形状信息")
    print(f"  - 并行环境数: {args.n_envs}")
    print(f"  - 设备: {args.device}")
    if args.model:
        print(f"  - 加载模型继续训练: {args.model}")
    print("=" * 60)

    # 创建多形状环境
    env = MultiShapeGraspEnv(
        render_mode=None,
        max_steps=300,
        grasp_only=False,
        flexible=True,
        multi_shape=True,
        randomize_shape=True,
        verbose=False
    )

    # 创建代理
    agent = create_agent(env, agent_type="basic",
                       learning_rate=args.learning_rate,
                       buffer_size=args.buffer_size,
                       batch_size=args.batch_size,
                       n_envs=args.n_envs,
                       device=args.device)

    # 加载模型继续训练
    if args.model:
        print(f"加载模型: {args.model}")
        agent.load(args.model)

    # 训练
    agent.train(
        total_timesteps=args.timesteps,
        eval_freq=args.eval_freq,
        save_freq=args.save_freq,
        model_dir="./models/stage5_multi_shape/",
        log_dir="./logs/stage5_multi_shape/",
    )

    env.close()


def evaluate_multi_shape(args):
    """评估多形状物体抓取效果"""
    print("=" * 60)
    print("多形状物体评估模式")
    print("=" * 60)

    if not args.model:
        print("错误: 请指定模型路径 (--model)")
        sys.exit(1)

    # 创建多形状环境
    env = MultiShapeGraspEnv(
        render_mode='human',
        max_steps=500,
        grasp_only=False,
        flexible=True,
        multi_shape=True,
        randomize_shape=False,
        verbose=True
    )

    # 创建代理并加载模型
    agent = create_agent(env, agent_type="basic")
    agent.load(args.model)

    # 测试每种形状
    shapes = env.get_supported_shapes()
    results = {}

    for shape in shapes:
        print(f"\n{'='*60}")
        print(f"测试形状: {shape}")
        print(f"{'='*60}")

        env.set_shape(shape)
        obs, info = env.reset()
        total_reward = 0
        grasp_success = False

        for step in range(500):
            action = agent.predict(obs)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            if info.get('grasp_success', False):
                grasp_success = True

            if done or truncated:
                break

        results[shape] = {
            'reward': total_reward,
            'success': grasp_success,
            'steps': step + 1,
        }

        print(f"  总奖励: {total_reward:.2f}")
        print(f"  抓取成功: {'✓' if grasp_success else '✗'}")
        print(f"  步数: {step + 1}")

    # 打印汇总
    print("\n" + "=" * 60)
    print("多形状评估结果汇总:")
    print("=" * 60)
    print(f"{'形状':<15} {'奖励':<12} {'成功':<8} {'步数':<8}")
    print("-" * 45)
    for shape, result in results.items():
        print(f"{shape:<15} {result['reward']:<12.2f} {'✓' if result['success'] else '✗':<8} {result['steps']:<8}")

    success_count = sum(1 for r in results.values() if r['success'])
    print(f"\n总成功率: {success_count}/{len(results)} ({success_count/len(results)*100:.1f}%)")
    print("=" * 60)

    env.close()
    return results


def main():
    parser = argparse.ArgumentParser(description="FR3 立方体抓取强化学习训练")

    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "evaluate", "demo", "random",
                "grasp", "grasp_lift",
                "flexible_grasp", "flexible_grasp_lift",
                "multi_shape", "evaluate_multi_shape"],
        help="运行模式"
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=100000,
        help="训练总步数"
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="学习率"
    )

    parser.add_argument(
        "--buffer-size",
        type=int,
        default=1000000,
        help="经验回放缓冲区大小"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="批次大小"
    )

    parser.add_argument(
        "--eval-freq",
        type=int,
        default=5000,
        help="评估频率"
    )

    parser.add_argument(
        "--save-freq",
        type=int,
        default=10000,
        help="模型保存频率"
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="模型路径 (用于评估和演示)"
    )

    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=10,
        help="评估时的 episode 数量"
    )

    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="使用课程学习"
    )

    parser.add_argument(
        "--grasp-only",
        action="store_true",
        help="只训练夹取，不抬起"
    )

    parser.add_argument(
        "--flexible",
        action="store_true",
        help="启用柔性物体模式"
    )

    parser.add_argument(
        "--n-envs",
        type=int,
        default=10,
        help="并行环境数量 (默认: 10)"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="设备选择 (默认: auto)"
    )

    args = parser.parse_args()

    # 根据模式运行
    if args.mode == "train":
        train(args)
    elif args.mode == "evaluate":
        evaluate(args)
    elif args.mode == "demo":
        demo(args)
    elif args.mode == "random":
        random_demo(args)
    elif args.mode == "grasp":
        train_grasp(args)
    elif args.mode == "grasp_lift":
        train_grasp_and_lift(args)
    elif args.mode == "flexible_grasp":
        train_flexible_grasp(args)
    elif args.mode == "flexible_grasp_lift":
        train_flexible_grasp_lift(args)
    elif args.mode == "multi_shape":
        train_multi_shape(args)
    elif args.mode == "evaluate_multi_shape":
        evaluate_multi_shape(args)
    else:
        print(f"未知模式: {args.mode}")
        sys.exit(1)


if __name__ == "__main__":
    main()
