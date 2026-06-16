"""Reinforcement learning agent for cube grasp control.

This module provides a RL agent using SAC (Soft Actor-Critic) algorithm
for learning optimal gripper force control.
"""

import numpy as np
import os
from datetime import datetime
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    BaseCallback
)
from stable_baselines3.common.monitor import Monitor
import torch

# 导入环境
from cube_grasp_rl_env import CubeGraspRLEnv


class TensorboardCallback(BaseCallback):
    """自定义 Tensorboard 回调，记录额外信息"""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._grasp_success_count = 0
        self._total_episodes = 0

    def _on_step(self) -> bool:
        # 记录抓取成功次数
        if 'grasp_success' in self.locals.get('infos', [{}])[0]:
            if self.locals['infos'][0]['grasp_success']:
                self._grasp_success_count += 1

        # 记录变形量
        if 'deformation' in self.locals.get('infos', [{}])[0]:
            deformation = self.locals['infos'][0]['deformation']
            self.logger.record('custom/deformation', deformation)

        # 记录刚度
        if 'stiffness' in self.locals.get('infos', [{}])[0]:
            stiffness = self.locals['infos'][0]['stiffness']
            self.logger.record('custom/stiffness', stiffness)

        return True

    def _on_rollout_end(self) -> None:
        # 记录抓取成功率
        if self._total_episodes > 0:
            success_rate = self._grasp_success_count / self._total_episodes
            self.logger.record('custom/grasp_success_rate', success_rate)

        # 重置计数器
        self._grasp_success_count = 0
        self._total_episodes = 0


class GraspRLAgent:
    """抓取强化学习代理

    Parameters
    ----------
    env : gym.Env
        训练环境
    learning_rate : float
        学习率
    buffer_size : int
        经验回放缓冲区大小
    batch_size : int
        批次大小
    tau : float
        软更新系数
    gamma : float
        折扣因子
    n_envs : int
        并行环境数量
    device : str
        设备 ('auto', 'cuda', 'cpu')
    """

    def __init__(
        self,
        env,
        learning_rate: float = 3e-4,
        buffer_size: int = 1_000_000,
        batch_size: int = 256,
        tau: float = 0.005,
        gamma: float = 0.99,
        n_envs: int = 1,
        device: str = 'auto',
    ):
        self.env = env
        self.learning_rate = learning_rate
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.tau = tau
        self.gamma = gamma
        self.n_envs = n_envs
        self.device = device

        # 检测GPU
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {self.device}")

        # 创建并行环境
        if n_envs > 1:
            print(f"创建 {n_envs} 个并行环境...")
            self.vec_env = make_vec_env(
                lambda: env,
                n_envs=n_envs,
                vec_env_cls=SubprocVecEnv,
            )
        else:
            self.vec_env = env

        # 创建 SAC 模型
        self.model = SAC(
            policy="MlpPolicy",
            env=self.vec_env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            batch_size=batch_size,
            tau=tau,
            gamma=gamma,
            verbose=1,
            tensorboard_log="./logs/tensorboard/",
            device=self.device,
            policy_kwargs=dict(
                net_arch=dict(
                    pi=[256, 256],  # 策略网络
                    qf=[256, 256],  # Q 网络
                ),
                activation_fn=torch.nn.ReLU,
            ),
        )

    def train(
        self,
        total_timesteps: int = 100_000,
        eval_freq: int = 1000,
        n_eval_episodes: int = 10,
        save_freq: int = 10_000,
        log_dir: str = "./logs/",
        model_dir: str = "./models/",
    ):
        """训练代理

        Parameters
        ----------
        total_timesteps : int
            总训练步数
        eval_freq : int
            评估频率
        n_eval_episodes : int
            评估时的 episode 数量
        save_freq : int
            模型保存频率
        log_dir : str
            日志目录
        model_dir : str
            模型保存目录
        """
        print(f"  模型保存目录: {model_dir}")
        print(f"  日志目录: {log_dir}")
        # 创建目录
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        # 创建评估环境
        eval_env = Monitor(self.env)

        # 创建回调
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=os.path.join(model_dir, "best"),
            log_path=os.path.join(log_dir, "eval"),
            eval_freq=eval_freq * 500,  # 减少评估频率，每20次评估一次
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
            render=False,
        )

        checkpoint_callback = CheckpointCallback(
            save_freq=save_freq,
            save_path=os.path.join(model_dir, "checkpoints"),
            name_prefix="grasp_sac",
        )

        tensorboard_callback = TensorboardCallback()

        # 开始训练
        print("=" * 60)
        print("开始训练 SAC 代理")
        print(f"  总步数: {total_timesteps}")
        print(f"  学习率: {self.learning_rate}")
        print(f"  批次大小: {self.batch_size}")
        print("  评估频率: 每 " + str(eval_freq * 5) + " 步")
        print("=" * 60)

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=[eval_callback, checkpoint_callback, tensorboard_callback],
            progress_bar=True,
            log_interval=100,  # 每50个episode打印一次
        )

        # 保存最终模型（带时间戳）
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_path = os.path.join(model_dir, f"final_model_{timestamp}")
        self.model.save(final_path)

        # 同时保存一份不带时间戳的副本（方便加载）
        latest_path = os.path.join(model_dir, "final_model")
        self.model.save(latest_path)
        print(f"\n训练完成!")
        print(f"  时间戳模型: {final_path}")
        print(f"  最新模型: {latest_path}")

    def predict(self, observation: np.ndarray, deterministic: bool = True):
        """预测动作

        Parameters
        ----------
        observation : np.ndarray
            观测
        deterministic : bool
            是否使用确定性策略

        Returns
        -------
        np.ndarray
            动作
        """
        action, _ = self.model.predict(observation, deterministic=deterministic)
        return action

    def save(self, path: str):
        """保存模型"""
        self.model.save(path)
        print(f"模型已保存到: {path}")

    def load(self, path: str):
        """加载模型"""
        # 使用并行环境（如果存在）
        env_to_use = self.vec_env if hasattr(self, 'vec_env') else self.env
        self.model = SAC.load(path, env=env_to_use)
        print(f"模型已加载: {path}")

    def evaluate(self, n_episodes: int = 10, render: bool = True):
        """评估代理

        Parameters
        ----------
        n_episodes : int
            评估的 episode 数量
        render : bool
            是否渲染

        Returns
        -------
        dict
            评估结果
        """
        results = {
            'episode_rewards': [],
            'episode_lengths': [],
            'grasp_success': [],
            'final_deformation': [],
        }

        for episode in range(n_episodes):
            obs, info = self.env.reset()
            episode_reward = 0
            episode_length = 0
            grasp_success = False

            while True:
                action = self.predict(obs)
                obs, reward, done, truncated, info = self.env.step(action)

                episode_reward += reward
                episode_length += 1

                if info.get('grasp_success', False):
                    grasp_success = True

                if done or truncated:
                    break

            results['episode_rewards'].append(episode_reward)
            results['episode_lengths'].append(episode_length)
            results['grasp_success'].append(grasp_success)
            results['final_deformation'].append(info.get('deformation', 0))

            print(f"Episode {episode + 1}/{n_episodes}: "
                  f"reward={episode_reward:.2f}, "
                  f"length={episode_length}, "
                  f"grasp_success={grasp_success}")

        # 计算统计信息
        results['mean_reward'] = np.mean(results['episode_rewards'])
        results['std_reward'] = np.std(results['episode_rewards'])
        results['mean_length'] = np.mean(results['episode_lengths'])
        results['success_rate'] = np.mean(results['grasp_success'])
        results['mean_deformation'] = np.mean(results['final_deformation'])

        print("\n" + "=" * 60)
        print("评估结果:")
        print(f"  平均奖励: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"  平均长度: {results['mean_length']:.1f}")
        print(f"  抓取成功率: {results['success_rate']:.1%}")
        print(f"  平均变形量: {results['mean_deformation']:.6f} m")
        print("=" * 60)

        return results


class GraspRLAgentWithCurriculum(GraspRLAgent):
    """带课程学习的抓取强化学习代理

    课程学习策略:
    1. 阶段 1: 固定刚度 (简单)
    2. 阶段 2: 小范围刚度变化 (中等)
    3. 阶段 3: 全范围刚度变化 (困难)
    """

    def __init__(self, env, n_envs=1, device='auto', **kwargs):
        super().__init__(env, n_envs=n_envs, device=device, **kwargs)
        self.curriculum_stage = 0
        self.stiffness_ranges = [
            (5000, 15000),    # 阶段 1: 固定刚度
            (1000, 30000),    # 阶段 2: 小范围
            (100, 50000),     # 阶段 3: 全范围
        ]

    def train_with_curriculum(
        self,
        timesteps_per_stage: int = 50_000,
        **kwargs
    ):
        """使用课程学习训练

        Parameters
        ----------
        timesteps_per_stage : int
            每个阶段的训练步数
        **kwargs
            传递给 train() 的其他参数
        """
        for stage in range(3):
            print("\n" + "=" * 60)
            print(f"课程学习阶段 {stage + 1}/3")
            print(f"刚度范围: {self.stiffness_ranges[stage]}")
            print("=" * 60)

            self.curriculum_stage = stage

            # 更新环境的刚度范围
            if hasattr(self.env, 'set_stiffness_range'):
                self.env.set_stiffness_ranges(*self.stiffness_ranges[stage])

            # 训练
            self.train(total_timesteps=timesteps_per_stage, **kwargs)

        print("\n课程学习完成!")


def create_agent(env, agent_type: str = "basic", n_envs: int = 1, device: str = 'auto', **kwargs):
    """创建代理

    Parameters
    ----------
    env : gym.Env
        训练环境
    agent_type : str
        代理类型: "basic" 或 "curriculum"
    n_envs : int
        并行环境数量
    device : str
        设备 ('auto', 'cuda', 'cpu')
    **kwargs
        传递给代理的其他参数

    Returns
    -------
    GraspRLAgent
        代理实例
    """
    if agent_type == "basic":
        return GraspRLAgent(env, n_envs=n_envs, device=device, **kwargs)
    elif agent_type == "curriculum":
        return GraspRLAgentWithCurriculum(env, n_envs=n_envs, device=device, **kwargs)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")
