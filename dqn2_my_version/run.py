# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/dqn/#dqn_ataripy
import os
import sys
import random
import time
from dataclasses import dataclass
from collections import deque
import tqdm

import gymnasium as gym
import ale_py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch.utils.tensorboard import SummaryWriter

from cleanrl_utils.atari_wrappers import (
    ClipRewardEnv,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)
from cleanrl_utils.buffers import ReplayBuffer




@dataclass
class Args:
    exp_name: str = "dqn_atari"
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Algorithm specific arguments
    env_id: str = "ALE/Pong-v5"
    """the id of the environment"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    learning_rate: float = 1e-4
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments"""
    buffer_size: int = 50000
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 1.0
    """the target network update rate"""
    target_network_frequency: int = 1000
    """the timesteps it takes to update the target network"""
    batch_size: int = 32
    """the batch size of sample from the reply memory"""
    start_e: float = 1
    """the starting epsilon for exploration"""
    end_e: float = 0.01
    """the ending epsilon for exploration"""
    exploration_fraction: float = 0.10
    """the fraction of `total-timesteps` it takes from start-e to go end-e"""
    learning_starts: int = 5000
    """timestep to start learning"""
    train_frequency: int = 4
    """the frequency of training"""
    n_steps: int = 3
    """the number of steps for multi-step target"""


def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)

        env = NoopResetEnv(env, noop_max=30)
        env = MaxAndSkipEnv(env, skip=4)
        env = EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)
        env = ClipRewardEnv(env)
        env = gym.wrappers.ResizeObservation(env, (84, 84))
        env = gym.wrappers.GrayscaleObservation(env) #改名了
        env = gym.wrappers.FrameStackObservation(env, 4) #也改名了

        env.action_space.seed(seed)
        return env

    return thunk


# ALGO LOGIC: initialize agent here:
class QNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, env.single_action_space.n),
        )

    def forward(self, x):
        return self.network(x / 255.0)


def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)

def get_n_step_transition(n_step_buffer, gamma):
    n_step_reward = 0.0
    n_step_done = False
    n_step_next_obs = n_step_buffer[-1][3]

    for step_idx, transition in enumerate(n_step_buffer):
        _, _, reward, next_obs, done = transition

        n_step_reward += (gamma ** step_idx) * reward

        if done:
            n_step_done = True
            n_step_next_obs = next_obs
            break

    first_obs, first_action, _, _, _ = n_step_buffer[0]

    return first_obs, first_action, n_step_reward, n_step_next_obs, n_step_done


def run_experiment(task_code: str, replay: bool =True, has_target_net: bool =True, double_dqn: bool = False, multi_step_target: bool = False, env_id: str ="ALE/Pong-v5"):
    gym.register_envs(ale_py)
    args = Args()
    args.env_id = env_id
    
    config_name = (
        f"{task_code}"
        f"_replay_{replay}"
        f"_target_{has_target_net}"
        f"_doubleDQN_{double_dqn}"
        f"_nstep_{args.n_steps if multi_step_target else 1}"
    )
    run_name = f"{args.env_id}__{args.exp_name}__{config_name}__seed_{args.seed}__{int(time.time())}"

    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % (
            "\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])
            + f"\n|replay|{replay}|"
            + f"\n|has_target_net|{has_target_net}|"
            + f"\n|double_dqn|{double_dqn}|"
            + f"\n|multi_step_target|{multi_step_target}|"
            + f"\n|effective_n_steps|{args.n_steps if multi_step_target else 1}|"
        ),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    if torch.cuda.is_available() :
        device = 'cuda'
    elif torch.backends.mps.is_available() :
        device = 'mps'
    else :
        device = 'cpu'
    print("Using device:",device)

    print("=" * 80)
    print(
        f"Start experiment: replay={replay}, "
        f"has_target_net={has_target_net}, "
        f"double_dqn={double_dqn}, "
        f"multi_step_target={multi_step_target}"
    )
    print("Using device:", device)
    print("Run name:", run_name)
    print("=" * 80)

    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + i, i, args.capture_video, run_name) for i in range(args.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    q_network = QNetwork(envs).to(device)
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)
    # target network
    if has_target_net:
        target_network = QNetwork(envs).to(device)
        target_network.load_state_dict(q_network.state_dict())
    else:
        target_network = None

    # replay buffer

    if replay:
        rb = ReplayBuffer(
            args.buffer_size,
            envs.single_observation_space,
            envs.single_action_space,
            device,
            optimize_memory_usage=True,
            handle_timeout_termination=False,
        )
    else:
        rb = None
    start_time = time.time()

    if multi_step_target:
        n_step_buffer = deque(maxlen=args.n_steps)
    else:
        n_step_buffer = None

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=args.seed)
    for global_step in tqdm.tqdm(range(args.total_timesteps), desc=config_name):
        # ALGO LOGIC: put action logic here
        epsilon = linear_schedule(args.start_e, args.end_e, args.exploration_fraction * args.total_timesteps, global_step)
        if random.random() < epsilon:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            q_values = q_network(torch.Tensor(obs).to(device))
            actions = torch.argmax(q_values, dim=1).cpu().numpy()

        # save current obs for no-replay training
        current_obs = obs.copy()

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        # TRY NOT TO MODIFY: record rewards for plotting purposes
#         if "final_info" in infos:
#             for info in infos["final_info"]:
#                 if info and "episode" in info:
#                     print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
#                     writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
#                     writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
        if "episode" in infos:
            for i in range(len(infos["_episode"])):
                if infos["_episode"][i]:
                    ep_ret = infos["episode"]["r"][i]
                    ep_len = infos["episode"]["l"][i]
                    #print(f"global_step={global_step}, episodic_return={ep_ret}")
                    writer.add_scalar("charts/episodic_return", ep_ret, global_step)
                    writer.add_scalar("charts/episodic_length", ep_len, global_step)

        # TRY NOT TO MODIFY: save data to reply buffer; handle `final_observation`
        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_observation"][idx]

        # save to replay buffer if replay=True
        if replay:
            if multi_step_target:
                n_step_buffer.append(
                    (
                        current_obs.copy(),
                        actions.copy(),
                        float(rewards[0]),
                        real_next_obs.copy(),
                        bool(terminations[0]),
                    )
                )

                if len(n_step_buffer) == args.n_steps:
                    (
                        n_step_obs,
                        n_step_action,
                        n_step_reward,
                        n_step_next_obs,
                        n_step_done,
                    ) = get_n_step_transition(n_step_buffer, args.gamma)

                    rb.add(
                        n_step_obs,
                        n_step_next_obs,
                        n_step_action,
                        np.array([n_step_reward], dtype=np.float32),
                        np.array([n_step_done], dtype=np.float32),
                        infos,
                    )

                if terminations[0] or truncations[0]:
                    n_step_buffer.clear()

            else:
                rb.add(current_obs, real_next_obs, actions, rewards, terminations, infos)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs

        # ALGO LOGIC: training.
        if global_step > args.learning_starts:
            if global_step % args.train_frequency == 0:
                if replay:
                    data = rb.sample(args.batch_size)
                    observations = data.observations
                    actions_tensor = data.actions
                    rewards_tensor = data.rewards.flatten()
                    next_observations = data.next_observations
                    dones_tensor = data.dones.flatten()
                else:
                    # no replay buffer: train only on the most recent transition
                    observations = torch.Tensor(current_obs).to(device)
                    actions_tensor = torch.tensor(actions, device=device, dtype=torch.long).reshape(-1, 1)
                    rewards_tensor = torch.tensor(rewards, device=device, dtype=torch.float32).flatten()
                    next_observations = torch.Tensor(real_next_obs).to(device)
                    dones_tensor = torch.tensor(terminations, device=device, dtype=torch.float32).flatten()
                with torch.no_grad():
                    if has_target_net:
                        target_q_network = target_network
                    else:
                        target_q_network = q_network

                    effective_gamma = args.gamma ** args.n_steps if multi_step_target else args.gamma

                    if double_dqn:
                        next_actions = q_network(next_observations).argmax(dim=1, keepdim=True)
                        target_q_values = target_q_network(next_observations).gather(1, next_actions).squeeze()
                    else:
                        target_q_values, _ = target_q_network(next_observations).max(dim=1)

                    td_target = rewards_tensor + effective_gamma * target_q_values * (1 - dones_tensor)
                old_val = q_network(observations).gather(1, actions_tensor).squeeze()
                loss = F.mse_loss(td_target, old_val)
                if global_step % 100 == 0:
                    writer.add_scalar("losses/td_loss", loss.item(), global_step)
                    writer.add_scalar("losses/q_values", old_val.mean().item(), global_step)
                    writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            # update target network only when has_target_net=True
            if has_target_net and global_step % args.target_network_frequency == 0:
                for target_network_param, q_network_param in zip(target_network.parameters(), q_network.parameters()):
                    target_network_param.data.copy_(
                        args.tau * q_network_param.data
                        + (1.0 - args.tau) * target_network_param.data
                    )

    print(f"Finished experiment: {config_name}")
    print(f"TensorBoard log saved to: runs/{run_name}")

    envs.close()
    writer.close()

def task_a() :
    run_experiment(task_code='task_a', replay=True, has_target_net=True)
    run_experiment(task_code='task_a', replay=False, has_target_net=True)
    run_experiment(task_code='task_a', replay=True, has_target_net=False)

def task_b():
    run_experiment(task_code='task_b',double_dqn=False,multi_step_target=False)
    run_experiment(task_code='task_b',double_dqn=True,multi_step_target=False)
    run_experiment(task_code='task_b',double_dqn=False,multi_step_target=True)

def task_c() :
    run_experiment(task_code='task_c', replay=True, has_target_net=True, env_id="ALE/Breakout-v5")
    run_experiment(task_code='task_c', replay=False, has_target_net=True, env_id="ALE/Breakout-v5")
    run_experiment(task_code='task_c', replay=True, has_target_net=False, env_id="ALE/Breakout-v5")
    run_experiment(task_code='task_c',double_dqn=False,multi_step_target=False, env_id="ALE/Breakout-v5")
    run_experiment(task_code='task_c',double_dqn=True,multi_step_target=False, env_id="ALE/Breakout-v5")
    run_experiment(task_code='task_c',double_dqn=False,multi_step_target=True, env_id="ALE/Breakout-v5")

if __name__ == "__main__":
    #task_a()
    #task_b()
    task_c()