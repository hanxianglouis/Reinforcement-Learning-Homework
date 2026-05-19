import gymnasium as gym
import torch
import numpy as np
import pandas as pd

from agent import DQNAgent, DoubleDQNAgent, MultiStepDQNAgent, PERDQNAgent, DuelingDQNAgent, NoisyNetDQNAgent, CategoricalDQNAgent
from wrapper import MountainCarRewardWrapper

def seed_torch(seed):
    torch.manual_seed(seed)
    if torch.backends.cudnn.enabled:
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

def main1(game_name: str, result_folder: str, use_replay: bool =True, has_target_net: bool =True) :
    env = gym.make(game_name, max_episode_steps=1000, render_mode="rgb_array")

    seed = 777
    np.random.seed(seed)
    seed_torch(seed)

    num_frames = 100000
    memory_size = 1000
    batch_size = 32
    target_update = 100
    epsilon_decay = 1 / 20000

    agent = DQNAgent(env, memory_size, batch_size, target_update, epsilon_decay, seed, use_replay=use_replay, result_folder=result_folder, has_target_net=has_target_net)

    agent.train(num_frames)
    video_folder= result_folder + "videos/"
    agent.test(video_folder=video_folder)

def main2(game_name: str, result_folder: str) :
    env = gym.make(game_name, max_episode_steps=1000, render_mode="rgb_array")

    seed = 777
    np.random.seed(seed)
    seed_torch(seed)

    num_frames = 100000
    memory_size = 1000
    batch_size = 32
    target_update = 100
    epsilon_decay = 1 / 20000

    agent_ls = [
        DoubleDQNAgent(env, memory_size, batch_size, target_update, epsilon_decay, seed, result_folder=result_folder),
        MultiStepDQNAgent(env, memory_size, batch_size, target_update, epsilon_decay, seed, result_folder=result_folder)
    ]

    for agent in agent_ls :
        agent.train(num_frames)
        video_folder= result_folder + "videos/"
        agent.test(video_folder=video_folder)

def main3(result_folder: str) :
    env = gym.make('MountainCar-v0', max_episode_steps=1000, render_mode="rgb_array")
    env = MountainCarRewardWrapper(env)

    seed = 777
    np.random.seed(seed)
    seed_torch(seed)

    num_frames = 100000
    memory_size = 1000
    batch_size = 32
    target_update = 100
    epsilon_decay = 1 / 20000

    agent = DQNAgent(env, memory_size, batch_size, target_update, epsilon_decay, seed, result_folder=result_folder)

    agent.train(num_frames)
    video_folder= result_folder + "videos/"
    agent.test(video_folder=video_folder)

def main4(game_name: str, result_folder: str) :
    env = gym.make(game_name, max_episode_steps=1000, render_mode="rgb_array")

    seed = 777
    np.random.seed(seed)
    seed_torch(seed)

    num_frames = 100000
    memory_size = 1000
    batch_size = 32
    target_update = 100
    epsilon_decay = 1 / 20000

    agents_dict = {
        "DQN" : DQNAgent(env, memory_size, batch_size, target_update, epsilon_decay, seed,result_folder=result_folder),
        "PERDQN" : PERDQNAgent(env, memory_size, batch_size, target_update, epsilon_decay, seed=seed, result_folder=result_folder),
        "DuelingDQN" : DuelingDQNAgent(env, memory_size, batch_size, target_update, epsilon_decay, seed=seed, result_folder=result_folder),
        "NoisyNetworkDQN" : NoisyNetDQNAgent(env, memory_size, batch_size, target_update, seed=seed, result_folder=result_folder),
        "CategoricalDQN" : CategoricalDQNAgent(env, memory_size, batch_size, target_update, epsilon_decay, seed=seed, result_folder=result_folder)
    }

    df_result = pd.DataFrame(columns=['env_name', 'agent_name', 'last_10_avg_score', 'test_score'])

    for agent_name, agent in agents_dict.items() :

        last_10_avg_score = agent.train(num_frames)
        video_folder= result_folder + "videos/"
        test_score = agent.test(video_folder=video_folder)

        df_result.loc[len(df_result)] = [game_name, agent_name, last_10_avg_score, test_score]

    return df_result

def task_a() :
    game_names = ['CartPole-v1', 'LunarLander-v3', 'MountainCar-v0']
    for game_name in game_names :
        for use_replay in [False, True] :
            print("Playing game: ", game_name)
            main1(game_name=game_name, use_replay=use_replay, result_folder='task_a/')
        for has_target_net in [False] : # The configuration with Target Net has been tested in the main function above as has_target_net is True by default
            print("Playing game: ", game_name)
            main1(game_name=game_name, has_target_net=has_target_net, result_folder='task_a/')

def task_b() :
    game_names = ['CartPole-v1', 'LunarLander-v3', 'MountainCar-v0']
    for game_name in game_names :
        print("Playing game: ", game_name)
        main2(game_name=game_name, result_folder='task_b/')

def task_c() :
    main3(result_folder='task_c/')

def task_d() :
    df_result = pd.DataFrame(columns=['env_name', 'agent_name', 'last_10_avg_score', 'test_score'])
    game_names = ['CartPole-v1', 'LunarLander-v3', 'MountainCar-v0']
    for game_name in game_names :
        print("Playing game: ", game_name)
        df_temp = main4(game_name=game_name, result_folder='task_d/')
        df_result = pd.concat([df_result, df_temp], ignore_index=True)

    df_result.to_csv("./task_d/comparison.csv", index=False)

if __name__ == '__main__' :
    task_a()
    task_b()
    task_c()
    task_d()