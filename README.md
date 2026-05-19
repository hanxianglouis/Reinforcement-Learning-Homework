# Introduction

This repository is designed for homework research in the Reinforcement Learning course at Renmin University of China. The professor provided some basic code for conducting the required experiments, which is based on two GitHub repositories. The main purpose of the homework is to help students gain a deeper understanding of DQN and its variants, as well as a basic understanding of how to apply DQN methods. I modified the provided code to execute the experiments more efficiently.

# Tasks (Translated from Chinese Version)

1. Based on the code in the `dqn1` folder, investigate the following questions in the “CartPole-v1,” “MountainCar-v0,” and “LunarLander-v3” environments.

- (a) Investigate the impact of experience replay and target networks on DQN performance.
- (b) Investigate the improvements achieved by Double DQN and multi-step targets.
- (c) For the “MountainCar-v0” environment, design a custom reward function to improve learning performance.
- (d) Optional: Refer to the code in `dqn1/supplement` to investigate how other techniques improve DQN.

2. Using the code in the `dqn2` folder, investigate the following questions in the “ALE/Pong-v5” environment.

- (a) Investigate the impact of experience replay and the target network on DQN performance.
- (b) Investigate the improvements achieved by Double DQN and multi-step targets.
- Optional: Investigate the above questions in the “ALE/Breakout-v5” environment.

# About the Folders

`dqn1` and `dqn2` are two folders provided by the professor. `dqn1` is based on the repository [Rainbow is All You Need](https://github.com/Curt-Park/rainbow-is-all-you-need), and `dqn2` is slightly modified from the repository [CleanRL](https://github.com/vwxyzjn/cleanrl). `dqn1_my_version` and `dqn2_my_version` contain the code I wrote to conduct the experiments required for Task 1 and Task 2, respectively.

# Environment

Run the following command to install the required packages with the appropriate versions:

```bash
pip install -r requirements.txt
```

# Run the Code
To obtain the necessary results for both tasks, run:
```bash
python dqn1_my_version/run.py
```
and 
```bash
python dqn2_my_version/run.py
```
For Task 1, figures showing the training process and videos showing the performance of trained agents will be stored in the created folders task_a, task_b, task_c, and task_d.

For Task 2, enter the dqn2_my_version folder in the terminal and run:
```bash
tensorboard --logdir runs
```
to check the recorded training processes of different agents.