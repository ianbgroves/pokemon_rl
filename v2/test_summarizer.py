"""
Quick test of the episode summarizer with a short training run.
Runs 1 environment for a short episode, then prints the summary.
"""
from pathlib import Path
from red_gym_env_v2 import RedGymEnv
from episode_summarizer import summarize_agent_stats
import json

if __name__ == "__main__":

    ep_length = 5000  # longer to see more events

    env_config = {
        "headless": True,
        "save_final_state": False,
        "early_stop": False,
        "action_freq": 24,
        "init_state": "../has_pokedex_nballs.state",  # start with pokedex + pokeballs
        "max_steps": ep_length,
        "print_rewards": True,
        "save_video": False,
        "fast_video": True,
        "session_path": Path("test_runs"),
        "gb_path": "../PokemonRed.gb",
        "debug": False,
        "reward_scale": 0.5,
        "explore_weight": 0.25,
    }

    print("Creating environment...")
    env = RedGymEnv(env_config)
    obs, _ = env.reset()

    print(f"Running {ep_length} random steps...")
    import numpy as np
    for i in range(ep_length):
        action = env.action_space.sample()  # random actions
        obs, reward, terminated, truncated, info = env.step(action)
        if (i + 1) % 200 == 0:
            print(f"  Step {i+1}/{ep_length} | reward: {reward:.4f} | hp: {obs['health'][0]:.2f}")

    print("\n\n--- Episode Event Tracker (live) ---")
    result = env.event_tracker.summarize()
    print(result["text"])

    print("\n\n--- Summarize from agent_stats (post-hoc) ---")
    with open("events.json") as f:
        event_names = json.load(f)
    result2 = summarize_agent_stats(env.agent_stats, event_names=event_names)
    print(result2["text"])

    env.pyboy.stop()
    print("\nDone!")
