#!/usr/bin/env python3
"""Main training script for Model-Based Reinforcement Learning."""

import argparse
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import gymnasium as gym
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from src.agents.mbrl_agent import MBRLAgent
from src.utils import load_config, setup_logging, set_seed, create_progress_bar

console = Console()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Model-Based RL Agent")
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--env", 
        type=str, 
        default="CartPole-v1",
        help="Environment name"
    )
    parser.add_argument(
        "--episodes", 
        type=int, 
        default=2000,
        help="Number of training episodes"
    )
    parser.add_argument(
        "--device", 
        type=str, 
        default="auto",
        help="Device to use (cpu/cuda/auto)"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--save-dir", 
        type=str, 
        default="checkpoints",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--load-checkpoint", 
        type=str, 
        default=None,
        help="Path to checkpoint to load"
    )
    parser.add_argument(
        "--render", 
        action="store_true",
        help="Render environment during training"
    )
    parser.add_argument(
        "--eval-only", 
        action="store_true",
        help="Only evaluate, don't train"
    )
    
    return parser.parse_args()


def setup_device(device_arg: str) -> str:
    """Setup device based on argument."""
    if device_arg == "auto":
        if torch.cuda.is_available():
            device = "cuda"
            console.print(f"🚀 Using CUDA device: {torch.cuda.get_device_name()}")
        else:
            device = "cpu"
            console.print("💻 Using CPU device")
    else:
        device = device_arg
        console.print(f"🔧 Using specified device: {device}")
    
    return device


def create_environment(env_name: str, render: bool = False) -> gym.Env:
    """Create and configure environment."""
    render_mode = "human" if render else None
    
    try:
        env = gym.make(env_name, render_mode=render_mode)
        console.print(f"🎮 Created environment: {env_name}")
        return env
    except Exception as e:
        console.print(f"❌ Failed to create environment {env_name}: {e}")
        console.print("🔄 Falling back to CartPole-v1")
        return gym.make("CartPole-v1", render_mode=render_mode)


def plot_training_results(rewards: list, losses: list, save_path: str = None) -> None:
    """Plot training results."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot rewards
    ax1.plot(rewards, alpha=0.7, linewidth=1)
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Episode Reward")
    ax1.set_title("Training Rewards")
    ax1.grid(True, alpha=0.3)
    
    # Smooth rewards
    if len(rewards) > 100:
        window_size = min(100, len(rewards) // 10)
        smoothed_rewards = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        ax1.plot(range(window_size-1, len(rewards)), smoothed_rewards, 
                color='red', linewidth=2, label=f'Smoothed (window={window_size})')
        ax1.legend()
    
    # Plot losses
    if losses:
        ax2.plot(losses, alpha=0.7, linewidth=1)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Model Loss")
        ax2.set_title("Dynamics Model Training Loss")
        ax2.grid(True, alpha=0.3)
        
        # Smooth losses
        if len(losses) > 50:
            window_size = min(50, len(losses) // 10)
            smoothed_losses = np.convolve(losses, np.ones(window_size)/window_size, mode='valid')
            ax2.plot(range(window_size-1, len(losses)), smoothed_losses, 
                    color='red', linewidth=2, label=f'Smoothed (window={window_size})')
            ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        console.print(f"📊 Saved training plots to {save_path}")
    
    plt.show()


def evaluate_agent(agent: MBRLAgent, num_episodes: int = 10) -> dict:
    """Evaluate trained agent."""
    console.print(f"🔍 Evaluating agent for {num_episodes} episodes...")
    
    # Evaluate random policy
    random_metrics = agent.evaluate_policy(agent.exploration_policy, num_episodes)
    
    # Evaluate model-based policy
    model_metrics = agent.evaluate_policy(agent.model_policy, num_episodes)
    
    # Evaluate neural policy if available
    neural_metrics = None
    if agent.neural_policy is not None:
        neural_metrics = agent.evaluate_policy(agent.neural_policy, num_episodes)
    
    # Print results
    console.print("\n📈 Evaluation Results:")
    console.print(f"Random Policy: {random_metrics['mean_reward']:.2f} ± {random_metrics['std_reward']:.2f}")
    console.print(f"Model Policy: {model_metrics['mean_reward']:.2f} ± {model_metrics['std_reward']:.2f}")
    
    if neural_metrics:
        console.print(f"Neural Policy: {neural_metrics['mean_reward']:.2f} ± {neural_metrics['std_reward']:.2f}")
    
    return {
        "random": random_metrics,
        "model": model_metrics,
        "neural": neural_metrics
    }


def main():
    """Main training function."""
    args = parse_args()
    
    # Setup
    console.print("🚀 Starting Model-Based Reinforcement Learning Training")
    console.print(f"Configuration: {args.config}")
    console.print(f"Environment: {args.env}")
    console.print(f"Episodes: {args.episodes}")
    console.print(f"Seed: {args.seed}")
    
    # Set random seed
    set_seed(args.seed)
    
    # Setup device
    device = setup_device(args.device)
    
    # Load configuration
    config = load_config(args.config)
    config["environment"]["name"] = args.env
    config["environment"]["render_mode"] = "human" if args.render else None
    
    # Create environment
    env = create_environment(args.env, args.render)
    
    # Create agent
    agent = MBRLAgent(env, config, device)
    
    # Load checkpoint if specified
    if args.load_checkpoint:
        console.print(f"📂 Loading checkpoint from {args.load_checkpoint}")
        agent.load(args.load_checkpoint)
    
    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)
    
    if args.eval_only:
        # Evaluation only
        console.print("🔍 Running evaluation only...")
        eval_results = evaluate_agent(agent, num_episodes=20)
        
        # Save evaluation results
        import json
        with open(save_dir / "evaluation_results.json", "w") as f:
            json.dump(eval_results, f, indent=2)
        
        console.print("✅ Evaluation completed!")
        return
    
    # Training
    console.print("🏋️ Starting training...")
    
    with create_progress_bar("Training MBRL Agent") as progress:
        task = progress.add_task("Training...", total=args.episodes)
        
        # Train agent
        training_results = agent.train(args.episodes)
        
        progress.update(task, completed=args.episodes)
    
    # Save agent
    checkpoint_path = save_dir / f"mbrl_agent_episodes_{args.episodes}.pth"
    agent.save(str(checkpoint_path))
    
    # Plot results
    plot_save_path = save_dir / f"training_results_episodes_{args.episodes}.png"
    plot_training_results(
        training_results["rewards"], 
        training_results["losses"],
        str(plot_save_path)
    )
    
    # Final evaluation
    console.print("\n🏁 Training completed! Running final evaluation...")
    eval_results = evaluate_agent(agent, num_episodes=20)
    
    # Save evaluation results
    import json
    with open(save_dir / "final_evaluation.json", "w") as f:
        json.dump(eval_results, f, indent=2)
    
    # Print summary
    console.print("\n📊 Training Summary:")
    console.print(f"Total episodes: {len(training_results['rewards'])}")
    console.print(f"Final mean reward: {np.mean(training_results['rewards'][-100:]):.2f}")
    console.print(f"Best reward: {np.max(training_results['rewards']):.2f}")
    console.print(f"Model training epochs: {len(training_results['losses'])}")
    console.print(f"Final model loss: {training_results['losses'][-1]:.6f}")
    
    console.print(f"\n💾 Checkpoint saved to: {checkpoint_path}")
    console.print(f"📊 Plots saved to: {plot_save_path}")
    console.print("✅ Training completed successfully!")
    
    # Close environment
    env.close()


if __name__ == "__main__":
    main()
