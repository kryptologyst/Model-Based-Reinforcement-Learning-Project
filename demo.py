#!/usr/bin/env python3
"""Demo script to test the modernized Model-Based RL project."""

import sys
import os
sys.path.append('src')

import torch
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from src.agents.mbrl_agent import MBRLAgent
from src.utils import load_config, set_seed

console = Console()


def test_basic_functionality():
    """Test basic functionality of the MBRL system."""
    console.print("🧪 Testing Basic Functionality", style="bold blue")
    
    # Load configuration
    config = load_config("config/default.yaml")
    
    # Create environment
    env = gym.make("CartPole-v1")
    console.print(f"✅ Created environment: {env.spec.id}")
    
    # Create agent
    agent = MBRLAgent(env, config, device="cpu")
    console.print("✅ Created MBRL agent")
    
    # Test experience collection
    console.print("📚 Collecting experience...")
    rewards = agent.collect_experience(num_episodes=10)
    console.print(f"✅ Collected {len(rewards)} episodes, mean reward: {np.mean(rewards):.2f}")
    
    # Test model training
    console.print("🏋️ Training dynamics model...")
    losses = agent.train_dynamics_model(num_epochs=10)
    console.print(f"✅ Trained model, final loss: {losses[-1]:.6f}")
    
    # Test policy evaluation
    console.print("🎯 Evaluating policies...")
    random_metrics = agent.evaluate_policy(agent.exploration_policy, num_episodes=5)
    model_metrics = agent.evaluate_policy(agent.model_policy, num_episodes=5)
    
    console.print(f"Random policy: {random_metrics['mean_reward']:.2f} ± {random_metrics['std_reward']:.2f}")
    console.print(f"Model policy: {model_metrics['mean_reward']:.2f} ± {model_metrics['std_reward']:.2f}")
    
    env.close()
    return True


def test_advanced_algorithms():
    """Test advanced RL algorithms."""
    console.print("🚀 Testing Advanced Algorithms", style="bold blue")
    
    try:
        from src.agents.advanced_algorithms import RainbowDQN, SACAgent, TD3Agent
        
        # Test Rainbow DQN
        console.print("🌈 Testing Rainbow DQN...")
        rainbow_dqn = RainbowDQN(state_dim=4, action_dim=2, device="cpu")
        test_state = torch.randn(1, 4)
        action = rainbow_dqn.get_action(test_state)
        console.print(f"✅ Rainbow DQN action: {action}")
        
        # Test SAC (for continuous control)
        console.print("🎭 Testing SAC...")
        sac_agent = SACAgent(state_dim=4, action_dim=2, device="cpu")
        test_state = torch.randn(1, 4)
        action = sac_agent.get_action(test_state)
        console.print(f"✅ SAC action shape: {action.shape}")
        
        # Test TD3
        console.print("🎯 Testing TD3...")
        td3_agent = TD3Agent(state_dim=4, action_dim=2, device="cpu")
        test_state = torch.randn(1, 4)
        action = td3_agent.get_action(test_state)
        console.print(f"✅ TD3 action shape: {action.shape}")
        
        return True
        
    except ImportError as e:
        console.print(f"⚠️ Advanced algorithms not available: {e}")
        return False


def test_visualization():
    """Test visualization capabilities."""
    console.print("📊 Testing Visualization", style="bold blue")
    
    try:
        # Create some dummy data
        episodes = np.arange(100)
        rewards = np.random.randn(100).cumsum() + 100
        losses = np.exp(-episodes / 20) + 0.1 * np.random.randn(100)
        
        # Create plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.plot(episodes, rewards)
        ax1.set_title("Training Rewards")
        ax1.set_xlabel("Episode")
        ax1.set_ylabel("Reward")
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(episodes, losses)
        ax2.set_title("Model Loss")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss")
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("demo_results.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        console.print("✅ Created visualization plots")
        return True
        
    except Exception as e:
        console.print(f"❌ Visualization test failed: {e}")
        return False


def test_configuration():
    """Test configuration system."""
    console.print("⚙️ Testing Configuration", style="bold blue")
    
    try:
        config = load_config("config/default.yaml")
        
        # Test required keys
        required_keys = ["environment", "model", "training", "planning"]
        for key in required_keys:
            if key not in config:
                console.print(f"❌ Missing config key: {key}")
                return False
        
        console.print("✅ Configuration loaded successfully")
        console.print(f"Environment: {config['environment']['name']}")
        console.print(f"Model hidden dim: {config['model']['hidden_dim']}")
        console.print(f"Learning rate: {config['training']['learning_rate']}")
        
        return True
        
    except Exception as e:
        console.print(f"❌ Configuration test failed: {e}")
        return False


def main():
    """Run all tests."""
    console.print("🚀 Model-Based RL Project Demo", style="bold green")
    console.print("=" * 50)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    tests = [
        ("Configuration", test_configuration),
        ("Basic Functionality", test_basic_functionality),
        ("Advanced Algorithms", test_advanced_algorithms),
        ("Visualization", test_visualization),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        console.print(f"\n🧪 Running {test_name} test...")
        try:
            results[test_name] = test_func()
        except Exception as e:
            console.print(f"❌ {test_name} test failed: {e}")
            results[test_name] = False
    
    # Summary
    console.print("\n" + "=" * 50)
    console.print("📋 Test Results Summary", style="bold green")
    
    passed = 0
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASSED" if result else "❌ FAILED"
        console.print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    console.print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        console.print("🎉 All tests passed! The project is ready to use.", style="bold green")
    else:
        console.print("⚠️ Some tests failed. Please check the errors above.", style="bold yellow")
    
    # Cleanup
    if os.path.exists("demo_results.png"):
        os.remove("demo_results.png")
        console.print("🧹 Cleaned up demo files")


if __name__ == "__main__":
    main()
