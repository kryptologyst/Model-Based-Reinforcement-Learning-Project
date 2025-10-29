"""Streamlit UI for Model-Based Reinforcement Learning project."""

import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import yaml
from pathlib import Path
import gymnasium as gym
from PIL import Image
import io

from src.agents.mbrl_agent import MBRLAgent
from src.utils import load_config, set_seed

# Page configuration
st.set_page_config(
    page_title="Model-Based RL Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
</style>
""", unsafe_allow_html=True)

def load_agent_from_checkpoint(checkpoint_path: str, config_path: str = "config/default.yaml"):
    """Load agent from checkpoint."""
    try:
        config = load_config(config_path)
        env = gym.make(config["environment"]["name"])
        agent = MBRLAgent(env, config, device="cpu")
        agent.load(checkpoint_path)
        return agent, env
    except Exception as e:
        st.error(f"Failed to load agent: {e}")
        return None, None

def plot_training_curves(rewards, losses):
    """Create training curve plots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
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
    return fig

def main():
    """Main Streamlit app."""
    
    # Header
    st.markdown('<h1 class="main-header">🤖 Model-Based RL Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Configuration")
    
    # Environment selection
    env_options = ["CartPole-v1", "MountainCar-v0", "Acrobot-v1", "LunarLander-v2"]
    selected_env = st.sidebar.selectbox("Environment", env_options, index=0)
    
    # Training parameters
    st.sidebar.subheader("Training Parameters")
    num_episodes = st.sidebar.slider("Number of Episodes", 100, 5000, 2000)
    learning_rate = st.sidebar.slider("Learning Rate", 1e-5, 1e-2, 1e-3, format="%.0e")
    batch_size = st.sidebar.selectbox("Batch Size", [64, 128, 256, 512], index=2)
    
    # Model parameters
    st.sidebar.subheader("Model Parameters")
    hidden_dim = st.sidebar.selectbox("Hidden Dimension", [64, 128, 256, 512], index=1)
    num_layers = st.sidebar.slider("Number of Layers", 2, 5, 3)
    dropout = st.sidebar.slider("Dropout Rate", 0.0, 0.5, 0.1)
    
    # Planning parameters
    st.sidebar.subheader("Planning Parameters")
    horizon = st.sidebar.slider("Planning Horizon", 5, 20, 10)
    num_rollouts = st.sidebar.slider("Number of Rollouts", 50, 200, 100)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["🏋️ Training", "📊 Analysis", "🎮 Demo", "📚 About"])
    
    with tab1:
        st.header("Training")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if st.button("🚀 Start Training", type="primary"):
                with st.spinner("Training in progress..."):
                    # Create configuration
                    config = {
                        "environment": {"name": selected_env, "max_episode_steps": 500},
                        "model": {
                            "hidden_dim": hidden_dim,
                            "num_layers": num_layers,
                            "dropout": dropout,
                            "uncertainty": False
                        },
                        "training": {
                            "learning_rate": learning_rate,
                            "batch_size": batch_size,
                            "buffer_size": 10000
                        },
                        "planning": {
                            "horizon": horizon,
                            "num_rollouts": num_rollouts,
                            "temperature": 1.0
                        },
                        "logging": {"log_dir": "logs"}
                    }
                    
                    # Set seed for reproducibility
                    set_seed(42)
                    
                    # Create environment and agent
                    env = gym.make(selected_env)
                    agent = MBRLAgent(env, config, device="cpu")
                    
                    # Train agent
                    training_results = agent.train(num_episodes)
                    
                    # Store results in session state
                    st.session_state.training_results = training_results
                    st.session_state.agent = agent
                    st.session_state.env = env
                    
                    st.success("Training completed successfully!")
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Environment", selected_env)
            st.metric("Episodes", num_episodes)
            st.metric("Learning Rate", f"{learning_rate:.0e}")
            st.metric("Batch Size", batch_size)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Display training results
        if "training_results" in st.session_state:
            st.subheader("Training Results")
            
            results = st.session_state.training_results
            rewards = results["rewards"]
            losses = results["losses"]
            
            # Metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Final Reward", f"{np.mean(rewards[-100:]):.2f}")
            with col2:
                st.metric("Best Reward", f"{np.max(rewards):.2f}")
            with col3:
                st.metric("Training Episodes", len(rewards))
            with col4:
                st.metric("Model Epochs", len(losses))
            
            # Plot training curves
            fig = plot_training_curves(rewards, losses)
            st.pyplot(fig)
    
    with tab2:
        st.header("Analysis")
        
        if "training_results" in st.session_state:
            results = st.session_state.training_results
            rewards = results["rewards"]
            losses = results["losses"]
            
            # Statistical analysis
            st.subheader("Statistical Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Reward Statistics**")
                reward_stats = pd.DataFrame({
                    "Metric": ["Mean", "Std", "Min", "Max", "Median"],
                    "Value": [
                        np.mean(rewards),
                        np.std(rewards),
                        np.min(rewards),
                        np.max(rewards),
                        np.median(rewards)
                    ]
                })
                st.dataframe(reward_stats, use_container_width=True)
            
            with col2:
                st.write("**Loss Statistics**")
                if losses:
                    loss_stats = pd.DataFrame({
                        "Metric": ["Mean", "Std", "Min", "Max", "Final"],
                        "Value": [
                            np.mean(losses),
                            np.std(losses),
                            np.min(losses),
                            np.max(losses),
                            losses[-1]
                        ]
                    })
                    st.dataframe(loss_stats, use_container_width=True)
            
            # Learning progress
            st.subheader("Learning Progress")
            
            # Calculate moving averages
            window_sizes = [10, 50, 100]
            fig, ax = plt.subplots(figsize=(10, 6))
            
            ax.plot(rewards, alpha=0.3, label="Raw Rewards")
            
            for window in window_sizes:
                if len(rewards) >= window:
                    moving_avg = pd.Series(rewards).rolling(window=window).mean()
                    ax.plot(moving_avg, label=f"Moving Average (window={window})")
            
            ax.set_xlabel("Episode")
            ax.set_ylabel("Reward")
            ax.set_title("Learning Progress")
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
        
        else:
            st.info("Please train a model first to see analysis results.")
    
    with tab3:
        st.header("Demo")
        
        if "agent" in st.session_state and "env" in st.session_state:
            agent = st.session_state.agent
            env = st.session_state.env
            
            st.subheader("Policy Evaluation")
            
            col1, col2 = st.columns(2)
            
            with col1:
                num_eval_episodes = st.slider("Evaluation Episodes", 1, 50, 10)
                
                if st.button("🎯 Evaluate Policies"):
                    with st.spinner("Evaluating policies..."):
                        # Evaluate random policy
                        random_metrics = agent.evaluate_policy(agent.exploration_policy, num_eval_episodes)
                        
                        # Evaluate model-based policy
                        model_metrics = agent.evaluate_policy(agent.model_policy, num_eval_episodes)
                        
                        # Store results
                        st.session_state.eval_results = {
                            "random": random_metrics,
                            "model": model_metrics
                        }
            
            with col2:
                if "eval_results" in st.session_state:
                    results = st.session_state.eval_results
                    
                    st.write("**Evaluation Results**")
                    
                    # Create comparison chart
                    policies = ["Random", "Model-Based"]
                    mean_rewards = [results["random"]["mean_reward"], results["model"]["mean_reward"]]
                    std_rewards = [results["random"]["std_reward"], results["model"]["std_reward"]]
                    
                    fig, ax = plt.subplots(figsize=(8, 6))
                    bars = ax.bar(policies, mean_rewards, yerr=std_rewards, capsize=5, 
                                color=['#ff7f0e', '#2ca02c'], alpha=0.7)
                    ax.set_ylabel("Mean Reward")
                    ax.set_title("Policy Comparison")
                    ax.grid(True, alpha=0.3)
                    
                    # Add value labels on bars
                    for bar, mean, std in zip(bars, mean_rewards, std_rewards):
                        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.1,
                               f'{mean:.2f}±{std:.2f}', ha='center', va='bottom')
                    
                    st.pyplot(fig)
                    
                    # Detailed metrics
                    st.write("**Detailed Metrics**")
                    eval_df = pd.DataFrame({
                        "Policy": ["Random", "Model-Based"],
                        "Mean Reward": [results["random"]["mean_reward"], results["model"]["mean_reward"]],
                        "Std Reward": [results["random"]["std_reward"], results["model"]["std_reward"]],
                        "Mean Length": [results["random"]["mean_length"], results["model"]["mean_length"]],
                        "Std Length": [results["random"]["std_length"], results["model"]["std_length"]]
                    })
                    st.dataframe(eval_df, use_container_width=True)
        
        else:
            st.info("Please train a model first to run the demo.")
    
    with tab4:
        st.header("About")
        
        st.markdown("""
        ## Model-Based Reinforcement Learning
        
        This dashboard demonstrates a modern implementation of Model-Based Reinforcement Learning (MBRL).
        
        ### Key Features:
        - **Dynamics Model Learning**: Neural network that predicts next states and rewards
        - **Model-Based Planning**: Uses learned model for action selection
        - **Uncertainty Estimation**: Optional uncertainty quantification
        - **Multiple Environments**: Support for various Gymnasium environments
        - **Modern Architecture**: Residual connections, dropout, layer normalization
        
        ### How It Works:
        1. **Data Collection**: Collect experience using random policy
        2. **Model Training**: Train dynamics model to predict transitions
        3. **Planning**: Use model for action selection via rollouts
        4. **Iterative Improvement**: Collect more data and retrain model
        
        ### Supported Environments:
        - CartPole-v1: Balance a pole on a cart
        - MountainCar-v0: Drive a car up a mountain
        - Acrobot-v1: Swing up an acrobot
        - LunarLander-v2: Land a spacecraft
        
        ### Technical Details:
        - **Framework**: PyTorch
        - **Environment**: Gymnasium
        - **UI**: Streamlit
        - **Visualization**: Matplotlib, Seaborn
        - **Configuration**: YAML
        """)
        
        st.subheader("Model Architecture")
        st.code("""
        DynamicsModel(
            state_dim + action_dim -> hidden_dim
            -> [Residual Layers with Dropout]
            -> state_dim + 1 (next_state + reward)
        )
        """, language="python")
        
        st.subheader("Training Process")
        st.code("""
        1. Collect experience: (s, a, r, s') tuples
        2. Train dynamics model: minimize ||f(s,a) - s'||²
        3. Plan actions: argmax_a Σ_t γ^t r_t
        4. Iterate: collect more data, retrain model
        """, language="python")

if __name__ == "__main__":
    main()
