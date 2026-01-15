import os
import gymnasium as gym
import numpy as np
import torch
import tyro
from dataclasses import dataclass
from clean_ppo import EnsembleModel, make_env, Args, Agent

@dataclass
class AnalysisArgs:
    exp_name: str = "clean_ppo"
    seed: int = 1
    env_id: str = "InvertedPendulum-v5"
    num_ensemble_members: int = 5
    
def analyze_uncertainty():
    args = tyro.cli(AnalysisArgs)
    
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Environment setup to get space info
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, 0, False, "analysis", 0.99)]
    )
    
    # Load the trained ensemble model
    model_path = f"data/{args.env_id}/{args.exp_name}/seed_{args.seed}/{args.exp_name}.ensemble_model.pth"
    
    # Initialize the ensemble model
    ensemble = EnsembleModel(envs, num_members=args.num_ensemble_members).to(device)
    try:
        ensemble.load_state_dict(torch.load(model_path, map_location=device))
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}")
        print("Please run the training script with --save_model=True first.")
        return
    except Exception as e:
        print(f"An error occurred while loading the model: {e}")
        return
        
    ensemble.eval()
    print(f"Loaded ensemble model from {model_path}")

    # Generate out-of-distribution (OOD) states
    # For InvertedPendulum, the state is [x, x_dot, theta, theta_dot]
    # Let's create OOD data by varying theta (pole angle)
    num_ood_samples = 100
    ood_states = np.zeros((num_ood_samples, envs.single_observation_space.shape[0]))
    # Let's vary `theta` from -pi to pi, which is likely outside the training distribution
    ood_states[:, 2] = np.linspace(-np.pi, np.pi, num_ood_samples)
    
    # Generate some actions
    # Generate some actions
    # The action space of the environment can be unbounded, causing an overflow in np.random.uniform.
    # We use a hard-coded range that is appropriate for the InvertedPendulum environment.
    actions = np.random.uniform(
        low=-3.0, 
        high=3.0, 
        size=(num_ood_samples,) + envs.single_action_space.shape
    )

    # Convert to tensors
    ood_states_tensor = torch.Tensor(ood_states).to(device)
    actions_tensor = torch.Tensor(actions).to(device)

    # Get predictions from the ensemble
    with torch.no_grad():
        predictions = ensemble(ood_states_tensor, actions_tensor)

    # Calculate variance
    variance = predictions.var(dim=0).mean(axis=1).cpu().numpy()

    # Print results
    print("\n--- Uncertainty Analysis ---")
    for i in range(num_ood_samples):
        print(f"State (theta={ood_states[i, 2]:.2f}): Variance = {variance[i]:.4f}")

    # Plotting the results
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        plt.plot(ood_states[:, 2], variance)
        plt.axvline(x=0.2, color='red', linestyle='--')
        plt.axvline(x=-0.2, color='red', linestyle='--', label='Training Distribution Boundaries')
        plt.xlabel("Pole Angle (theta)")
        plt.ylabel("Prediction Variance")
        plt.title("Ensemble Model Uncertainty for OOD States")
        plt.legend()
        plt.grid(True)
        plot_path = "uncertainty_plot.png"
        plt.savefig(plot_path)
        print(f"\nPlot saved to {plot_path}")
        # plt.show()
    except ImportError:
        print("\nMatplotlib not found. Please install it (`pip install matplotlib`) to see the plot.")

if __name__ == "__main__":
    analyze_uncertainty()
