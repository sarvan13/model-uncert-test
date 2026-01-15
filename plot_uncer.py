
import os
import matplotlib.pyplot as plt
from tbparse import SummaryReader
import pandas as pd

def plot_uncertainty():
    """
    Plots the training reward, dynamics model loss, and dynamics model uncertainty
    from the latest TensorBoard event file in the 'runs' directory.
    """
    try:
        # Find the latest run directory
        run_dirs = [os.path.join('runs', d) for d in os.listdir('runs') if os.path.isdir(os.path.join('runs', d))]
        if not run_dirs:
            print("No run directories found in 'runs'.")
            return
        latest_run_dir = max(run_dirs, key=os.path.getmtime)
        print(f"Found latest run directory: {latest_run_dir}")

        # Find the event file
        event_files = [os.path.join(latest_run_dir, f) for f in os.listdir(latest_run_dir) if 'tfevents' in f]
        if not event_files:
            print(f"No event files found in {latest_run_dir}.")
            return
        event_file = event_files[0]
        print(f"Found event file: {event_file}")

        # Parse the event file
        reader = SummaryReader(event_file)
        df = reader.scalars

        # Filter the data
        reward_data = df[df['tag'] == 'charts/episode_return']
        loss_data = df[df['tag'] == 'ensemble/loss']
        uncertainty_data = df[df['tag'] == 'ensemble/uncertainty_var']

        # Create the plot
        fig, axs = plt.subplots(3, 1, figsize=(10, 15))

        # Plot training reward
        axs[0].plot(reward_data['step'], reward_data['value'], label='Training Reward')
        axs[0].set_title('Training Reward vs. Steps')
        axs[0].set_xlabel('Steps')
        axs[0].set_ylabel('Reward')
        axs[0].legend()

        # Plot dynamics model loss
        axs[1].plot(loss_data['step'], loss_data['value'], label='Dynamics Model Loss')
        axs[1].set_title('Dynamics Model Loss vs. Steps')
        axs[1].set_xlabel('Steps')
        axs[1].set_ylabel('Loss')
        axs[1].legend()

        # Plot dynamics model uncertainty
        axs[2].plot(uncertainty_data['step'], uncertainty_data['value'], label='Dynamics Model Uncertainty')
        axs[2].set_title('Dynamics Model Uncertainty vs. Steps')
        axs[2].set_xlabel('Steps')
        axs[2].set_ylabel('Uncertainty (Variance)')
        axs[2].legend()

        # Adjust layout and save the plot
        plt.tight_layout()
        plot_filename = 'uncertainty_plot.png'
        plt.savefig(plot_filename)
        print(f"Plot saved as {plot_filename}")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    plot_uncertainty()
