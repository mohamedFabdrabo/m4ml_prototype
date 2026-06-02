import pandas as pd
import matplotlib.pyplot as plt

def visualize_gpu_usage(file_path):
    # Load the CSV
    # nvidia-smi adds a space after commas in the header, so we strip whitespace
    df = pd.read_csv(file_path, skipinitialspace=True)

    # Clean the data: Remove units like '%' and 'MiB' and convert to numeric
    df['utilization.gpu [%]'] = df['utilization.gpu [%]'].str.replace(' %', '').astype(float)
    df['utilization.memory [%]'] = df['utilization.memory [%]'].str.replace(' %', '').astype(float)
    df['memory.used [MiB]'] = df['memory.used [MiB]'].str.replace(' MiB', '').astype(float)

    # Convert timestamp to datetime objects for better plotting
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Create the plot
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot GPU and Memory Utilization on the left Y-axis
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Utilization (%)', color='tab:blue')
    ax1.plot(df['timestamp'], df['utilization.gpu [%]'], label='GPU Compute Util', color='tab:blue', linewidth=2)
    ax1.plot(df['timestamp'], df['utilization.memory [%]'], label='Memory Bandwidth Util', color='tab:cyan', linestyle='--')
    ax1.set_ylim(0, 105)
    ax1.tick_params(axis='y', labelcolor='tab:blue')

    # Create a second Y-axis for Absolute Memory Used (MiB)
    ax2 = ax1.twinx()
    ax2.set_ylabel('Memory Used (MiB)', color='tab:red')
    ax2.fill_between(df['timestamp'], df['memory.used [MiB]'], color='tab:red', alpha=0.1, label='VRAM Usage')
    ax2.tick_params(axis='y', labelcolor='tab:red')

    # Formatting
    plt.title('GPU Resource Utilization During Parallel PyTorch Training')
    fig.tight_layout()
    ax1.legend(loc='upper left')
    
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.show()

if __name__ == "__main__":
    visualize_gpu_usage('gpu_log.csv')
