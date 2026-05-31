import re
import ast
import matplotlib.pyplot as plt

# 1. Sample data provided (You can replace this or read from a file)
log_data = """
      fit progress: (1, 0.23534944774508476, {'accuracy': 0.2731}, 17.128266198094934)
      fit progress: (2, 0.17120598685145377, {'accuracy': 0.4604}, 29.889692191034555)
      fit progress: (3, 0.15996755181550978, {'accuracy': 0.5085}, 39.67145738308318)
      fit progress: (4, 0.1323431359231472, {'accuracy': 0.5621}, 49.45860298303887)
      fit progress: (5, 0.1573027683734894, {'accuracy': 0.4401}, 69.87810685113072)
      fit progress: (6, 0.12859715423882007, {'accuracy': 0.5773}, 82.65781438304111)
"""

def parse_logs(data_source, is_file=False):
    epochs = []
    losses = []
    accuracies = []
    times = []
    
    # Regular expression pattern to capture everything inside the tuple
    pattern = r"fit progress:\s*(\(.*\))"
    
    # Decide if we are reading from a file path or a raw string
    lines = open(data_source, 'r') if is_file else data_source.strip().split('\n')
    
    for line in lines:
        match = re.search(pattern, line)
        if match:
            tuple_str = match.group(1)
            try:
                # ast.literal_eval safely converts the string tuple representation to a real Python tuple
                epoch, loss, metrics, time_elapsed = ast.literal_eval(tuple_str)
                
                epochs.append(epoch)
                losses.append(loss)
                accuracies.append(metrics.get('accuracy', 0))
                times.append(time_elapsed)
            except (ValueError, SyntaxError) as e:
                print(f"Skipping malformed line: {line.strip()} due to {e}")
                
    if is_file:
        lines.close()
        
    return epochs, losses, accuracies, times

def plot_metrics(epochs, losses, accuracies, times):
    # Create a figure with two subplots side-by-side
    fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(14, 5))
    
    # --- Subplot 1: Loss & Accuracy (Dual Y-Axis) ---
    color = 'tab:red'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color=color)
    ax1.plot(epochs, losses, color=color, marker='o', linewidth=2, label='Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Instantiate a second axes that shares the same x-axis
    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('Accuracy', color=color)
    ax2.plot(epochs, accuracies, color=color, marker='s', linewidth=2, label='Accuracy')
    ax2.tick_params(axis='y', labelcolor=color)
    
    ax1.set_title('Training Loss & Accuracy')
    
    # --- Subplot 2: Time Elapsed ---
    color = 'tab:green'
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Time Elapsed (seconds)', color=color)
    ax3.plot(epochs, times, color=color, marker='^', linewidth=2, linestyle='--')
    ax3.tick_params(axis='y', labelcolor=color)
    ax3.grid(True, linestyle='--', alpha=0.6)
    ax3.set_title('Training Time Progress')
    
    # Adjust layout to fit everything without overlap
    plt.tight_layout()
    
    # Display the plots
    plt.show()
    
    # Optional: Save the plot image
    # plt.savefig('training_metrics.png', dpi=300)

if __name__ == "__main__":
    # If your logs are saved in a text file named "training.log", uncomment the lines below:
    # epochs, losses, accuracies, times = parse_logs("training.log", is_file=True)
    
    # Parsing the multi-line string variable defined above
    epochs, losses, accuracies, times = parse_logs(log_data, is_file=False)
    
    if epochs:
        plot_metrics(epochs, losses, accuracies, times)
    else:
        print("No valid 'fit progress' data found.")
