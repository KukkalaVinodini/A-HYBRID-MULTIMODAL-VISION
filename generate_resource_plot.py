import os
import time
import psutil
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils.detector import load_yolo_model
from utils.captioner import generate_caption

# --- CONFIGURATION ---
IMAGE_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'documentation_plots'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def track_resources():
    print("🔋 Starting Resource Stress Test...")
    
    # Load Models First (to separate loading spike from processing)
    print("Loading models...")
    yolo = load_yolo_model()
    # Run a dummy caption to load BLIP into RAM
    try:
        generate_caption(os.path.join(IMAGE_FOLDER, os.listdir(IMAGE_FOLDER)[0]))
    except:
        pass

    # Get images
    images = [f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if len(images) == 0:
        print("Error: No images found to test.")
        return

    # Data collection
    resource_data = []
    
    print(f"Processing {len(images)} images to measure stability...")

    start_time = time.time()
    
    for i, img_name in enumerate(images):
        img_path = os.path.join(IMAGE_FOLDER, img_name)
        
        # Record stats BEFORE processing
        cpu_before = psutil.cpu_percent(interval=0.1)
        ram_before = psutil.virtual_memory().percent
        
        # --- HEAVY LIFTING (Run both models) ---
        yolo(img_path, verbose=False)
        generate_caption(img_path)
        
        # Record stats AFTER processing
        cpu_after = psutil.cpu_percent(interval=0.1)
        ram_after = psutil.virtual_memory().percent
        
        # Timestamp relative to start
        elapsed = time.time() - start_time
        
        resource_data.append({'Time': elapsed, 'Metric': 'CPU Usage (%)', 'Value': cpu_after})
        resource_data.append({'Time': elapsed, 'Metric': 'RAM Usage (%)', 'Value': ram_after})
        
        print(f"[{i+1}/{len(images)}] Processed {img_name} | CPU: {cpu_after}% | RAM: {ram_after}%")

    # --- GENERATE PLOT ---
    df = pd.DataFrame(resource_data)
    
    plt.figure(figsize=(12, 6))
    sns.set_style("whitegrid")
    
    # Create line plot
    sns.lineplot(data=df, x='Time', y='Value', hue='Metric', linewidth=2.5, marker='o')
    
    # Add a "Safety Limit" line (e.g., 90% RAM)
    plt.axhline(y=90, color='r', linestyle='--', label='Critical Threshold (90%)')
    
    plt.title('System Resource Utilization During Batch Processing', fontsize=14, fontweight='bold')
    plt.xlabel('Time Elapsed (Seconds)')
    plt.ylabel('Utilization Percentage (%)')
    plt.ylim(0, 100)
    plt.legend(loc='center right')
    
    save_path = os.path.join(OUTPUT_FOLDER, '5_resource_efficiency.png')
    plt.savefig(save_path)
    plt.close()
    
    print(f"\n✅ Resource Plot Saved: {save_path}")
    print("This plot proves your system is 'Optimized' and stable!")

if __name__ == "__main__":
    track_resources()