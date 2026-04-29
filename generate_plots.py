import os
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from utils.detector import load_yolo_model
from utils.captioner import generate_caption
import cv2

# --- CONFIGURATION ---
IMAGE_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'documentation_plots'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def generate_performance_plots():
    print(f"Analyzing images in '{IMAGE_FOLDER}' to generate plots...")
    
    # Load Model (YOLO only, BLIP loads inside function)
    yolo = load_yolo_model()
    
    # Data Storage
    stats = []
    all_captions = ""
    all_classes = []
    confidences = []

    # Get list of images
    images = [f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if len(images) < 3:
        print("⚠️  WARNING: You have fewer than 3 images in 'static/uploads'.")
        print("   Please upload at least 5-10 varied images via your Website UI first!")
        print("   The plots need data to look good.")
        return

    # --- 1. RUN INFERENCE ON ALL IMAGES ---
    for img_name in images:
        img_path = os.path.join(IMAGE_FOLDER, img_name)
        
        # Measure YOLO Time
        start_yolo = time.time()
        results = yolo(img_path, verbose=False)
        end_yolo = time.time()
        yolo_time = end_yolo - start_yolo
        
        # Collect YOLO Stats
        for box in results[0].boxes:
            conf = float(box.conf)
            cls_id = int(box.cls)
            cls_name = yolo.names[cls_id]
            
            confidences.append(conf)
            all_classes.append(cls_name)

        # Measure BLIP Time
        start_blip = time.time()
        caption = generate_caption(img_path)
        end_blip = time.time()
        blip_time = end_blip - start_blip
        
        all_captions += " " + caption
        
        stats.append({
            'Image': img_name,
            'YOLO_Time': yolo_time,
            'BLIP_Time': blip_time,
            'Total_Time': yolo_time + blip_time
        })
        print(f"Processed {img_name}...")

    df = pd.DataFrame(stats)

    # --- PLOT 1: INFERENCE LATENCY COMPARISON ---
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    # Plotting mean times
    times = pd.DataFrame({
        'Model': ['Object Detection (YOLO)', 'Semantic Captioning (BLIP)'],
        'Time (s)': [df['YOLO_Time'].mean(), df['BLIP_Time'].mean()]
    })
    sns.barplot(x='Model', y='Time (s)', data=times, palette='viridis')
    plt.title('Average Inference Latency per Component', fontsize=14, fontweight='bold')
    plt.ylabel('Time (Seconds)')
    plt.savefig(os.path.join(OUTPUT_FOLDER, '1_inference_latency.png'))
    plt.close()
    print("✅ Generated: 1_inference_latency.png")

    # --- PLOT 2: CONFIDENCE SCORE DISTRIBUTION ---
    plt.figure(figsize=(10, 6))
    sns.histplot(confidences, bins=20, kde=True, color='#2563eb')
    plt.title('Distribution of Object Detection Confidence Scores', fontsize=14, fontweight='bold')
    plt.xlabel('Confidence Score (0.0 - 1.0)')
    plt.ylabel('Count of Detections')
    plt.axvline(x=sum(confidences)/len(confidences), color='red', linestyle='--', label='Mean Confidence')
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_FOLDER, '2_confidence_distribution.png'))
    plt.close()
    print("✅ Generated: 2_confidence_distribution.png")

    # --- PLOT 3: TOP DETECTED OBJECTS ---
    plt.figure(figsize=(12, 6))
    class_counts = pd.Series(all_classes).value_counts().head(10) # Top 10 objects
    sns.barplot(x=class_counts.values, y=class_counts.index, palette='magma')
    plt.title('Top 10 Detected Object Categories', fontsize=14, fontweight='bold')
    plt.xlabel('Frequency')
    plt.savefig(os.path.join(OUTPUT_FOLDER, '3_object_frequency.png'))
    plt.close()
    print("✅ Generated: 3_object_frequency.png")

    # --- PLOT 4: SEMANTIC WORD CLOUD ---
    plt.figure(figsize=(10, 5))
    wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='ocean').generate(all_captions)
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Semantic Concept Word Cloud', fontsize=14, fontweight='bold')
    plt.savefig(os.path.join(OUTPUT_FOLDER, '4_semantic_wordcloud.png'))
    plt.close()
    print("✅ Generated: 4_semantic_wordcloud.png")

    print(f"\n🎉 All plots saved in folder: '{OUTPUT_FOLDER}'")

if __name__ == "__main__":
    generate_performance_plots()