import os
import glob
import math
import traceback
import subprocess
import numpy as np
import librosa
import random

# --- Configuration ---
INPUT_DIR = "training_data"
OUTPUT_DIR = "processed_data"

SAMPLE_RATE = 22050 
N_MELS = 80         
HOP_LENGTH = 512    

def setup_directory():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")

def parse_osu_difficulty(osu_filepath):
    try:
        with open(osu_filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith("OverallDifficulty:"):
                    return float(line.split(":")[1].strip())
    except Exception:
        pass
    return 5.0 

def parse_osu_labels(osu_filepath, num_audio_frames, frame_duration_ms, speed_multiplier=1.0):
    """
    Reads an .osu file and converts [HitObjects] into a binary matrix.
    speed_multiplier scales the timestamps if the audio was time-stretched!
    """
    labels = np.zeros((num_audio_frames, 7), dtype=np.int8)
    lanes_used = []
    
    try:
        with open(osu_filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        in_hit_objects = False
        for line in lines:
            line = line.strip()
            if line == '[HitObjects]':
                in_hit_objects = True
                continue
                
            if in_hit_objects and line:
                parts = line.split(',')
                if len(parts) >= 6:
                    x = int(parts[0])
                    # Scale time if audio was sped up or slowed down
                    time_ms = int(int(parts[2]) / speed_multiplier)
                    type_flag = int(parts[3])
                    
                    lane = min(6, math.floor(x * 7 / 512))
                    lanes_used.append(lane)
                    
                    start_frame_idx = int(time_ms / frame_duration_ms)
                    
                    if start_frame_idx < num_audio_frames:
                        labels[start_frame_idx, lane] = 1 
                        
                    is_long = (type_flag & 128) != 0
                    if is_long:
                        end_time_ms = int(int(parts[5].split(':')[0]) / speed_multiplier)
                        end_frame_idx = int(end_time_ms / frame_duration_ms)
                        end_frame_idx = min(end_frame_idx, num_audio_frames - 1)
                        
                        for frame in range(start_frame_idx + 1, end_frame_idx + 1):
                            labels[frame, lane] = 2
                            
        # Calculate Mapper Style Conditioning (Variance of Lane Spread)
        # Low variance = chord jack/center focused. High variance = chaotic jump streams.
        lane_variance = np.var(lanes_used) if len(lanes_used) > 0 else 0.0
                        
        return labels, lane_variance
    except Exception as e:
        print(f"      -> Error parsing labels in {osu_filepath}: {e}")
        return None, 0.0

def process_audio_and_labels(stems_dict, folder_name, osu_files, suffix="", speed=1.0, pitch_steps=0):
    """Generates the Spectrogram and parses labels for a specific augmentation."""
    stem_specs = []
    
    for stem_name, y_orig in stems_dict.items():
        y = np.copy(y_orig)
        
        # Apply Augmentations to the raw audio array
        if speed != 1.0:
            y = librosa.effects.time_stretch(y, rate=speed)
        if pitch_steps != 0:
            y = librosa.effects.pitch_shift(y, sr=SAMPLE_RATE, n_steps=pitch_steps)
            
        S = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_mels=N_MELS, hop_length=HOP_LENGTH)
        S_dB = librosa.power_to_db(S, ref=np.max)
        spec = S_dB.T 
        spec = (spec - spec.min()) / (spec.max() - spec.min() + 1e-8)
        stem_specs.append(spec.astype(np.float16))
        
    min_frames = min(s.shape[0] for s in stem_specs)
    stem_specs = [s[:min_frames, :] for s in stem_specs]
    spectrogram = np.stack(stem_specs, axis=-1)
    
    num_audio_frames = min_frames
    frame_duration_ms = (HOP_LENGTH / SAMPLE_RATE) * 1000.0

    successful_maps = 0
    for osu_file in osu_files:
        diff_name = os.path.splitext(os.path.basename(osu_file))[0]
        
        labels, lane_variance = parse_osu_labels(osu_file, num_audio_frames, frame_duration_ms, speed_multiplier=speed)
        
        if labels is not None:
            overall_difficulty = parse_osu_difficulty(osu_file)
            total_notes = np.sum(labels == 1)
            duration_seconds = (num_audio_frames * frame_duration_ms) / 1000.0
            note_density = total_notes / duration_seconds if duration_seconds > 0 else 0
            
            # --- THE NEW 3D METRICS TENSOR ---
            # [OD, Density, Style Variance]
            difficulty_metrics = np.array([overall_difficulty, note_density, lane_variance], dtype=np.float32)

            safe_diff_name = "".join([c for c in diff_name if c.isalpha() or c.isdigit()]).rstrip()
            output_filename = f"{folder_name}_{safe_diff_name}{suffix}.npz"
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            
            np.savez_compressed(output_path, X=spectrogram, Y=labels, D=difficulty_metrics)
            successful_maps += 1
            
    return successful_maps

def process_song_folder(folder_path):
    folder_name = os.path.basename(folder_path)
    audio_files = glob.glob(os.path.join(folder_path, "*.mp3")) + glob.glob(os.path.join(folder_path, "*.ogg"))
    osu_files = glob.glob(os.path.join(folder_path, "*.osu"))
    
    if not audio_files or not osu_files:
        return False
        
    audio_path = audio_files[0] 
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    print(f"\nProcessing: {folder_name}")
    
    try:
        demucs_out_dir = os.path.join(folder_path, "htdemucs", base_name)
        if not os.path.exists(demucs_out_dir) or len(os.listdir(demucs_out_dir)) < 4:
            print("  -> Running Demucs stem separation...")
            subprocess.run(["demucs", "-n", "htdemucs", "-o", folder_path, audio_path], check=True)

        print("  -> Loading Audio Stems into Memory...")
        stems = ["drums.wav", "bass.wav", "other.wav", "vocals.wav"]
        loaded_stems = {}
        for stem in stems:
            stem_path = os.path.join(demucs_out_dir, stem)
            y, sr = librosa.load(stem_path, sr=SAMPLE_RATE, mono=True)
            loaded_stems[stem] = y
            
        total_success = 0
            
        # 1. Process the standard, original song
        print("  -> Generating Original Mapping Data...")
        total_success += process_audio_and_labels(loaded_stems, folder_name, osu_files, suffix="_orig")
        
        # 2. Process a Random Augmentation (Doubles dataset size, makes AI tempo/pitch agnostic!)
        aug_type = random.choice(["speed", "pitch"])
        if aug_type == "speed":
            rate = random.choice([0.85, 0.90, 1.10, 1.15]) # Slow down or speed up
            print(f"  -> Generating Augmented Mapping Data (Speed: {rate}x)...")
            total_success += process_audio_and_labels(loaded_stems, folder_name, osu_files, suffix=f"_speed{rate}", speed=rate)
        else:
            steps = random.choice([-3, -2, 2, 3]) # Shift semitones
            print(f"  -> Generating Augmented Mapping Data (Pitch: {steps} steps)...")
            total_success += process_audio_and_labels(loaded_stems, folder_name, osu_files, suffix=f"_pitch{steps}", pitch_steps=steps)
                
        print(f"  -> Successfully generated {total_success} training samples (Original + Augmented).")
        return True

    except Exception as e:
        print(f"  -> Error processing audio/data for {folder_name}: {e}")
        traceback.print_exc()
        return False

def main():
    setup_directory()
    folders = [f.path for f in os.scandir(INPUT_DIR) if f.is_dir()]
    print(f"Found {len(folders)} song folders to process.")
    
    success_count = 0
    for i, folder in enumerate(folders):
        print(f"\n--- Progress: {i+1}/{len(folders)} ---")
        if process_song_folder(folder):
            success_count += 1
            
    print(f"\nPreprocessing Complete! Your augmented data is ready.")

if __name__ == "__main__":
    main()