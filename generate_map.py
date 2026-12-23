import os
import math
import subprocess
import torch
import numpy as np
import librosa

# --- Configuration ---
MODEL_PATH = "models/automapper_best.pth"
AUDIO_FILE = "test_song.mp3" 

SAMPLE_RATE = 22050
N_MELS = 80
HOP_LENGTH = 512

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device for generation: {device}")

# --- 1. Rebuild the Model Architecture ---
from model import CRNN_AutoMapper


# --- Physics Engine 2.0: Kinematics Simulator ---
def max_dist_in_time(dt_ms):
    """
    Simulates human cursor momentum. 
    Calculates the maximum physical distance (in lanes) a player can slide 
    their box given a specific time window, accounting for acceleration.
    """
    if dt_ms <= 0: 
        return 0.0
        
    # Buffed kinematic limits to feel snappy and highly responsive
    max_accel = 0.0004  # lanes per ms^2 
    max_v = 0.025       # lanes per ms (~25 lanes per second top speed)
    t_accel = max_v / max_accel 
    
    if dt_ms <= 2 * t_accel:
        half_t = dt_ms / 2.0
        return max_accel * (half_t ** 2)
    else:
        d_accel = max_accel * (t_accel ** 2)
        t_const = dt_ms - (2 * t_accel)
        return d_accel + (max_v * t_const)


# --- 2. Generation Logic ---
def generate_map(audio_path, model_path, unified_difficulty):
    # Translate the 1-40 scale into our 3 AI metrics dynamically
    diff_multiplier = (unified_difficulty / 40.0) ** 2.5
    
    target_od = max(1.0, min(10.0, 3.5 + diff_multiplier * 5.5))
    target_density = max(1.0, 2.0 + diff_multiplier * 18.0)
    target_variance = max(0.0, min(5.0, 1.0 + diff_multiplier * 3.5))
    
    if not os.path.exists(audio_path):
        print(f"Error: Could not find audio file '{audio_path}'")
        return
        
    print(f"Translating Difficulty {unified_difficulty}/40 -> OD: {target_od:.1f} | NPS: {target_density:.1f} | Style: {target_variance:.2f}")
    print(f"Loading Model State from {model_path}...")
    model = CRNN_AutoMapper().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval() 
    
    # 1. Demucs Stem Separation
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    audio_dir = os.path.dirname(os.path.abspath(audio_path)) or "."
    demucs_out_dir = os.path.join(audio_dir, "htdemucs", base_name)
    
    if not os.path.exists(demucs_out_dir) or len(os.listdir(demucs_out_dir)) < 4:
        print("Running Demucs stem separation on target audio...")
        subprocess.run(["demucs", "-n", "htdemucs", "-o", audio_dir, audio_path], check=True)

    print(f"Processing 4-Channel Stems for: {audio_path}")
    stems = ["drums.wav", "bass.wav", "other.wav", "vocals.wav"]
    y_stems = {}
    
    # Load all stems into memory first
    for stem in stems:
        stem_path = os.path.join(demucs_out_dir, stem)
        y_stem, sr_stem = librosa.load(stem_path, sr=SAMPLE_RATE, mono=True)
        y_stems[stem] = y_stem
        
    y_all_combined = sum(y_stems.values())
    y_vocals = y_stems["vocals.wav"]
    y_other = y_stems["other.wav"]

    # --- DYNAMIC INSTRUMENTAL DETECTION ---
    # Calculate the average volume (RMS energy) of the vocals vs the other melodic instruments
    rms_vocals = np.mean(librosa.feature.rms(y=y_vocals))
    rms_other = np.mean(librosa.feature.rms(y=y_other))
    
    # Demucs usually leaves some "bleed" (hi-hats or synths leaking into the vocal track).
    # If the vocal track is < 20% of the energy of the main instruments, it's an instrumental track!
    is_instrumental = rms_vocals < (rms_other * 0.20)
    
    if is_instrumental:
        print(" -> Instrumental track detected. Focusing on main synths/instruments.")
        vocal_weight = 0.0 # Ignore vocal bleed completely to prevent ghost-pitch tracking
        other_weight = 2.5 # Heavily prioritize the 'other' stem for pitch tracking
        vocal_spec_boost = 1.0
        other_spec_boost = 1.25
    else:
        print(" -> Vocal track detected. Focusing on vocals.")
        vocal_weight = 3.0
        other_weight = 0.8
        vocal_spec_boost = 1.25
        other_spec_boost = 1.10

    # Build Spectrograms with dynamic focus boosts
    stem_specs = []
    for stem in stems:
        y_stem = y_stems[stem]
        S = librosa.feature.melspectrogram(y=y_stem, sr=SAMPLE_RATE, n_mels=N_MELS, hop_length=HOP_LENGTH)
        S_dB = librosa.power_to_db(S, ref=np.max)
        spec = S_dB.T
        spec = (spec - spec.min()) / (spec.max() - spec.min() + 1e-8)
        
        if stem == "vocals.wav":
            spec = np.clip(spec * vocal_spec_boost, 0.0, 1.0)
        elif stem == "other.wav":
            spec = np.clip(spec * other_spec_boost, 0.0, 1.0)
            
        spec = spec.astype(np.float32)
        stem_specs.append(spec)
        
    y_melody_combined = (y_vocals * vocal_weight) + (y_other * other_weight)
        
    min_frames = min(s.shape[0] for s in stem_specs)
    stem_specs = [s[:min_frames, :] for s in stem_specs]
    spectrogram = np.stack(stem_specs, axis=-1)
    
    frame_duration_ms = (HOP_LENGTH / SAMPLE_RATE) * 1000.0
    num_frames = min_frames
    song_duration_sec = (num_frames * frame_duration_ms) / 1000.0
    
    x_tensor = torch.tensor(spectrogram).permute(2, 0, 1).unsqueeze(0).to(device) 
    d_tensor = torch.tensor([[target_od, target_density, target_variance]], dtype=torch.float32).to(device) 
    
    print("Generating AI Base Predictions...")
    with torch.no_grad():
        predictions = model(x_tensor, d_tensor)
        probabilities = torch.softmax(predictions, dim=-1)
        probs_array = probabilities.squeeze(0).cpu().numpy()

    # --- AI Confidence Normalization (Auto-Gain) ---
    print("Normalizing AI Confidence for Dynamic Range (Quiet vs Loud)...")
    # Asymmetric window: Look back slightly (250ms), but look forward mostly (750ms).
    # This prevents the AI from being "deafened" by a loud note that just ended!
    lookback_frames = int(0.25 * 1000.0 / frame_duration_ms) 
    lookahead_frames = int(0.75 * 1000.0 / frame_duration_ms)
    
    local_max_probs = np.zeros(num_frames)
    for i in range(num_frames):
        start = max(0, i - lookback_frames)
        end = min(num_frames, i + lookahead_frames)
        
        # Use the 95th percentile instead of the absolute max. 
        # This completely ignores rogue loud spikes so the baseline sensitivity stays accurate.
        local_max_probs[i] = np.percentile(probs_array[start:end, :, 1], 95)
        
    # Apply a smooth rolling average so the gain glides rather than stutters
    local_max_probs = np.convolve(local_max_probs, np.ones(15)/15.0, mode='same')

    # --- Advanced Musical Pitch Tracking (PYIN) ---
    print("Extracting Accurate Melody Pitch Contours (Probabilistic YIN)... this may take a moment.")
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y=y_melody_combined, 
        fmin=librosa.note_to_hz('C2'), 
        fmax=librosa.note_to_hz('C7'), 
        sr=SAMPLE_RATE, 
        frame_length=2048, 
        hop_length=HOP_LENGTH
    )
    
    pitch_contour = np.nan_to_num(f0)[:num_frames]
    pitch_delta = np.zeros_like(pitch_contour)
    
    for i in range(5, len(pitch_contour)):
        if pitch_contour[i] > 0 and pitch_contour[i-5] > 0:
            pitch_delta[i] = pitch_contour[i] - pitch_contour[i-5]

    # --- Musical Quantization (Rhythm Snapping) ---
    print("Analyzing rhythm for beat snapping...")
    tempo, beat_frames = librosa.beat.beat_track(y=y_all_combined, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    beat_times = librosa.frames_to_time(beat_frames, sr=SAMPLE_RATE, hop_length=HOP_LENGTH) * 1000.0
    
    snap_grid = []
    sub_beat_dur = 0
    if len(beat_times) > 1:
        beat_dur = np.median(np.diff(beat_times))
        sub_beat_dur = beat_dur / 4.0 
        
        curr = beat_times[0]
        while curr > 0:
            snap_grid.append(curr)
            curr -= sub_beat_dur
            
        curr = beat_times[0]
        end_time_ms = num_frames * frame_duration_ms
        while curr < end_time_ms + 2000: 
            snap_grid.append(curr)
            curr += sub_beat_dur
            
        snap_grid = np.array(sorted(list(set(snap_grid))))
    
    def get_snapped_time(t_ms):
        if len(snap_grid) == 0:
            return int(t_ms)
        idx = np.argmin(np.abs(snap_grid - t_ms))
        closest_snap = snap_grid[idx]
        if np.abs(closest_snap - t_ms) <= (sub_beat_dur * 1.5):
            return int(closest_snap)
        return int(t_ms)

    # --- Phase 1: Over-Generate with Flow & Physics 2.0 Constraints ---
    print("Applying Cursor Kinematics & Musical Flow Constraints...")
    min_gap_ms = max(30, 130 - (target_od * 10))
    min_gap_frames = int(min_gap_ms / frame_duration_ms)
    
    MAX_CHORD = 2 if target_density < 16.0 else 3
    
    candidate_notes = []
    last_note_frame = [-999] * 7 
    
    last_global_note_time_ms = -9999
    current_center_of_mass = 3.0 
    hold_end_frames = [-1] * 7 
    
    for frame_idx in range(num_frames):
        time_ms = int(frame_idx * frame_duration_ms)
        time_since_last_action = time_ms - last_global_note_time_ms
        
        # Dynamic Sensitivity: AI is more sensitive during quiet parts, stricter during loud parts
        dynamic_base_threshold = max(0.010, local_max_probs[frame_idx] * 0.22)
        
        active_hold_lanes = [l for l in range(7) if hold_end_frames[l] >= frame_idx]
        releasing_hold_lanes = [l for l in range(7) if hold_end_frames[l] == frame_idx]

        delta = pitch_delta[frame_idx]
        flow_bias = np.zeros(7)
        
        # --- EDGE GRAVITY (Expansion Bias) ---
        # Counteracts the "middle lane clumping". Forces the AI to utilize the outer lanes 
        # during loud sections, scaling aggressively with the requested difficulty/variance.
        intensity = local_max_probs[frame_idx]
        edge_gravity = (target_variance / 5.0) * 0.12 * intensity
        flow_bias[0] += edge_gravity
        flow_bias[1] += edge_gravity * 0.5
        flow_bias[5] += edge_gravity * 0.5
        flow_bias[6] += edge_gravity

        # Apply Pitch-Derivative Routing OR Dynamic Rhythmic Sway
        # Lowered threshold from 15.0 to 3.0 so the map traces every nuance of the melody
        if delta > 3.0: 
            for l in range(math.ceil(current_center_of_mass), 7):
                flow_bias[l] += 0.15 
        elif delta < -3.0: 
            for l in range(0, math.floor(current_center_of_mass) + 1):
                flow_bias[l] += 0.15 
        else:
            # --- DYNAMIC SWAY ---
            # Speed and amplitude now scale with the song's volume. Grooves hard during drops!
            sway_speed = 600.0 / max(0.5, intensity * 2.0)
            sway = math.sin(time_ms / sway_speed) * (0.10 + (0.05 * intensity))
            
            if sway > 0:
                for l in range(math.ceil(current_center_of_mass), 7):
                    flow_bias[l] += sway
            else:
                for l in range(0, math.floor(current_center_of_mass) + 1):
                    flow_bias[l] += abs(sway)
                
        potential_chords = []
        for lane in range(7):
            if lane in active_hold_lanes:
                continue
                
            if frame_idx <= hold_end_frames[lane] + max(2, min_gap_frames // 2):
                continue
                
            distance_from_center = abs(lane - current_center_of_mass)
            physical_travel_needed = max(0, distance_from_center - 1.0)
            
            achievable_dist = max_dist_in_time(time_since_last_action)
            if physical_travel_needed > (achievable_dist + 0.5):
                continue 

            raw_prob = probs_array[frame_idx, lane, 1]
            
            # --- PROGRESSIVE ANTI-JACK ---
            frames_since_last = frame_idx - last_note_frame[lane]
            recovery = 1.0
            if frames_since_last < (min_gap_frames * 3):
                recovery = min(1.0, 0.30 + 0.70 * (frames_since_last / (min_gap_frames * 3)))
                
            # Apply anti-jack to the pure acoustic probability
            effective_raw_prob = raw_prob * recovery
            
            # --- ACOUSTIC REALITY GATE FIX ---
            # MUST strictly pass the dynamic threshold BEFORE any flow/sway/entropy is applied.
            # This completely prevents Rhythmic Sway from hallucinating phantom notes in absolute silence.
            if effective_raw_prob <= dynamic_base_threshold or frames_since_last <= min_gap_frames:
                continue
                
            # --- ACOUSTIC ENTROPY & TIE-BREAKERS ---
            # Now we apply sway and entropy to decide the *best* lane among valid acoustic hits
            entropy = np.random.uniform(0.0, 0.03)
            adjusted_prob = effective_raw_prob + flow_bias[lane] + entropy
            
            potential_chords.append((lane, adjusted_prob, effective_raw_prob))
                
        if len(potential_chords) > 0:
            potential_chords.sort(key=lambda x: x[1], reverse=True)
            
            accepted_this_frame = []
            for lane, adj_prob, eff_raw_prob in potential_chords:
                
                concurrent_actions = len(accepted_this_frame) + len(releasing_hold_lanes)
                
                # Confidence Gate uses the STRICT acoustic probability to prevent fake chords!
                required_confidence = dynamic_base_threshold * (1.0 + (concurrent_actions * 1.5))
                if eff_raw_prob < required_confidence:
                    continue
                
                test_lanes = active_hold_lanes + [n[0] for n in accepted_this_frame] + [lane]
                
                if not (max(test_lanes) - min(test_lanes) <= 2):
                    continue
                    
                if len(set(test_lanes)) > MAX_CHORD:
                    continue

                if concurrent_actions == 0:
                    accepted_this_frame.append((lane, adj_prob, eff_raw_prob))
                else:
                    # Reluctant 2-Chords: Raised minimum raw confidence from 0.30 to 0.35
                    if eff_raw_prob < 0.35:
                        continue
                        
                    primary_eff_raw_prob = eff_raw_prob # Fix for UnboundLocalError
                    if len(accepted_this_frame) > 0:
                        primary_eff_raw_prob = accepted_this_frame[0][2]
                        # Reluctant 2-Chords: Must be within 80% of the primary note's volume (up from 75%)
                        if eff_raw_prob < primary_eff_raw_prob * 0.80:
                            continue
                            
                    # --- SPLIT CHORD PENALTY ---
                    # Checks if we are creating a 2-note chord with a 1-lane gap (e.g. Lanes 1 and 3)
                    unique_test_lanes = set(test_lanes)
                    if len(unique_test_lanes) == 2 and (max(unique_test_lanes) - min(unique_test_lanes) == 2):
                        # Requires extreme confidence to force the player to split their fingers
                        if eff_raw_prob < 0.45 or eff_raw_prob < primary_eff_raw_prob * 0.90:
                            continue
                        
                    accepted_this_frame.append((lane, adj_prob, eff_raw_prob))
                    
            for lane, adj_prob, eff_raw_prob in accepted_this_frame:
                snapped_time = get_snapped_time(time_ms)
                
                lookahead = min(6, num_frames - frame_idx - 1)
                will_hold = False
                end_snapped_time = snapped_time
                
                if lookahead > 0:
                    avg_hold = np.mean(probs_array[frame_idx+1 : frame_idx+1+lookahead, lane, 2])
                    
                    # HOLD NOTE NERF: Increased confidence to 85% to drastically reduce frequency
                    if avg_hold > 0.85: 
                        search_idx = frame_idx + 1
                        
                        # HOLD CONTINUATION NERF: Increased sustain confidence to 65% to cut them shorter naturally
                        while search_idx < num_frames and probs_array[search_idx, lane, 2] > 0.65:
                            search_idx += 1
                            
                        # HOLD LENGTH: Minimum visual hold length 250ms to ensure they are only used for obvious long sustains
                        if (search_idx - frame_idx) * frame_duration_ms >= 250:
                            will_hold = True
                            end_snapped_time = get_snapped_time(int(search_idx * frame_duration_ms))
                            hold_end_frames[lane] = search_idx
                
                candidate_notes.append({
                    "time": snapped_time,
                    "end_time": end_snapped_time if will_hold else snapped_time,
                    "lane": lane,
                    "prob": adj_prob,
                    "is_hold": will_hold,
                    "frame_idx": frame_idx
                })
                last_note_frame[lane] = hold_end_frames[lane] if will_hold else frame_idx
                
            lanes_hit = active_hold_lanes + [n[0] for n in accepted_this_frame]
            if lanes_hit:
                current_center_of_mass = np.mean(lanes_hit)
                last_global_note_time_ms = time_ms


    # --- Phase 1.5: Time-Grid Quantization & Final Physics Check ---
    print("Quantizing to beat grid and enforcing strict physical bounds...")
    snapped_groups = {}
    for note in candidate_notes:
        t = note["time"]
        if t not in snapped_groups:
            snapped_groups[t] = []
        snapped_groups[t].append(note)
        
    candidate_notes = []
    active_holds = []
    
    for t in sorted(snapped_groups.keys()):
        # Remove holds that have completely finished before this beat
        active_holds = [h for h in active_holds if h["end_time"] > t]
        active_hold_lanes_at_t = [h["lane"] for h in active_holds]
        
        notes_on_beat = snapped_groups[t]
        notes_on_beat.sort(key=lambda x: x["prob"], reverse=True)
        
        accepted_on_beat = []
        for note in notes_on_beat:
            test_lanes = active_hold_lanes_at_t + [n["lane"] for n in accepted_on_beat] + [note["lane"]]
            
            # Final physical checks post-snapping!
            if len(set(test_lanes)) <= MAX_CHORD and (max(test_lanes) - min(test_lanes) <= 2):
                
                # --- SPLIT CHORD PENALTY (Post-Snap) ---
                # Ensure notes snapped from adjacent frames don't accidentally create cheap split chords
                unique_test_lanes = set(test_lanes)
                if len(unique_test_lanes) == 2 and (max(unique_test_lanes) - min(unique_test_lanes) == 2):
                    if note["prob"] < 0.45:
                        continue
                        
                accepted_on_beat.append(note)
                if note["is_hold"]:
                    active_holds.append(note)
                    
        candidate_notes.extend(accepted_on_beat)


    # --- Phase 2: Dynamic Local Budgeting & Anti-Clustering ---
    TARGET_TOTAL_NOTES = int(song_duration_sec * target_density)
    
    MAX_NOTES_PER_WINDOW = max(3, int(target_density * 1.35)) 
    WINDOW_HALF_SIZE_MS = 500 
    
    print(f"Global Budget: Trimming to {TARGET_TOTAL_NOTES} notes...")
    print(f"Anti-Clustering: Capping local density to {MAX_NOTES_PER_WINDOW} notes per second...")
    
    candidate_notes.sort(key=lambda x: x["prob"], reverse=True)
    
    final_notes = []
    for note in candidate_notes:
        count_in_window_start = 0
        count_in_window_end = 0
        
        for accepted in final_notes:
            if abs(accepted["time"] - note["time"]) <= WINDOW_HALF_SIZE_MS:
                count_in_window_start += 1
            if accepted["is_hold"] and abs(accepted["end_time"] - note["time"]) <= WINDOW_HALF_SIZE_MS:
                count_in_window_start += 1
                
            if note["is_hold"]:
                if abs(accepted["time"] - note["end_time"]) <= WINDOW_HALF_SIZE_MS:
                    count_in_window_end += 1
                if accepted["is_hold"] and abs(accepted["end_time"] - note["end_time"]) <= WINDOW_HALF_SIZE_MS:
                    count_in_window_end += 1
                    
        if count_in_window_start < MAX_NOTES_PER_WINDOW and (not note["is_hold"] or count_in_window_end < MAX_NOTES_PER_WINDOW):
            final_notes.append(note)
            
        if len(final_notes) >= TARGET_TOTAL_NOTES:
            break
            
    final_notes.sort(key=lambda x: x["time"])


    # --- 3. Format & Write out the .osu file ---
    lane_x_coords = [36, 109, 182, 256, 329, 402, 475]
    hit_objects = []
    
    for note in final_notes:
        x = lane_x_coords[note["lane"]]
        
        if note["is_hold"] and (note["end_time"] - note["time"]) >= 250: # Restored minimum visual hold length to 250ms
            hit_object_string = f"{x},192,{note['time']},128,0,{note['end_time']}:0:0:0:0:"
        else:
            hit_object_string = f"{x},192,{note['time']},1,0,0:0:0:0:"
            
        hit_objects.append(hit_object_string)

    filename = os.path.basename(audio_path)
    title = os.path.splitext(filename)[0]
    output_filename = f"{title}.osu"
    
    osu_content = [
        "osu file format v14",
        "",
        "[General]",
        f"AudioFilename: {filename}",
        "AudioLeadIn: 0",
        "Mode: 3",
        "",
        "[Metadata]",
        f"Title:{title}",
        f"Artist:AI Auto-Mapper",
        f"Creator:Kinematics + PYIN Flow",
        f"Version:Diff {unified_difficulty} (OD {target_od:.1f})",
        "",
        "[Difficulty]",
        "CircleSize:7",
        f"OverallDifficulty:{target_od}",
        "",
        "[TimingPoints]",
        "0,500,4,1,0,100,1,0", 
        "",
        "[HitObjects]"
    ]
    
    osu_content.extend(hit_objects)
    
    with open(output_filename, 'w', encoding='utf-8') as f:
        f.write("\n".join(osu_content))
        
    actual_density = len(hit_objects) / song_duration_sec
    print(f"\nComplete. Generated '{output_filename}'.")
    print(f"Requested Density: {target_density:.2f} | Actual Achieved Density: {actual_density:.2f}")

if __name__ == "__main__":
    print("osu! Beatmap Generator")
    target_audio = input(f"Enter audio filename (default: {AUDIO_FILE}): ") or AUDIO_FILE
    try:
        user_diff = float(input("Unified Difficulty Level (1 to 40 standard, higher accepted): "))
        user_diff = max(1.0, user_diff) # Prevent negative/zero, but allow exceeding 40!
    except ValueError:
        print("Invalid input, defaulting to Difficulty 20")
        user_diff = 20.0
        
    generate_map(target_audio, MODEL_PATH, user_diff)