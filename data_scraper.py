import os
import requests
import zipfile
import io
import time
import re

# Nerinyan is currently the most robust and actively maintained public osu! mirror.
SEARCH_API_URL = "https://api.nerinyan.moe/search"
DOWNLOAD_API_URL = "https://api.nerinyan.moe/d/"

DATASET_DIR = "training_data"
MAX_SETS_TO_DOWNLOAD = 3000 # 3000 is recomended to finish model training in a day on most mid-to-high-end consumer devices. Lower also works, albeit with lower eventual model quality.
MIN_FAVOURITES = 100 # Guarantee highest-quality maps by requiring community approval

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def setup_directory():
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
        print(f"Created directory: {DATASET_DIR}")

def fetch_beatmap_sets(page=1):
    # m=3 is Mania, s=1 is Ranked, p is the Page number
    params = {
        "m": 3,
        "s": 1,
        "p": page
    }
    
    try:
        response = requests.get(SEARCH_API_URL, params=params, headers=HEADERS, timeout=15)
        if response.status_code == 200:
            data = response.json()
            
            # Safely extract the list regardless of how the API wraps it
            if isinstance(data, list):
                return data
            elif isinstance(data, dict):
                # Fallback if wrapped in a dictionary
                return data.get("data", data.get("beatmapsets", []))
        else:
            print(f"API Error {response.status_code}: {response.text}")
            return []
    except Exception as e:
        print(f"Failed to connect to search API: {e}")
        return []

def extract_7k_data(set_id, set_title):
    download_url = f"{DOWNLOAD_API_URL}{set_id}"
    
    try:
        # Download the .osz file (which is just a standard ZIP archive)
        response = requests.get(download_url, headers=HEADERS, timeout=30)
        
        if response.status_code != 200:
            print(f"  -> Failed to download {set_id}. Status: {response.status_code}")
            return False

        # Open the zip archive directly from memory
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            files_in_archive = archive.namelist()
            
            # Find all .osu files in the archive
            osu_files = [f for f in files_in_archive if f.endswith('.osu')]
            
            valid_7k_maps = []
            audio_files_needed = set()
            
            # 1. Scan the .osu files to ensure they are exactly 7-Keys
            for osu_file in osu_files:
                file_content = archive.read(osu_file).decode('utf-8', errors='ignore')
                
                # Check if it's 7K (CircleSize in Mania dictates key count)
                if "CircleSize:7" in file_content or "CircleSize: 7" in file_content:
                    valid_7k_maps.append((osu_file, file_content))
                    
                    # Extract the audio filename referenced by this map
                    audio_match = re.search(r"AudioFilename:\s*(.+)", file_content)
                    if audio_match:
                        audio_files_needed.add(audio_match.group(1).strip())

            if not valid_7k_maps:
                # Failsafe in case the metadata check was slightly off
                return False

            # 2. Create a specific folder for this song
            song_dir = os.path.join(DATASET_DIR, f"{set_id}_{re.sub(r'[^a-zA-Z0-9]', '_', set_title)}")
            if not os.path.exists(song_dir):
                os.makedirs(song_dir)

            # 3. Save the 7K .osu files
            for filename, content in valid_7k_maps:
                safe_filename = re.sub(r'[\\/*?:"<>|]', "", filename)
                out_path = os.path.join(song_dir, safe_filename)
                with open(out_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"  -> Extracted Map: {safe_filename}")

            # 4. Extract only the required audio files
            for audio_file in audio_files_needed:
                if audio_file in files_in_archive:
                    out_path = os.path.join(song_dir, audio_file)
                    with open(out_path, 'wb') as f:
                        f.write(archive.read(audio_file))
                    print(f"  -> Extracted Audio: {audio_file}")

        return True

    except Exception as e:
        print(f"  -> Error processing set {set_id}: {e}")
        return False

def main():
    setup_directory()
    
    successful_sets = 0
    page = 1
    
    print(f"Beginning search... Will continue scanning until we successfully extract {MAX_SETS_TO_DOWNLOAD} 7K beatmap sets.\n")
    
    while successful_sets < MAX_SETS_TO_DOWNLOAD:
        sets = fetch_beatmap_sets(page=page)
        
        if not sets:
            if successful_sets == 0:
                print("No beatmaps found. The API mirror might be temporarily down.")
            else:
                print("No more beatmaps found on the mirror.")
            break
            
        for beatmap_set in sets:
            if successful_sets >= MAX_SETS_TO_DOWNLOAD:
                break
                
            # --- QUALITY FILTER ---
            # Ensure the map has a high number of community favorites (filtering out bad/old ranked maps)
            favs = beatmap_set.get("favourite_count", beatmap_set.get("FavouriteCount", 0))
            if favs < MIN_FAVOURITES:
                continue
                
            # 1. Filter out non-7K maps by inspecting the JSON metadata BEFORE downloading
            has_7k = False
            beatmaps = beatmap_set.get("beatmaps", beatmap_set.get("ChildrenBeatmaps", []))
            
            if not beatmaps:
                # If API doesn't provide child metadata, default to checking it via download
                has_7k = True 
            else:
                for diff in beatmaps:
                    # CS (CircleSize) is the key count in mania
                    if diff.get("cs") == 7 or diff.get("CS") == 7:
                        has_7k = True
                        break
                        
            if not has_7k:
                continue # Silently skip over maps without 7K difficulties to avoid console spam
                
            # 2. Extract ID with robust casing fallback
            set_id = None
            for key in ["id", "Id", "SetID", "SetId", "BeatmapSetId", "beatmapset_id"]:
                if key in beatmap_set and beatmap_set[key]:
                    set_id = beatmap_set[key]
                    break
                    
            title = beatmap_set.get("title", beatmap_set.get("Title", "Unknown"))
            
            if not set_id:
                continue
                
            print(f"Found High-Quality 7K Set: {title} (ID: {set_id} | Favs: {favs})")
            
            # 3. Download and extract
            if extract_7k_data(set_id, title):
                successful_sets += 1
                print(f"Progress: {successful_sets}/{MAX_SETS_TO_DOWNLOAD} 7K sets successfully acquired.\n")
            
            # Be nice to the public API by sleeping between downloads. Ethical, ethical!
            time.sleep(1.5) 
            
        page += 1 # Advance to the next page of maps if we haven't hit our quota

    print("Scraping complete! Check the 'training_data' folder.")

if __name__ == "__main__":
    main()