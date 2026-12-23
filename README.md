# 7-Key osu!mania-compatible Beatmap Generator


https://github.com/user-attachments/assets/3702b78b-bc3d-47f6-9b83-099f9b4b2f82


## Overview

The 7-Key osu!mania-compatible Beatmap Generator is a system to semi-automatically prepare data for, train, and run inference on, a bespoke Convolutional Recurrent Neural Network for the sole purpose of generating .osu beatmaps. Training data is sourced from the Nerinyan osu! mirror and utilizes Meta's Demucs stem splitter model to prepare a large dataset. The entire training pipeline is designed to be run in approximately a day on mid-to-high-end consumer hardware, tested on an NVIDIA GeForce RTX 4060 Laptop GPU.



## Process

### 1. Data Collection

`data_scraper.py` identifies and downloads into memory high-quality osu!mania .osz compressed beatmaps with 7-Key versions from the Nerinyan osu! mirror. Maps must have at least 100 favorites to be valid.

Next, it extracts only the 7-Key beatmap and audio from the .osz compressed file and saves it to `training_data/`.


### 2. Audio Preprocessing

`preprocess_data.py` uses Demucs to separate each track into four stems.

Each stem is then converted into an 80-band Mel-spectrogram at approx. 23.2ms per frame, then is stacked into a 4-channel tensor X of shape (Time, 80, 4).

The .osu [HitObjects] is parsed into a target label matrix Y of shape (Time, 7), where 0 is empty, 1 is note hit/hold start, and 2 is hold body.

A 3-value vector is computed and associated with each map where D = [OverallDifficulty, NoteDensity, LaneVariance], allowing the model to learn difficulty.

Both the original song and a randomly time-stretched or pitch-shifted version are then saved to `processed_data/` as .npz files.


### 3. Neural Network Training

A custom Convolutional Recurrent Neural Network, CRNN_AutoMapper, is used.
- A 3-layer 2D CNN is used to extract spectral features from the 4 stems.
- The 3D difficulty vector is concatenated at every timestep.
- Finally, a 2-layer bidirectional LSTM uses both prior and future temporal context to output probabilities of empty, note hit/hold, and hold body across all 7 lanes.

A focal loss and class weight system is used to ensure that, as most frames contain no notes, the model is penalized far more for missing a note than it is rewarded for correctly predicting the lack of one.

Randomly, vocals or bass, at a 10% chance each, are muted during training to prevent model fixation on singular stems.
The best checkpoint is saved to `models/automapper_best.pth`.

### 4. Inference and Post-Processing

`generate_map.py` first uses Demucs to separate the inputted track, then detects whether or not the track contains vocals, focusing the model on either the "vocal" or "other" stem, respectively.

Next, the CRNN is run, outputting the raw note probabilities.

Post-processing begins here:
* A confidence normalization script runs, preventing loud sections from consuming the entire note budget.
* Melody pitch direction as determined by `librosa.pyin`, alongside a dynamic sway system, prevents notes from primarily remaining on only a couple of lanes.
* A script built around `librosa.beat.beat_track` ensures note timestamps snap cleanly to a quarter-beat grid.
* Based on input difficulty, a note budget is determined. This budget applies both throughout the entire map, and to certain sections, preventing spikes in note density while ensuring the entire map fits the selected difficulty.
* A kinematic movement engine ensures all notes are possible to hit using mouse input alone by the average human. Originally implemented for usage with a companion mouse-focused rhythm game, but retained due to improving the overall feel of the maps.

A .osu file corresponding to the name of the song is output in the current folder.



## Setup

Use `python -m venv .venv` to create the initial virtual environment, then `pip install -r requirements.txt` inside the venv to download required packages.

Ensure FFmpeg is installed and available on PATH.

While automatic CPU fallbacks are in place, it is **highly** recommended to have an NVIDIA GPU that supports CUDA, especially if training the model rather than just running it. As such, `requirements.txt` uses the CUDA version of PyTorch by default.



## Usage

Activate the venv using `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Linux).

### Inference with a pre-trained model
1. Download the pre-trained model from the Releases page, or train one manually using the directions below. Place the `automapper_best.pth` file in the `models/` folder.
2. Run `python generate_map.py`.
3. Answer the interactive prompts. Unified Difficulty Level automatically scales Overall Difficulty, Note Density, and lane variance.
4. Wait for Demucs to split stems, then the output will appear in the current folder. Future inference of the same track will skip Demucs and instead use the stems saved in `htdemucs/`.

### Model Training
1. Configure `MAX_SETS_TO_DOWNLOAD` at the top of `data_scraper.py`, then run it.
2. Next, run `python preprocess_data.py`. This step can take several hours depending on the number of sets downloaded, even with CUDA.
3. Finally, run `python train_model.py`. Model training ends after 50 epochs or 5 consecutive epochs without improvement in validation loss.
4. Ensure `automapper_best.pth` is present inside the `models/` folder.



## Attribution

Google Gemini 3.1 Pro was used during development through a non-agentic workflow. All generated code has been manually reviewed, tested, and verified.

Demo video audio: "Candyland" by Tobu (https://www.youtube.com/@tobuofficial).
