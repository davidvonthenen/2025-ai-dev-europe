# Extracting Tabular Facial Landmark Data from Video

This will extract Facial Landmarks using dlib from `mp4` video to `csv` format. The generated `csv` files are created inside the source folder.

## Prerequisites
I have only tested on MacOS, but should also work on most favors of Linux.

Using:

- Python 3.11+

I would highly recommend using something like:

- conda - <https://docs.anaconda.com/free/miniconda/>
- venv - <https://docs.python.org/3/library/venv.html>

## Installation

Install the required packages by running in your (virtual) environment:

```bash
pip install -r requirements.txt
```

## Download The Raw Videos

Cleaned up version of the dataset organized by show (minus SARCASMOHOLICS show - was too problematic):
https://drive.google.com/file/d/1JnumcBYGlqvVwR7DfpsKzMgCJrLBcdlk/view?usp=drive_link

Alternate Download: 
https://drive.google.com/file/d/1CDHCXZdientaIhg98SM19YXNQhiGvAEc/view?usp=drive_link

Take a look at `DOWNLOAD_RAW_DATA_README.txt` in this directory for other options. However, this session and results used the dataset provided above.

## Running the Example

Extract the zip above and place them into a folder named `data`.

We first need to extract the `mp4` to individual frames. To do this, run the following command:

```bash
./extract_video_to_frames.sh data/BBT/sarcasm
./extract_video_to_frames.sh data/BBT/normal
./extract_video_to_frames.sh data/FRIENDS/sarcasm
./extract_video_to_frames.sh data/FRIENDS/normal
./extract_video_to_frames.sh data/GOLDENGIRLS/sarcasm
./extract_video_to_frames.sh data/GOLDENGIRLS/normal
```

Next we need to extract the Facial Landmark from the individual frames and capture them into CSV format. To do this, run the following command:

```bash
python frames_to_csv.py
```

This will create csv files for each video in the following directories:

- data/BBT/sarcasm
- data/BBT/normal
- data/FRIENDS/sarcasm
- data/FRIENDS/normal
- data/GOLDENGIRLS/sarcasm
- data/GOLDENGIRLS/normal

You only need the `csv` files. To save disk space, you can delete the subfolders of the raw frames `X_YYY` and the `mp4` videos in each of the 6 directories above.

Copy this processed dataset into the `facial` directory located one level/directory up.
