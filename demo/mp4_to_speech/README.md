# Extracting Tabular Acoustic/Speech Data from Video

This will extract Acoustic/Speech from `mp4` video to `csv` format. The generated `csv` files are created inside the source folder.

## Prerequisites

I have only tested on MacOS, but should also work on most favors of Linux.

Using:

- Python 3.11+

I would highly recommend using something like:

- conda - <https://docs.anaconda.com/free/miniconda/>
- venv - <https://docs.python.org/3/library/venv.html>

### Deepgram Transcription

In order to capture and align the acoustic data to speech, we need to enlist the help a Speech-to-Text platform. In this demo which is required for the Python code provided, we use [https://deepgram.com/](https://deepgram.com/).

You can sign up for a free account and get $200 in credits which is for about 50 hours of audio.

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

We first need to extract the `mp4` into `wav` (or linear16) files. To do this, run the following command:

```bash
./mp4-to-wav.sh data/BBT/sarcasm
./mp4-to-wav.sh data/BBT/normal
./mp4-to-wav.sh data/FRIENDS/sarcasm
./mp4-to-wav.sh data/FRIENDS/normal
./mp4-to-wav.sh data/GOLDENGIRLS/sarcasm
./mp4-to-wav.sh data/GOLDENGIRLS/normal
```

Next we need to extract the Acoustic/Speech data from the `wav` files and capture them into CSV format. To do this, run the following command:

```bash
python wav_features_to_csv.py
```

This will create csv files for each` wav` in the following directories:

- data/BBT/sarcasm
- data/BBT/normal
- data/FRIENDS/sarcasm
- data/FRIENDS/normal
- data/GOLDENGIRLS/sarcasm
- data/GOLDENGIRLS/normal

You only need the `csv` files. To save disk space, you can delete `mp4` videos, `json` transcription results, and `wav` files in each of the 6 directories above.

Copy this processed dataset into the `speech` directory located one level/directory up.
