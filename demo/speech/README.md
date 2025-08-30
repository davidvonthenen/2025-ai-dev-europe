# Training the Acoustic/Speech Model

This will create a `pth` portable (safetensor) checkpoint model for Acoustic/Speech classification.

## Prerequisites

Have only tested on MacOS, but should also work on most favors of Linux.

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

## Save Some Time, Use The CSV Files I Used

For more information on what type of model you are trying to generate (`DEPENDENT` vs `INDEPENDENT`), check out the original MuStARD PDF paper in the `docs` folder at the root of this repo. This will require organizing this data to their specification. 


The `EASIER` alternative is to use one of the pre-organized datasets below. If you are unsure, just select `DEPENDENT`.

Speaker `DEPENDENT` - Processed for Speech:
https://drive.google.com/file/d/1E0RrwfEN9xKbrIYcaL585rHoiMR-umxj/view?usp=drive_link

Alternate Download: 
https://drive.google.com/file/d/1Ry1WzeJPfPZXV3gkhDeJ1tRgTZbS2jVw/view?usp=drive_link


Speaker `INDEPENDENT` - Processed for Speech:
https://drive.google.com/file/d/1YIf6lgkGXUherslPnPA-K3u6CMApNw0v/view?usp=drive_link

Alternate Download: 
https://drive.google.com/file/d/1ZOwO7G98NOd-CMJe5UrBhMn8fJr2QWn7/view?usp=drive_link


Take a look at `DOWNLOAD_PROCESSED_SPEECH_DATASET_README.txt` in this directory for other options. However, this session and results used the dataset provided above.

## Training The Model

You must place your extracted `csv` Acoustic/Speech data in a folder named `data`.

> If you don't have a crazy GPU, this could take some time (My Macbook m2 took about 24+ hours). If you don't want to wait, take a look at using a GPU Cloud Service. Otherwise, you can download the model I had trained below.

To train the model:

```bash
python train-which_with_words.py
```

## (Optional) If You Don't/Can't Train The Model On Your Own Model, Download Mine Below Instead

If you haven't training your own models, you can download the `DEPENDENT` checkpoint I have trained here:

`Speech CheckPoint`:
https://drive.google.com/file/d/1AqVhrt7IkILUGj35W7JBma-TwSBEkNxa/view?usp=drive_link

Alternate Download: 
https://drive.google.com/file/d/1uNy4LELKKkyfSu9dVAArY6xk5z8yx_DZ/view?usp=drive_link

## Running Inference Using TEST Folder

To loop through each file in the `test` folder to predict what the classification is (`normal` vs `sarcasm`), run the following command:

```bash
python predict.py
```
