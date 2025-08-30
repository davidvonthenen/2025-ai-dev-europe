# Training the Facial Landmark Model

This will create a `pth` portable (safetensor) checkpoint model for Facial Landmark classification.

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


The `EASIER` alternative is to use one of the pre-organized datasets below. If you are unsure which to use, just select `DEPENDENT`.

Speaker `DEPENDENT` - Processed for Facial:
https://drive.google.com/file/d/11t5fMDFTXjEyBdFTC9cFBcet1dNozaW6/view?usp=drive_link

Alternate Download: 
https://drive.google.com/file/d/1P5RE93xaBDwrw4GFxv6y-oBj__86GikR/view?usp=drive_link


Speaker `INDEPENDENT` - Processed for Facial:
https://drive.google.com/file/d/1Dk0SkhZNAodmGdHfFejJ0n2y9m54cS3C/view?usp=drive_link

Alternate Download: 
https://drive.google.com/file/d/1JtGCpOy5J2trXkdCrc60bfJJLD3EwMwG/view?usp=drive_link


Take a look at `DOWNLOAD_PROCESSED_FACIAL_DATASET_README.txt` in this directory for other options. This session and results used the datasets provided above.

## Training The Model

You must place your extracted `csv` Facial Landmark data in a folder named `data`.

> If you don't have a crazy GPU (H100), this could take some time (My Macbook m1 took about 12+ hours). If you don't want to wait, take a look at using a GPU Cloud Service. Otherwise, you can download the model I had trained below.

To train the model:

```bash
python train_best_buckets.py
```

## (Optional) If You Don't/Can't Train The Model On Your Own Model, Download Mine Below Instead

If you haven't training your own models, you can download the `DEPENDENT` checkpoint I have trained here:

`Facial CheckPoint`:
https://drive.google.com/file/d/1ZkMf0mYTV9eci01s3sqOtrkp6w6xaa77/view?usp=drive_link

Alternate Download: 
https://drive.google.com/file/d/1G2N2BDq30ZnqK49plnQZNrVebRfl0raQ/view?usp=drive_link

## Running Inference Using TEST Folder

To loop through each file in the `test` folder to predict what the classification is (`normal` vs `sarcasm`), run the following command:

```bash
python predict.py
```
