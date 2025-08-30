# Running Inference for Multimodel

This will run inference using the Acoustic and Landmark checkpoints along the remaining `test` file pairs (notice we need pairs) for accuracy.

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

Speaker `DEPENDENT` - Processed for Multimodal:
https://drive.google.com/file/d/1d1Vso6SLfR562Z9T8W7se-fkUoR8ebLy/view?usp=drive_link

Alternate Download: 
https://drive.google.com/file/d/1GolYJLet2aa1_87K1MnzSUrUx0H7rTKE/view?usp=drive_link


Speaker `INDEPENDENT` - Processed for Multimodal:
https://drive.google.com/file/d/1-o5kwYzDpfQC8zL7boNN0EddN6LZzcpN/view?usp=drive_link

Alternate Download: 
https://drive.google.com/file/d/175RLdNZGmUIYIXFo2MpaZq5wNkKbnvjs/view?usp=drive_link


Take a look at `DOWNLOAD_MULTIMODAL_DATASET_README.txt` in this directory for other options. This session and results used the dataset provided above.

## Copy The PTH CheckPoints From Facial and Speech

If you haven't training your own models, you can download the `DEPENDENT` checkpoint I have trained here:

`Facial CheckPoint`:
https://drive.google.com/file/d/1ZkMf0mYTV9eci01s3sqOtrkp6w6xaa77/view?usp=drive_link

Alternate Download: 
https://drive.google.com/file/d/1G2N2BDq30ZnqK49plnQZNrVebRfl0raQ/view?usp=drive_link


`Speech CheckPoint`:
https://drive.google.com/file/d/1AqVhrt7IkILUGj35W7JBma-TwSBEkNxa/view?usp=drive_link

Alternate Download: 
https://drive.google.com/file/d/1uNy4LELKKkyfSu9dVAArY6xk5z8yx_DZ/view?usp=drive_link


## Running Inference Using TEST Folder

To loop through each pair of files in the `test` folder to predict what the classification is (`normal` vs `sarcasm`), run the following command:

```bash
python predict.py
```
