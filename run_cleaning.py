
import yaml
from mp214.cleaning import prepare_datasets

with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

train, later, holdout = prepare_datasets()

print("Cleaning completed!")
print("Train:", train.shape)
print("Later:", later.shape)
print("Holdout:", holdout.shape)
print("Parameters loaded:", params["model"])
print("Processed files saved in data/processed/")
