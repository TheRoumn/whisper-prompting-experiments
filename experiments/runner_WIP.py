import argparse

from faster_whisper import WhisperModel
from dataset_loader import DatasetLoader, DatasetRecord, Dataset



parser = argparse.ArgumentParser(description='Whisper prompt-engineering experiments')
parser.add_argument('--experiment', type=str, default=None, help='Name or ID of the Experiment to run, if None, all experiments will be run.')
parser.add_argument('--prompt', type=str, default='', help='Prompt to be used for all of the experiment, default is empty string.')
parser.add_argument('--dataset', type=str, default='normal',choices=['test', 'generated'] , help='Which part of the dataset is to be used for the experiment, default is normal.')
parser.add_argument('--grid_search', action='store_true', default=False, help='Whether to run grid search or not for combining the experiments, default is False.')

parser.add_argument('--dev', action='store_true', default=False, help='Whether to run the experiment in development mode or not, default is False.')



if __name__ == "__main__":
    pass