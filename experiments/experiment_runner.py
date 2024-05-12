import argparse

from faster_whisper import WhisperModel
from dataset_loader import DatasetLoader, DatasetRecord, Dataset



parser = argparse.ArgumentParser(description='Whisper prompt-engineering experiments')
parser.add_argument('--experiment', type=str, default=None, help='Name the Experiment JSON file to run, if None, all experiment JSON files will be run.')
parser.add_argument('--id', type=int, default=None, help='ID of the Experiment to run, if None, all experiments will be run.')
parser.add_argument('--prompt', type=str, default='', help='Prompt to be used as aditional parameters with all of the experiment, default is empty string.')
parser.add_argument('--prompt_index', type=lambda x: int(x) if x is not None else None , default=None, help='Index of the prompt to be used as aditional parameters with all of the experiment, default is -1 which runs the last prompt only.')
parser.add_argument('--dataset', type=str, default='generated', choices=['test', 'generated'] , help='Which part of the dataset is to be used for the experiment, default is normal.')
# parser.add_argument('--grid_search', action='store_true', default=False, help='Whether to run grid search or not for combining the experiments, default is False.')
parser.add_argument('--combine', nargs="*", default=None, help='Combine the experiments with the given name, default is None.')

parser.add_argument('--dev', action='store_true', default=False, help='Whether to run the experiment in development mode or not, default is False.')

class ExperimentRunner:
    pass

def main(args: argparse.Namespace):
    pass

if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)

__all__ = ['ExperimentRunner']