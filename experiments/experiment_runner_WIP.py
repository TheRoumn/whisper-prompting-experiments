import argparse

from faster_whisper import WhisperModel, available_models
from dataset_loader import DatasetLoader, DatasetRecord, Dataset
from experiment_loader import ExperimentSettingsLoader
from experiment import Experiment, ExperimentFactory
from result_handling import ResultTxtSaver

import datetime

class ExperimentRunner:
    pass 

# TODO Encapsulate this into the ExperimentRunner class
def main(args: argparse.Namespace):
    import os.path

    model = WhisperModel(args.model, download_root=os.path.join(args.path_to_root, args.download_root))
    dataset_loader = DatasetLoader(args.dataset_path, args.path_to_root)

    # checking if the experiment JSON file has the correct extension
    experiment_json_file_path = str(args.experiment) if str(args.experiment).endswith('.experiments.json') else str(args.experiment) + '.experiments.json'
    experiment_json_file_path = os.path.join(args.path_to_root, experiment_json_file_path)
    os.path.exists(experiment_json_file_path)

    experiment_name = os.path.basename(experiment_json_file_path).split('.')[0]

    experiment_loader = ExperimentSettingsLoader(experiment_json_file_path)
    experiment_loader.load()
    experiment_settings_gen = experiment_loader.get_experiment_settings_gen()

    dataset = dataset_loader.load(args.dataset)
    factory = ExperimentFactory(args)
    result_handler = ResultTxtSaver(args.save, args.path_to_root, args.folder_naming_format, args.file_naming_format)

    for experiment_settings in experiment_settings_gen:
        saver_formatting_dict = {'model': args.model,
                                 'dataset': args.dataset,
                                 'date': datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
                                 "experiments": experiment_name } | experiment_settings
        experiment = factory.get_experiment(experiment_settings, result_handler)
        transcribe_settings = experiment_settings['parameters']['override_settings'] if 'override_settings' in experiment_settings['parameters'] else {}
        print(experiment)
        experiment.run(model, transcribe_settings, dataset, saver_formatting_dict)


# TODO Implement the ID selection
# TODO extra prompt addition
# TODO Implement the combine experiments

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Whisper prompt-engineering experiments')
    parser.add_argument('--dev',            action='store_true', default=False, help='Whether to run the experiment in development mode, default is False.')
    parser.add_argument('--path_to_root',   type=str, default='./', help='Path to the root directory of the project, default is ../.')
    
    group = parser.add_argument_group('Experiment Runner Arguments')
    group.add_argument('--experiment',      type=str, default='./experiments/whisper_prompt.experiments.json', help='Path to the Experiment JSON file you want to run.')
    group.add_argument('--id',              type=int,default=None, help='ID of the Experiment to run, if None, all experiments will be run.')
    group.add_argument('--prompt',          type=str, default='', help='Prompt to be used as aditional parameters with all of the experiment, default is empty string.')
    group.add_argument('--dataset_path',    type=str, default='./dataset/', help='Path to the directory holding the dataset, default is ./dataset/.')
    group.add_argument('--dataset',         type=str, default='test', choices=['test', 'generated'] , help='Which part of the dataset is to be used for the experiment, default is normal.')
    group.add_argument('--combine',         nargs="*",default=None, metavar='COMBINE_ID', help='Combine the experiments with the given name, default is None.')
    # parser.add_argument('--grid_search', action='store_true', default=False, help='Whether to run grid search or not for combining the experiments, default is False.')

    group = parser.add_argument_group('Model Arguments')
    group.add_argument('--model',           type=str, default='base.en', choices=available_models(), metavar="MODEL", help=('Model to be used for the experiment, default is base.en. Available models are: '+', '.join(available_models())))
    group.add_argument('--download_root',   type=str, default='./utils/whisper_models/', help='Root path to download the model, default is /utils/whisper_models/.')
    
    group = parser.add_argument_group('Result Handler Arguments')
    group.add_argument('--save',            type=str, default='./experiments/results/', help='Path to the directory where the results will be saved, default is ./experiments/results/.')
    group.add_argument('--folder_naming_format',   type=str, default='{experiments}_{dataset}_{model}', help='Naming format for the saved results, should follow python f string formating, Available variables are: model, dataset, experiment, id.')
    group.add_argument('--file_naming_format', type=str, default='experiment_{id}/{date}.txt', help='Naming format for the saved results, should follow python f string formating, Available variables are: model, dataset, experiment, id.')


    args = parser.parse_args([] if "__file__" not in globals() else None)

    main(args)

__all__ = ['ExperimentRunner']