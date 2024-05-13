
from abc import ABC, abstractmethod
from copy import deepcopy

from typing import  Any

import argparse

from dataset_loader import Dataset

from faster_whisper import WhisperModel

from dataclasses import dataclass

from result_handling import ResultHandler, ResultPrinter

### Settings Updater section
class SettingsUpdater(ABC):

    @abstractmethod
    def update_settings(self, settings):
        pass
    
    @abstractmethod
    def update_self(self, **kwargs):
        pass

class PromptSettingsUpdater(SettingsUpdater):
    def __init__(self, prompt : str) -> None:
        self.prompt = prompt

    # HACK Change this back from deepcopy to normal use if you deep copy the settings in the experiment.run() method
    def update_settings(self, settings : dict):
        # settings_copy = deepcopy(settings)
        current_prompt = check_var if (check_var := settings.get('initial_prompt')) is not None else ""
        settings['initial_prompt'] = current_prompt + " " + self.prompt
        return settings
    
    def update_self(self, **kwargs):
        # no update needed we want to keep everything the same
        return

class ContextSettingsUpdater(SettingsUpdater):
    def __init__(self, keep_last : int, to_front : bool) -> None:
        self.keep_last = keep_last
        self.to_front = to_front
        self._buffer = []

    def _update_buffer(self, last_transcript : str):
        self._buffer.append(last_transcript)
        if len(self._buffer) > self.keep_last:
            self._buffer.pop(0)

    def update_settings(self, settings : dict):
        # settings_copy = deepcopy(settings)
        current_prompt = check_var if (check_var := settings.get('initial_prompt')) is not None else ""
        if self.to_front:
            settings['initial_prompt'] = " ".join(self._buffer) + " " + current_prompt
        else:
            settings['initial_prompt'] = current_prompt + " " + " ".join(self._buffer)
        return settings

    def update_self(self, **kwargs):
        if 'transcript' in kwargs:
            if type(kwargs['transcript']) == list:
                self._update_buffer(" ".join([segment.text for segment in kwargs['transcript']]))
            elif type(kwargs['transcript']) == str:
                self._update_buffer(kwargs['transcript'])
            # else do nothing

# [ ] add Updater to combine multiple prompt updaters

# ! In case of creating a new updater, add it to the SETTINGSUPDATERS dictionary
# ! Also make a new property in the experiments_schema.json file that matches the "[key]_settings" format
# ! and has the needed parameters for the new updater as required by the __init__ method of the new updater
# ! the ones with a default value can be optional in the JSON file
# dictionary to map the settings updater to the settings key from the JSON file
SETTINGSUPDATERS = {
    'prompt' : PromptSettingsUpdater,
    'context' : ContextSettingsUpdater,
}

UPDATERS = ['SettingsUpdater',
            'PromptSettingsUpdater',
            'ContextSettingsUpdater']

# THINK Move this to the experiment_loader.py file ?
### Settings section
# Settings composed of the experiment parameters
@dataclass
class ExperimentSettings:
    pass

# Other settings for the WhisperModel that are not used in any experiment
class TranscribeSettings:
    pass

SETTINGS = ['ExperimentSettings',
            'TranscribeSettings']

### Experiment section
class ExperimentFactory:
    def __init__(self, args: argparse.Namespace) -> None:
        # Initialize the settings for updater creation from args
        # self.result_handler: ResultHandler = result_handler
        pass
    
    # SHould get the parameters dict from the JSON file
    def get_experiment(self, JSONExperimentDict: dict[str, Any], result_handler = None) -> 'Experiment':
        # prepare the updaters
        parameters = JSONExperimentDict['parameters']
        updaters = [ SETTINGSUPDATERS[updaterKey](**parameters[updaterKey + "_settings"]) for updaterKey in parameters["settingsUpdaters"]]
        result_handler = result_handler or ResultPrinter()

        return Experiment(JSONExperimentDict, updaters, result_handler)

    

# THINK Should I add result handler as a parameter to the run method or should I add it as a parameter to the contructor
# - constructor might be better so I dont have to keep all the result handlers outside
# - but it depends on how i implement the result handler itself 
# - depends on if I want to aproach it as a One for all or One for each experiment
# - one for each experiment might be better for later parallelization?
class Experiment:
    def __init__(self, JSONExperimentDict: dict[str, Any], updaters : list[SettingsUpdater] = None, result_handler: ResultHandler = None) -> None:
        self.id = JSONExperimentDict.get('id')
        self.name = JSONExperimentDict.get('name')
        self.description = JSONExperimentDict.get('description')
        self.reason = JSONExperimentDict.get('reason')
        self._experiment_parameters = JSONExperimentDict['parameters']

        self.updaters : 'list[SettingsUpdater]' = updaters or []
        self.result_handler : ResultHandler = result_handler or ResultPrinter()

    def __repr__(self) -> str:
        return f"""Experiment: {self.name} 
    - {self.id}
    - {self.description}
    - {self.reason}
    - {len(self.updaters)} updaters
    - {type(self.result_handler)} result handler"""

    # update the settings using the updaters
    def _update_settings(self, settings : dict[str, Any]):
        for updater in self.updaters:
            settings = updater.update_settings(settings)
        return settings
    
    # update the updaters
    def _update_updaters(self, **kwargs):
        for updater in self.updaters:
            updater.update_self(**kwargs)

# TODO Change the args after the dataset as kwargs
    def run(self, model : WhisperModel, transcribe_settings : dict[str, Any], dataset : Dataset, experiment_settings : dict[str, Any]):
        settings_copy = deepcopy(transcribe_settings)

        # Iterate over the whole dataset
        datasetIterator = iter(dataset)
        for data in datasetIterator:
            # update the settings
            settings_copy = self._update_settings(settings_copy)
            
            # Run the model
            model_output, _ = model.transcribe(data.file_path, **settings_copy)

            # update updaters with all the needed information
            # use kwargs to pass the needed information
            text = " ".join([segment.text for segment in model_output])
            
            self._update_updaters(
                transcript=text
            )

            if self.result_handler is not None:
                self.result_handler.handle_result(text,
                                                  transcript=data.transcript,
                                                  experiment_settings=experiment_settings)

EXPERIMENTS = ['Experiment',
               'ExperimentFactory']

__all__ = EXPERIMENTS + UPDATERS + SETTINGS