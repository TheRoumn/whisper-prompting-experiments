
# TODO to load experiment parameters and other information from the experiment JSON file. 
# use namedtuples with default values for the parameters + JSON object as a dict and ** or * to open him out.
from abc import ABC, abstractmethod
from copy import deepcopy

from typing import List, Dict, Any

import argparse

from dataset_loader import Dataset

from faster_whisper import WhisperModel

from dataclasses import dataclass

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

    # TODO Change this back from deepcopy to normal use if you deep copy the settings in the experiment.run() method
    def update_settings(self, settings : dict):
        settings_copy = deepcopy(settings)
        settings_copy['inital_prompt'] += " " + self.prompt
        return settings_copy
    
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
        settings_copy = deepcopy(settings)
        if self.to_front:
            settings_copy['inital_prompt'] = " ".join(self._buffer) + " " + settings_copy['inital_prompt']
        else:
            settings_copy['inital_prompt'] += " " + " ".join(self._buffer)
        return settings_copy

    def update_self(self, **kwargs):
        if 'transcript' in kwargs:
            if type(kwargs['transcript']) == list:
                self._update_buffer(" ".join([segment.text for segment in kwargs['transcript']]))
            elif type(kwargs['transcript']) == str:
                self._update_buffer(kwargs['transcript'])
            # else do nothing
                
# dictionary to map the settings updater to the settings key from the JSON file
SETTINGSUPDATERS = {
    'prompt' : PromptSettingsUpdater,
    'context' : ContextSettingsUpdater,
}

UPDATERS = ['SettingsUpdater', 'PromptSettingsUpdater', 'ContextSettingsUpdater']

### Settings section
class SettingsFactory:
    pass

SETTINGS = ['SettingsFactory']

### Experiment section
class ExperimentFactory:

    @staticmethod
    def get_experiment():
        raise NotImplementedError
    
FACTORIES = ['ExperimentFactory']


class Experiment:
    def __init__(self, JSONExperimentDict: dict[str, Any], updaters : list [SettingsUpdater]) -> None:
        self.id = JSONExperimentDict.get('id')
        self.name = JSONExperimentDict.get('name')
        self.description = JSONExperimentDict.get('description')
        self.reason = JSONExperimentDict.get('reason')
        self.updaters = updaters

    def check(self):
        pass


    def _update_settings(self, settings : dict[str, Any]):
        for updater in self.updaters:
            settings = updater.update_settings(settings)
        return settings
    

    def _update_updaters(self, **kwargs):
        for updater in self.updaters:
            updater.update_self(**kwargs)


    def run(self, model : WhisperModel, experiment_settings: dict[str, Any], transcribe_settings : dict[str, Any], dataset : Dataset, resultHandler):
        settings_copy = deepcopy(experiment_settings)

        # Iterate over the whole dataset
        datasetIterator = iter(dataset)
        for data in datasetIterator:
            # update the settings
            settings_copy = self._update_settings(settings_copy)
            
            # Run the model
            trancript_output, _ = model.transcribe(data.file_path, **settings_copy | transcribe_settings)

            # update updaters with all the needed information
            # use kwargs to pass the needed information
            self._update_updaters(
                transcript=trancript_output
            )

            # handle the result

EXPERIMENTS = ['Experiment']

__all__ = EXPERIMENTS + FACTORIES + UPDATERS + SETTINGS