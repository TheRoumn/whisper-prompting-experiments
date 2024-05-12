import json

# [ ] to load experiment parameters and other information from the experiment JSON file. 
# use namedtuples with default values for the parameters + JSON object as a dict and ** or * to open him out.

class ExperimentSettingsLoader:
    def __init__(self, experiment_json_file_path):
        self.experiment_json_file_path = experiment_json_file_path # path to the .experiment.json file
        self._loaded_json = None # list of dictionaries holding the experiment parameters

    def load(self):
        with open(self.experiment_json_file_path) as f:
            self._loaded_json = json.load(f)
            assert isinstance(self._loaded_json, list), "The loaded JSON file is not a list of experiments."

    def get_experiment_settings_list(self):
        return [item for item in self._loaded_json]
    
    def get_experiment_settings_gen(self):
        return (item for item in self._loaded_json)
    
    
__all__ = ['ExperimentLoader']