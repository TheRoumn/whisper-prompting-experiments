

import json
from collections import namedtuple

# Record holding all the needed information about a dataset track.
DatasetRecord = namedtuple('DatasetRecord', ['file_path', 'sample_rate', 'datatype', 'transcript'])

class Dataset:
    def __init__(self, dataset_info):
        self.dataset_info = dataset_info
        self.loaded_records = None

        self.__load_records()

    def __load_records(self):
        self.loaded_records = { item['name'] : DatasetRecord(self.dataset_info['location'] + item['name'], self.dataset_info['sampleRate'], self.dataset_info['sampleType'], item['expectedOutput']) for item in self.dataset_info['files']}

    def get_filenames(self):
        return [item['name'] for item in self.dataset_info['files']]

    def get_info(self):
        return self.dataset_info

    def get_record(self, filename : str):
        return self.loaded_records[filename]

class DatasetLoader:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path

    def load(self, part : str = 'generated'):
        """Load the dataset info file from the given path and returns the Dataset."""

        info_file = open(self.dataset_path + part + '/info.json')
        dataset_info = json.load(info_file)
        info_file.close()
        return Dataset(dataset_info)

__all__ = ['DatasetLoader', 'Dataset', 'DatasetRecord']