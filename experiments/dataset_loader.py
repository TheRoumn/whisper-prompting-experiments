

# If files get too large, consider useing the ijson library to load the json files iteratively.
# https://github.com/ICRAR/ijson
import json
from os.path import join
from collections import namedtuple
from utils import getLogger

# Record holding all the needed information about a dataset track.
DatasetRecord = namedtuple('DatasetRecord', ['file_path', 'sample_rate', 'datatype', 'transcript'])

# tuple holding all the needed information about a dataset loaded dataset.
DatasetInfo = namedtuple('DatasetInfo', ['name', 'location', 'format', 'sampleRate', 'sampleType', 'length'])

class DatasetIterator:
    def __init__(self, dataset):
        self.dataset : list = dataset
        self.index = 0

    def __iter__(self) -> 'DatasetIterator':
        return self

    def __next__(self) -> DatasetRecord:
        if self.index >= len(self.dataset):
            raise StopIteration
        else:
            self.index += 1
            return self.dataset[self.index - 1]

class Dataset:
    def __init__(self, dataset_info, path_to_root = '../'):
        self.dataset_info = dataset_info
        self.path_to_root = path_to_root
        self.loaded_records = None

        self.__load_records()

    def __load_records(self):
        self.loaded_records = { item['name'] : DatasetRecord(join(self.path_to_root, self.dataset_info['location'], item['name']), self.dataset_info['sampleRate'], self.dataset_info['sampleType'], item['expectedOutput']) for item in self.dataset_info['files']}

    def __iter__(self):
        return DatasetIterator(list(self.loaded_records.values()))
    
    def __len__(self):
        return len(self.loaded_records)

    def get_filenames(self):
        return [item['name'] for item in self.dataset_info['files']]

    def get_info(self):
        return self.dataset_info

    def get_record(self, filename : str):
        return self.loaded_records[filename]

class DatasetLoader:
    def __init__(self, dataset_path, path_to_root = '../'):
        self.dataset_path = dataset_path
        self.path_to_root = path_to_root
        self.logger = getLogger()

    def load(self, part : str = 'generated'):
        """Load the dataset info file from the given path and returns the Dataset."""

        file_path = join(self.path_to_root, self.dataset_path, part, 'info.json')
        self.logger.debug('Loading dataset info from: ' + file_path)
        info_file = open(file_path)
        dataset_info = json.load(info_file)
        info_file.close()
        return Dataset(dataset_info, self.path_to_root)

__all__ = ['DatasetLoader', 'Dataset', 'DatasetRecord']