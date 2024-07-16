# %% [markdown]
# # Experiment Base run
# 
# This Jupyter Notebook is a base run, a run without any additional parameters, of the selected dataset. This allows us to compare the performance of the base run with the performance of other experiment runs.

# %%
# imports

import dataset_loader as dl

import faster_whisper as fw

import logging
import jiwer
import json
import datetime
import utils

# %%
# default values
in_dev = False
just_test = False

# %%
# experiment values
experiment_name = 'Experiment_base_run'


# %%
# Automatic settings generation
path_to_root = '../' #if in_dev else './'

logger = utils.setupLogging(logging.DEBUG, logging.DEBUG, experiment_name, path_to_root)

just_test = False

model_size = 'base.en' if just_test else 'large-v3'

download_root =  path_to_root + './.cache/whisper_models/'

dataset_part = 'test' if just_test else 'tts_conala_dataset'

experiment_name_info = {
    'model_size': model_size,
    'dataset_part': dataset_part
}

# %%
# dataset loading
loader = dl.DatasetLoader('./dataset/', path_to_root=path_to_root)
dataset = loader.load(dataset_part)

# component preparation
model = fw.WhisperModel(model_size_or_path=model_size,
                        device='cuda',
                        download_root=download_root)
print('Model loaded')


# %%
# experiment - base run
normalizer = utils.TextNormalizer()
from os.path import basename

logger.info('Starting the experiment')
results = []
for data in dataset:
    file_path = data.file_path
    expected = data.transcript

    logger.info(f'Processing      {basename(data.file_path)}')
    

    transcript, _ = model.transcribe(file_path)
    output = " ".join([segment.text for segment in transcript])
    logger.debug(f'Unfiltered      Expected: {expected}')
    logger.debug(f'Unfiltered      Output:   {output}')


    # tokenization and detokenization
    formated_output = normalizer(output)
    formated_expected = normalizer(expected)
    
    # composing the results text
    logger.debug(f'Used/normalized Expected: {formated_expected}')
    logger.debug(f'Used/normalized Output:   {formated_output}')
    result_text = {"expected": formated_expected,
                   "predicted": formated_output}

    # composing the results values
    formated_wer_value = jiwer.wer(formated_expected, formated_output)
    wer_value = jiwer.wer(expected, output)

    logger.debug(f'Unfiltered      WER: {wer_value:4.4f}')
    logger.debug(f'Used/normalized WER: {formated_wer_value:4.4f}')
    result_values = {"wer" : wer_value}

    results.append(result_text | result_values)

logger.info('Experiment finished')

corpus_wer = jiwer.wer([result["expected"] for result in results], [result["predicted"] for result in results])
logger.info(f'WER aggregated: {corpus_wer}')

# %%
# Results saving
json_dict = experiment_name_info | {"results": results, "corpus_wer": corpus_wer}

with open(f'./results/{experiment_name}_results.json', 'w') as f:
    logger.info('Saving the results')
    json.dump(json_dict, f, indent=4)

# %%
# anti import measure
__all__ = []
assert __name__ == '__main__', f'Module {experiment_name} is not intended to be imported'


