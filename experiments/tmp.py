# %% [markdown]
# # Experiment 1

# %%
# imports
import dataset_loader as dl
import experiments.experiment as experiment

import faster_whisper as fw

from jiwer import wer

import logging

# %%
# options
in_dev = True
just_test = True # TODO change to False to run the experiment on the whole TTS generated dataset
just_test = just_test or in_dev # 
dataset_part = 'test' if just_test else 'generated'

log_level = logging.DEBUG if in_dev else (logging.INFO if just_test else logging.ERROR)

logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)
logger.setLevel(log_level)

model_size = 'base.en' if just_test else 'medium.en'

path_to_root = '../' if in_dev else './'
download_root =  path_to_root + '/utils/whisper_models/'

prompt = None

# %%
# dataset loading
loader = dl.DatasetLoader('/dataset/', path_to_root)
dataset = loader.load(dataset_part)

dataset_audio_files = dataset.get_filenames()

# %%
# component preparation
model = fw.WhisperModel(model_size_or_path=model_size,
                        download_root=download_root)



# %%
# experiment

for audio_file in dataset_audio_files:
    record = dataset.get_record(audio_file)
    file_path = record.file_path
    expected = record.transcript

    logger.info(f'Processing {audio_file}')

    transcript, _ = model.transcribe('../' + file_path,
                                     language='en',
                                     initial_prompt=prompt)
    output = " ".join([segment.text for segment in transcript])
    logger.info(f'Output: {output}')
    logger.info(f'Expected: {expected}')
    logger.info(f'WER: {wer(expected, output)}')




# %%


# %%
# ploting results


