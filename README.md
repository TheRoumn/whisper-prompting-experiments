# Whisper Prompting Experiments

This repository serves as base for experimenting with OpenAI's Whisper using its prompt argument. This repository was created as part of The Voice Coder bachelor thesis at MFF at Charles University in Prague. Here we introduce several experiments exploring possibile improvements of Whisper's WER metric on *code dictation* task measured on dataset derived from CoNaLa dataset used to benchmark correctness of *code generation* tasks from natural language.

## Requirements

In these experiments we use:
- `Python 3.10` programming language
- `faster-whisper` implementation of OpenAI's Whisper
- `Docker` to create reproducible environment for the experiments
- `Visual Studio Code` for starting and accessing these reproducile interactive Docker environment

The used python packages during the dataset creation and experiment evaluation are specified in `dataset_requirements.txt` and `experiments_requirements.txt`.
The `experiments_requirements` also have a `wo_version` (without version) instance to create functioning environment, since some packages are already supplied in that used image.

## Dev Containers

A we already stated in [previous section](#requirements), we use Docker to keep reproducible environments for running the test accross different devices. To access these environments interactively, we utilize the Visual Studio Code's[DevConainer](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers) extension for this, so you will need to have that installed, if you want to access them.

## Dataset

For the experiments we use dataset derived form the [CoNaLa](https://huggingface.co/datasets/neulab/conala) Dataset using [Speech5](https://huggingface.co/microsoft/speecht5_tts) TTS model. This creates pairs of *audio* and their *expected transcriptions*. We then attempt to transcribe this audio using the Whisper and calulate Word Error Rate (WER). This metric is compared to a WER of transcription where no prompt was used to determine whether the experiment improves the performance of the ASR model or not.

## Experiments

These experiments are kept in the `experiments` directory.
There are always 2 files describing the same experiment, since we were not able to utilize the Nvidia GPU inside the Jupyter notebook. Therefore we had to convert those notebooks to classic python scripts to utilize the said GPU.
- `.py` is used as final run of the experiment to take the advantage of GPU accelerated model inference.
- `.ipynb` was use during the earky stages of experiement development to quickly test changes done to the experiment.

At this moment there are 4 experiments.
- `Experiment-base_run` specifies calculation of WER using empty prompt argument of the Whisper model.
- `Experiment-1` - attempts to format incorrectly transcribed words due to phonecic similarity. There is also second version `-v2` that tries to iterate on the idea without loosing the original results.
- `Experiment-2` - attempts to improve the form of the transcribed code since programming languages follow strict syntax rules.
- `Experiment-3` - attempts to determine how far the Whisper model can improve if an ideal template is supplied through the prompt argument.

## File Structure

There are 2 main directories:
- `dataset` containing the derived dataset and the scripts used to achieve it.
- `experiments` containing the scripts, logs and results of the experiments.

There are also 2 supporting folders:
- `.devcontainer` containing the settings for creating the environments mentioned in previous two chapers.
- `.vscode` containing VSCode's configuration files.

> Note: `.cache` directory will appear containing the cached NN models and datasets.

## Project status
This repository sevred as base for experiments for improving the OpenAI's Whisper on the task of *code dication*, because the said ASR model was used in the Voice Coder as work for bachelor thesis. So any further development of this project has stopped for the time being. If somebody from the Charles University in Prague wanted to continue in, reuse or extend any part of this project they are welcome to.

## Contributing
Any contributions are welcomed.

## Authors and acknowledgment
This repository was last maintained by Roman Kaňa as student and Mgr. Peter Polák as superviser. I would like to thank Mr. Polák for his insights while we were developing these experiments.

## License
Currently unlicensed.

