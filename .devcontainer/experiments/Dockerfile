# FROM linuxserver/faster-whisper:gpu
FROM linuxserver/faster-whisper@sha256:6348dd5d07533109e3046901b1af48e50462c000bc468e8252bd318fd9a52a66

# workarounds to use the faster-whisper with GPU
RUN pip install --upgrade pip
RUN pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121

# The following line sets the LD_LIBRARY_PATH to the correct paths for the libraries, The set value is the same as the in the commented line below
ENV LD_LIBRARY_PATH=/lsiopy/lib/python3.10/site-packages/nvidia/cublas/lib:/lsiopy/lib/python3.10/site-packages/nvidia/cudnn/lib:/lsiopy/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
# ENV export LD_LIBRARY_PATH=`python3 -c 'import os; import nvidia.cublas.lib; import nvidia.cudnn.lib; import torch; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(nvidia.cudnn.lib.__file__) + ":" + os.path.dirname(torch.__file__) +"/lib")'`:$LD_LIBRARY_PATH