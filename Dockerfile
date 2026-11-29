# Build from the repository root (the MANO archive must be placed in mano_data/ first):
#   docker build -t wilor .
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYOPENGL_PLATFORM=egl

RUN apt-get update -y && \
    apt-get install -y --no-install-recommends \
        python3 python3-pip git wget unzip ffmpeg \
        libglib2.0-0 libgl1 libegl1 libgles2 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /repo/wilor

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118 && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

RUN wget -q https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt -P ./pretrained_models/ && \
    wget -q https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt -P ./pretrained_models/ && \
    python3 -m pytorch_lightning.utilities.upgrade_checkpoint pretrained_models/wilor_final.ckpt

# MANO (download mano_v1_2.zip from https://mano.is.tue.mpg.de and put it in mano_data/)
RUN cd mano_data && unzip -q mano_v1_2.zip && mv mano_v1_2/models/* . && rm -rf mano_v1_2 mano_v1_2.zip

CMD ["/bin/bash"]
