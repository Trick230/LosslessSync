# LosslessSync in a container, for any machine or cloud that runs one:
#
#   docker build -t losslesssync .
#   docker run --rm -v "$PWD:/data" losslesssync sync --ref ref.mkv --src dub.ts -o out.flac
#
# With the voice separation on an NVIDIA GPU (several GB more), and run with --gpus all:
#
#   docker build -t losslesssync:gpu --build-arg STEMS=1 .
#
# TORCH is the torch build: cu126 runs on every NVIDIA GPU up to the RTX 40 series, cu130 on
# the RTX 20 series and later (driver 580+), cpu without a GPU.
FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
ARG STEMS=""
ARG TORCH=cu126
RUN if [ -n "$STEMS" ]; then LLS_TORCH=$TORCH ./lls setup --stems; else ./lls setup; fi \
    && ./lls rclone version && rm -rf .lls/*/cache/downloads .lls/*/cache/uv
WORKDIR /data
ENTRYPOINT ["/app/lls"]
CMD ["help"]
