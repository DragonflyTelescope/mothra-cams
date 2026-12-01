# Pi image server (arm64 / Raspberry Pi OS Bookworm).
# Build ON the build Pi (native arm64), from the repo root:
#   scripts/build_pi_image.sh
FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ZWO SDK (armv8 build). Copy lib/armv8/libASICamera2.so* from the SDK
# tarball into vendor/zwo/armv8/ before building.
COPY vendor/zwo/armv8/libASICamera2.so* /usr/local/lib/
RUN ldconfig

WORKDIR /app
COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir ".[pi]"

ENV PYTHONUNBUFFERED=1 \
    ZWO_SDK_PATH=/usr/local/lib/libASICamera2.so \
    PI_API_PORT=5010

EXPOSE 5010
CMD ["python", "-m", "mothracams.pi.server"]
