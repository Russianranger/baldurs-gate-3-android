# Standalone build environment for Baldur's Gate 3 Android (Dual-Mode: Clean-Room Lazy JIT & Self-Build AOT).
#   ./build.sh --lazy
#   ./build.sh "/path/to/Baldurs Gate 3"
FROM debian:bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
      clang lld cmake ninja-build make git curl ca-certificates unzip xz-utils file binutils \
      python3 pkg-config g++ openjdk-17-jdk-headless \
 && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable \
 && /opt/cargo/bin/rustup target add aarch64-linux-android \
 && chmod -R a+rwX /opt/rustup /opt/cargo

ENV ANDROID_SDK=/sdk ANDROID_HOME=/sdk
RUN mkdir -p /sdk/cmdline-tools && cd /tmp \
 && curl -sSL -o clt.zip https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip \
 && unzip -q clt.zip && mv cmdline-tools /sdk/cmdline-tools/latest && rm clt.zip \
 && yes | /sdk/cmdline-tools/latest/bin/sdkmanager --licenses >/dev/null \
 && /sdk/cmdline-tools/latest/bin/sdkmanager "platforms;android-35" "build-tools;35.0.0" \
      "ndk;27.3.13750724" "cmake;3.31.6" "platform-tools" >/dev/null \
 && chmod -R a+rwX /sdk

ENV PATH=/opt/cargo/bin:/sdk/platform-tools:$PATH
WORKDIR /w
