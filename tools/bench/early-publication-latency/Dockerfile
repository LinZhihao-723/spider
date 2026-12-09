# Thin runtime images around host-built release binaries (the repo's tools/docker/Dockerfile
# compiles inside Docker, which is too heavy for this host). Same runtime base and binary paths.
ARG UBUNTU_VERSION_CODENAME=jammy

FROM ubuntu:${UBUNTU_VERSION_CODENAME} AS runtime-base
RUN useradd --create-home spider-user
USER spider-user

FROM runtime-base AS storage
COPY --link bin/spider-storage /usr/local/bin/

FROM runtime-base AS scheduler
COPY --link bin/spider-scheduler /usr/local/bin/

FROM runtime-base AS worker
COPY --link bin/spider-execution-manager /usr/local/bin/
COPY --link bin/spider-task-executor /usr/local/bin/
