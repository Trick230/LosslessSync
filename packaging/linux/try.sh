#!/bin/sh
# usage (root, in a fresh distro container, from the repo root): try.sh native|appimage
# Installs dist/'s package for this distro with its own tool (or only what a desktop has, for the
# AppImage), then runs smoke.sh on sample/ as a normal user.
set -eu
MODE=$1
if command -v apt-get > /dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  if [ "$MODE" = native ]; then set -- ./dist/*.deb
  else set -- libxcb1 libdbus-1-3 libegl1 libwayland-client0; fi
  apt-get install -qy "$@" xvfb xauth xdotool imagemagick libvulkan1 mesa-vulkan-drivers fonts-dejavu-core util-linux \
    vulkan-tools x11-utils
elif command -v dnf > /dev/null; then
  if [ "$MODE" = native ]; then set -- ./dist/*.rpm
  else set -- libxcb dbus-libs libglvnd-egl libwayland-client; fi
  dnf install -y --nogpgcheck "$@" xorg-x11-server-Xvfb xdotool ImageMagick vulkan-loader mesa-vulkan-drivers \
    dejavu-sans-fonts util-linux shadow-utils findutils
elif command -v zypper > /dev/null; then
  zypper --non-interactive --no-gpg-checks install --allow-unsigned-rpm ./dist/*.rpm xorg-x11-server-Xvfb xdotool \
    ImageMagick libvulkan1 libvulkan_lvp dejavu-fonts util-linux shadow findutils
else
  pacman -Syu --noconfirm
  if [ "$MODE" = native ]; then pacman -U --noconfirm ./dist/*.pkg.tar.zst
  else pacman -S --noconfirm --needed libxcb dbus libglvnd wayland; fi
  pacman -S --noconfirm --needed xorg-server-xvfb xdotool imagemagick vulkan-icd-loader vulkan-swrast ttf-dejavu
fi
if [ "$MODE" = appimage ]; then
  app=$(echo "$PWD"/dist/*.AppImage)
  chmod +x "$app"
  export APPIMAGE_EXTRACT_AND_RUN=1
  CMD=$app
else
  CMD=losslesssync
fi
useradd -m smoke
mkdir -p shot /tmp/.X11-unix
chmod 1777 /tmp/.X11-unix   # Xvfb's socket, for a user that is not root
chmod 777 shot
setpriv --reuid="$(id -u smoke)" --regid="$(id -g smoke)" --clear-groups \
  env HOME=/home/smoke SHOTS="$PWD/shot" sh "$PWD/packaging/linux/smoke.sh" "$CMD" "$PWD/sample"
