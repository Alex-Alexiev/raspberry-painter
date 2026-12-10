# Pi configuration (saved 2026-12-10 before reflashing)

Raspberry Pi 4, Raspberry Pi OS based on Debian 13 (trixie), 64-bit; Adafruit RGB Matrix HAT/Bonnet with a 64×64 panel.

| File | What | How to restore |
|---|---|---|
| `display_settings.json` | the tuned display-server settings (panel brightness 86, contrast 0.81, saturation 1.73, gamma 0.9, hue −2, warmth −0.29, mirror on, 55 fps limit) | `cp pi/config/display_settings.json pi/display/display_settings.json` before starting the server |
| `cmdline.txt` | `/boot/firmware/cmdline.txt`; the only change is `isolcpus=3` at the end (core 3 runs only the LED refresh) | append ` isolcpus=3` to the new card's single line. Don't copy the file: `root=PARTUUID=…` is specific to the old card |
| `config.txt` | `/boot/firmware/config.txt`; the change is `dtparam=audio=off` (on-board audio shares the panel's PWM hardware) | set `dtparam=audio=off` in the new file |
| `ledenv_requirements.txt` | `pip freeze` of `~/ledenv` (onnxruntime, numpy, pillow, rgbmatrix, …) | `pi/setup_pi.sh` installs the same packages; pin with this file if a newer version misbehaves |

Reflash checklist: in Raspberry Pi Imager set hostname `tinymlpi`, your user, SSH on, and the Wi-Fi network (the
hotspot) so the Pi is reachable headless; then `git clone` this repository, `bash raspberry-painter/pi/setup_pi.sh`,
apply the two boot changes above, reboot, and `./run_pipeline.sh display --pi <user>@<pi-host>` from your laptop.
Wi-Fi passwords are deliberately not stored here.

After the 2026-12-10 reflash (user `tinyml`) two more steps were needed:
- passwordless sudo, so the display server can be started over SSH:
  `echo "tinyml ALL=(ALL) NOPASSWD: ALL" | sudo tee /etc/sudoers.d/010_tinyml-nopasswd && sudo chmod 440 /etc/sudoers.d/010_tinyml-nopasswd`
- always reconnect to the hotspot (top priority, retry forever, no Wi-Fi power saving, which dropped SSH sessions):
  `sudo nmcli connection modify "nattang-phone" connection.autoconnect yes connection.autoconnect-priority 100 connection.autoconnect-retries 0 802-11-wireless.powersave 2`
