# Changelog

## 2.5.1

- Fix installing from the sdist on non-Linux platforms (#23)
  - The sdist only contained the Linux `libtensorflowlite_c.so`, so a wheel
    built from it on macOS failed with `not a mach-o file`
  - The sdist now ships the library for every platform and the build copies
    the one for the host
- Tag the macOS wheel `macosx_14_0_arm64` instead of `macosx_15_0_arm64` so
  macOS 14 installs the wheel instead of the sdist

## 2.5.0

- Update `okay_nabu` model to the `okay_nabu_20241226.3` release
  - This is the model used by Home Assistant Voice PE
  - Adds `nl`, `fr`, `de`, `it`, `es`, and `sv` to the trained languages
  - `probability_cutoff` lowered from 0.97 to 0.85
- Remove a stray debug `print` that wrote the parsed config to stdout on
  every `from_config` call, corrupting the CLI's stdout stream
- Fix `trained_languages` always being empty
  - It was read from the `micro` section instead of the top level of the config
- Fix output tensor buffer being allocated with a byte count instead of an
  element count
- Remove an unused audio buffer from `MicroWakeWord`

## 2.4.1

- Fix 32-bit ARM wheel workflow
  - The `armv7l` wheel is `manylinux_2_35` and requires glibc >= 2.35
    (Debian 12 / Ubuntu 22.04 or newer); older systems such as Raspberry Pi
    OS Bullseye are not supported by the prebuilt TFLite library.

## 2.4.0

- Add support for 32-bit ARM (`armv7l` / `armhf`)
- Fix `int8` conversion

## 2.3.0

- Add `process_streaming_prob` to get wake word probability

## 2.2.1

- Add a flag for debug logging of wake word probabilities

## 2.2.0

- Detect model stride from input tensor (fix notebook trained models)

## 2.1.0

- Free resources in `__del__`
- Add py.typed

## 2.0.0

- Use embedded TFLite library with ctypes
- Separate out feature processing
- Remove `process_clip`
- Include Alexa model
- Transition to pyproject.toml

## 1.0.0

- Initial release
