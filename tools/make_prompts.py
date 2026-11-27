"""Rebuild the two offline Turkish prompts with espeakng-loader 0.2.4."""
import ctypes as c
import os
from pathlib import Path
import sys
import wave

from espeakng_loader import get_data_path, get_library_path


def render(destination):
    destination.mkdir(parents=True, exist_ok=True)
    lib = c.CDLL(get_library_path())
    rate = lib.espeak_Initialize(2, 0, os.fsencode(Path(get_data_path()).parent), 0)
    if rate <= 0 or lib.espeak_SetVoiceByName(b"tr") != 0:
        raise RuntimeError("The Turkish eSpeak NG voice is unavailable.")
    frames = []

    @c.CFUNCTYPE(c.c_int, c.POINTER(c.c_short), c.c_int, c.c_void_p)
    def receive(samples, length, _):
        if samples and length:
            frames.append(c.string_at(samples, length * 2))
        return 0

    lib.espeak_SetSynthCallback(receive)
    lib.espeak_SetParameter(1, 150, 0)
    prompts = {
        "greeting": "Merhaba, sizi dinliyorum. Hazır olduğunuzda araya girebilirsiniz. Konuşmaya başladığınızda duracağım. Gerekirse söylediğiniz sayıyı bir kez daha soracağım.",
        "confirm": "Sayıyı tekrar söyleyebilir misiniz?",
    }
    for name, phrase in prompts.items():
        frames.clear()
        raw = phrase.encode("utf-8")
        status = lib.espeak_Synth(raw, len(raw) + 1, 0, 1, 0, 1, None, None)
        lib.espeak_Synchronize()
        if status != 0 or not frames:
            raise RuntimeError(f"No audio generated for {name}.")
        with wave.open(str(destination / (name + ".wav")), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            stream.writeframes(b"".join(frames))
    lib.espeak_Terminate()


if __name__ == "__main__":
    render(Path(sys.argv[1]))
