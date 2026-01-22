"""Generate test audio for tool calling experiments."""

import os
from pathlib import Path

# pocket-tts uses kokoro models
from pocket_tts import Synthesizer

def main():
    output_dir = Path(__file__).parent
    output_dir.mkdir(exist_ok=True)

    # Initialize synthesizer (will download model on first run)
    print("Initializing TTS...")
    synth = Synthesizer()

    # Test phrases that should trigger tool calls
    test_phrases = [
        ("weather_query.wav", "What's the weather like in Tokyo right now?"),
        ("search_query.wav", "Can you search for the latest news about artificial intelligence?"),
        ("time_query.wav", "What time is it in London?"),
        ("no_tool_query.wav", "Tell me a joke about programming."),
    ]

    for filename, text in test_phrases:
        output_path = output_dir / filename
        print(f"Generating: {filename}")
        print(f"  Text: {text}")

        # Generate audio
        audio = synth.synthesize(text)

        # Save to file (pocket-tts returns numpy array at 24kHz)
        import scipy.io.wavfile as wav
        wav.write(str(output_path), 24000, audio)

        print(f"  Saved to: {output_path}")

    print("\nDone! Test audio files generated.")

if __name__ == "__main__":
    main()
