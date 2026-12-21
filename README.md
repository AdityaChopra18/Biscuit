# Biscuit

A small voice assistant that runs on your own laptop. Say the wake word, ask
something, and Biscuit answers out loud. The speech recognition, the language
model and the voice all run locally, and nothing is sent anywhere except the
optional web search.

## What it does

- Wake word, then listens until you stop talking
- Speech to text with faster-whisper (English, with basic Hindi detection)
- A small local LLM through Ollama (built with Qwen 4B)
- Text to speech with Piper
- Tools: time, days until a date, calculator, timers, open apps, notes, web search
- Memory: "remember that ..." and "forget ..." (saved in a local file)

## Safety design

- Tools are narrow and whitelisted. There is no shell access, no file editing,
  and apps can only be opened from a fixed list.
- Anything that changes something (timers, notes, apps, memory) needs a spoken yes.
- Tools are blocked unless your words actually relate to them.
- Limits on timers, notes, searches and memory size.
- Everything is logged to `biscuit.log`. Search results are treated as untrusted text.

## Setup (Windows)

1. Install [Ollama](https://ollama.com) and pull a model, for example `ollama pull qwen3.5:4b`.
2. Create and activate a virtual environment, then install the packages:

   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Download a Piper voice into a `voices` folder:

   ```
   mkdir voices
   cd voices
   python -m piper.download_voices en_US-ryan-medium
   cd ..
   ```

4. Download the wake word models once:

   ```
   python -c "import openwakeword; openwakeword.utils.download_models()"
   ```

5. Run it:

   ```
   python biscuit.py
   ```

Say "Hey Jarvis", wait for the beep, then talk.

## Notes

- Tested on a 16 GB laptop with no dedicated GPU, using the CPU only.
- The wake word is a stock model for now. A custom one is planned.
- Small models make mistakes, so check anything important.

## License

MIT