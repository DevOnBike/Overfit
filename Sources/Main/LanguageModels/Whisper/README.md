# `LanguageModels/Whisper` — speech to text

A complete Whisper implementation in C#: log-mel front end, `WhisperEncoder`, `WhisperDecoder`,
`WhisperTokenizer`, and `WhisperGgmlLoader` for `ggml-*.bin` weights. `WhisperTranscriber` is the
facade:

```csharp
var text = WhisperTranscriber.Load(ggmlPath).TranscribeFile(wavPath, "en");
```

**Validated end to end on real weights** — `ggml-tiny` against the JFK sample transcribes correctly,
pure .NET on CPU, with no Python and no native runtime. That is the claim this directory supports; it
is not a sketch.

Audio decoding, resampling and the mel filterbank live in `../../Audio`, so this directory is the model
and nothing else.

## Known limits, stated rather than implied

- Single 30-second window; longer audio needs the sliding-window pass that is not written.
  `WhisperTranscriber` takes `Math.Min(samples.Length, SamplesPerWindow)`, so a longer file is
  truncated rather than refused, and nothing reports the loss.
- English is the exercised path; other languages are reachable via the language token but unverified.
