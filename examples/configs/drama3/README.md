# Drama 3 on a 12 GiB Ada GPU

This example connects the Strata Qwen CUDA backbone to SGLang Omni over a local binary pipe. Omni supplies the speech prompt, codebook decoder and vocoder. Each request has its own generation state. The example runs one request at a time and exposes the standard Omni speech endpoint.

## Run the tested combination

1. Check out [the Strata companion branch](https://github.com/pachi-33/Strata/tree/omni/feat/drama3-strata) and [this Omni branch](https://github.com/pachi-33/sglang-omni/tree/omni/feat/drama3-strata). Start with a working installation of Drama 3 in SGLang Omni.
2. Build the companion binary for the RTX 4070 SUPER.

```sh
cmake -S Strata/engine -B build-strata -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF
cmake --build build-strata --target strata-q36 -j3
```

3. Supply the main `drama-3-Q4_K_M.gguf` from [ggml-org/drama-3-GGUF](https://huggingface.co/ggml-org/drama-3-GGUF/tree/b11e7887a6cca16f1aa06a2555ece8ad38dad37f), plus the tokenizer, config, native audio tower weights and codec used by [Omni's Drama 3 checkpoint](https://huggingface.co/fishaudio/drama-3-int4/tree/a6f588691a13b6607cb09f9800556487ab7aa0fe). The paired GGUF audio projector is unused in this pipeline.
4. Edit the paths in [strata-12gb.yaml](strata-12gb.yaml) for your machine, including the path to the newly built binary. From the Omni environment:

```sh
sgl-omni serve --config examples/configs/drama3/strata-12gb.yaml --host 127.0.0.1 --port 18763
```

5. Send a streaming request to the local server. The example writes 44.1 kHz, mono, signed 16-bit PCM.

```sh
curl --fail-with-body -sS http://127.0.0.1:18763/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"你好，今天我们来测试语音合成。","stream":true,"response_format":"pcm"}' \
  -o hello.pcm
```

This config has a 768-row context, a 384-row prompt cap and a 192-frame generation cap. Both reference audio and target text count toward prompt length. This experimental integration targets Linux, a single CUDA device and one speaker ID per request. For multiple voices, submit one request per turn with its own reference. Weights remain under their respective licenses.

[RTX 4070 SUPER measurements and test conditions](benchmark-4070s.md)
