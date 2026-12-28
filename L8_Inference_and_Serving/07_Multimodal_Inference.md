# Multimodal Inference — Vision, Audio, and Unified Models

> **Layer:** L8. **Prerequisites:** [Transformer_Internals](../L6_Algorithms_and_Models/01_Transformer_Internals.md), [KV_Cache](01_KV_Cache.md), [FlashAttention_Deep_Dive](../L5_Kernels_and_Programming/05_FlashAttention_Deep_Dive.md). **Hands off to:** [Inference_Frameworks](08_Inference_Frameworks.md), [Production_Architecture](15_Production_Architecture.md).

---

## 0. Why This Page Exists

An image can occupy hundreds of positions in the language model and thousands of patches in the encoder. Those counts answer different engineering questions. The first predicts decoder cache growth. The second helps predict encoder work. A model that returns points or masks may retain additional features after the prompt has been processed.

The December 27, 2026 review follows three requests from input to output. [Qwen2-VL](#22-dynamic-resolution-and-token-count) turns a resized image into a sequence. [Janus-Pro](#71-janus-pro-uses-two-visual-paths) uses distinct paths for answering and generating. [Molmo 3](#72-how-molmo-3-points) turns a few special tokens into a location and requires state beyond the language model's KV cache.

---

## 1. The Multimodal Architecture Spectrum

Three coupling patterns dominate. The choice determines training cost, inference latency, modality extensibility, and KV cache geometry.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph Late["Late Fusion"]
        direction TB
        I1["Image"] --> V1["ViT Encoder"]
        V1 --> P1["Projector MLP"]
        P1 --> L1["LLM Context"]
        T1["Text tokens"] --> L1
    end

    subgraph Early["Early Fusion"]
        direction TB
        I2["Image patches"] --> TOK2["Unified Tokenizer"]
        A2["Audio frames"] --> TOK2
        T2["Text BPE"] --> TOK2
        TOK2 --> BB["Shared Transformer Backbone"]
    end

    subgraph Cross["Cross-Attention"]
        direction TB
        I3["Image"] --> V3["Frozen Encoder"]
        V3 --> CA["Cross-Attn Layers"]
        T3["Text tokens"] --> LLM3["LLM + Cross-Attn"]
        CA --> LLM3
    end

    style Late fill:#e8f4e8,stroke:#333
    style Early fill:#e8e8f4,stroke:#333
    style Cross fill:#f4e8e8,stroke:#333
```

### 1.1 Late fusion (encoder + projector + LLM)

An encoder extracts visual features. A learned connector maps them into the language model’s embedding space.

**Forward pass:**

$$\mathbf{z}_{\text{img}} = \text{Projector}(\text{ViT}(\text{Image})) \in \mathbb{R}^{N_{\text{img}} \times D_{\text{LLM}}}$$

$$\text{logits} = \text{LLM}([\mathbf{z}_{\text{img}} \;\|\; \text{Embed}(\text{text\_ids})])$$

A projector can be a two-layer MLP. The decoder consumes a single sequence but may receive modality delimiters, special positions and an attention mask that distinguish visual positions.

| Aspect | Detail |
|---|---|
| Encoder size | 0.4B (SigLIP) to 6B (InternViT-6B) |
| Projector | 2-layer MLP, ~100M params |
| Image token count | Fixed (256, 576, 729) or dynamic (256--10K) |
| Modularity | Replacing either component requires checking connector compatibility |
| Training | Some recipes freeze the language model while fitting the connector |
| Examples | Qwen2.5-VL, InternVL-2.5, LLaVA, Pixtral |

### 1.2 Early fusion (native multimodal)

One shared backbone trained on interleaved multimodal data from pretraining. Image patches, audio frames, and text tokens share the same embedding space and transformer layers.

$$\text{tokens} = [\text{Tok}_{\text{img}}(I) \;\|\; \text{Tok}_{\text{audio}}(A) \;\|\; \text{BPE}(T)]$$

$$\text{logits} = \text{Transformer}(\text{tokens})$$

The common feature is joint processing early in the backbone. An implementation can still use modality-specific encoders or adaptors. The output heads and decoding procedure determine which modalities the model can produce.

### 1.3 Cross-attention (frozen LLM + adapter)

In a Flamingo-style design, insert cross-attention layers into a language model so the text stream can attend to encoded visual features.

$$\mathbf{y} = \mathbf{x} + \text{CrossAttn}(Q=\mathbf{x},\; K=\mathbf{z}_{\text{enc}},\; V=\mathbf{z}_{\text{enc}})$$

Where $\mathbf{z}_{\text{enc}} = \text{Encoder}(\text{image})$ are cached once and reused across layers. This pattern adds inference cost (extra cross-attention matmuls) but was important historically for adapting strong LLMs before early-fusion pretraining was economically feasible.

### 1.4 Comparison

| Dimension | Late fusion | Early fusion | Cross-attention |
|---|---|---|---|
| Where features meet | Connector maps image features to decoder width | Shared backbone processes interleaved inputs | Text queries attend to a separate visual sequence |
| What to count | Positions after connector compression | Modality-specific positions and masks | Text positions and separate encoder memory |
| What to inspect for output support | Decoder heads | Decoder heads | Decoder heads |

---

## 2. Vision-Language Models -- Architecture Deep Dive

### 2.1 The ViT encoder

The Vision Transformer divides an image $I \in \mathbb{R}^{H \times W \times 3}$ into non-overlapping patches of size $p \times p$:

$$N_{\text{patches}} = \frac{H}{p} \times \frac{W}{p}, \quad \text{patch}_i \in \mathbb{R}^{p^2 \cdot 3}$$

Each patch is linearly projected to dimension $D_{\text{ViT}}$, augmented with positional embeddings, and processed by $L_{\text{ViT}}$ transformer layers with self-attention.

For a transformer encoder with width $D$, $N$ patches and $L$ layers, dense attention scores and the weighted value sum cost about $4LN^2D$ FLOPs. Q, K, V and output projections add $8LND^2$. A two-matrix MLP of width $4D$ adds $16LND^2$. This toy estimate omits the patch projection, normalization and connector. Doubling both image dimensions multiplies $N$ by four, so the linear terms grow fourfold and the all-pairs term grows sixteenfold.

### 2.2 Dynamic resolution and token count

For a **single still image** in Qwen2-VL, start with the height $H'$ and width $W'$ returned by the processor after resizing within its pixel budget. The [processor configuration](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/blob/main/preprocessor_config.json) gives a patch width of 14 and a spatial merge factor of 2. Use dimensions aligned to $14\cdot2=28$ pixels.

1. The vision encoder processes $H'/14$ rows and $W'/14$ columns of patches.
2. The connector merges every $2\times2$ patch group into one visual embedding. Divide the patch count by **four**.
3. The prompt includes a vision-start and a vision-end delimiter. The image span therefore occupies $(H'/28)(W'/28)+2$ positions. Add surrounding template and text tokens separately. M-RoPE encodes temporal and spatial position. The merge operation sets the spatial token count. [Qwen2-VL §2](https://arxiv.org/html/2409.12191)

| Processed image | Raw patches | After spatial merge | With delimiters |
|---|---:|---:|---:|
| 224 × 224 | 16 × 16 = 256 | 8 × 8 = 64 | 66 |
| 336 × 336 | 24 × 24 = 576 | 12 × 12 = 144 | 146 |
| 336 × 672 | 24 × 48 = 1,152 | 12 × 24 = 288 | 290 |
| 1,064 × 1,904 | 76 × 136 = 10,336 | 38 × 68 = 2,584 | 2,586 |

### 2.3 Convert positions into KV bytes

Use an illustrative full-history GQA decoder with 32 layers, eight KV heads, width 128, and two bytes per element. Each position costs $2\cdot32\cdot8\cdot128\cdot2=131{,}072$ bytes, or 128 KiB. The 336-pixel square adds $146\cdot128/1024=18.25$ MiB. Two such images contribute 292 positions. A single 336 × 672 image contributes 290 because only one pair of delimiters is required. The decoder dimensions here are assumptions. Read the deployed checkpoint and cache dtype before sizing hardware.

---

## 3. Inference Engineering for VLMs

### 3.1 Two-stage forward pass

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
sequenceDiagram
    participant C as Client
    participant FE as Frontend
    participant ENC as Encoder Pool
    participant LLM as LLM Pool

    C->>FE: Request (image + text)
    FE->>ENC: Image bytes
    ENC->>ENC: ViT forward
    ENC->>ENC: Projector forward
    ENC-->>FE: Image tokens [N_img x D]
    FE->>LLM: [image_tokens | text_tokens]
    LLM->>LLM: Prefill merged visual and text positions
    LLM->>LLM: Decode autoregressive
    LLM-->>FE: Generated text tokens
    FE-->>C: Response stream
```

Separate encoder and decoder pools can overlap work from different requests. To evaluate a split deployment, include the time to transfer encoder results and queue at the next pool.

### 3.2 Encoder caching

For a fixed encoder and connector, match on image contents, crop and resize settings, preprocessing version, model revision and any active adapters. Test a repeated picture with two different questions. A reusable visual embedding can save encoder work even when the decoder prefixes differ.

### 3.3 Image token prefix caching

With a causal decoder and compatible prefix caching, consider `[system, image, question A]` and `[system, image, question B]`. Only the matching prefix can be reused. For the 336-pixel square in §2.2 the image span contributes up to 146 matching positions, subject to cache-block boundaries. Put the different questions *before* the image and the decoder states for the image can change with the question. Reusing encoder embeddings may still be valid. Check [the Molmo 3 exception](#85-which-molmo-3-path-supports-grounding) before assuming a runtime can reuse every kind of state.

### 3.4 Prefill-heavy workload math

For a 72B dense backbone with 5,000 visual positions and 200 text positions, the parameter-multiply estimate is

$$2P(N_{\rm img}+N_{\rm text})=2\cdot72\cdot10^9\cdot5200=748.8\ \text{TFLOPs}.$$

Assume a peak of 1,979 TFLOP/s for the chosen FP8 operations. Dividing work by rate gives $748.8/1979=0.378$ **seconds**, about 378 ms at peak. Eight such prompts multiply the work by eight. This single-device idealization excludes encoder work, attention over the sequence, queueing and data movement. A sharded deployment needs its own measured aggregate rate.

### 3.5 Dynamic resolution capping

A 2,048-position budget for one image span allows 2,046 merged embeddings. Keeping a height of 38 merged rows permits at most $\lfloor2046/38\rfloor=53$ columns. The 38 × 68 example in §2.2 exceeds that budget. Rescale both dimensions to preserve aspect ratio, round to the allowed grid and check the final count. Validate small-text recognition after resizing.

---

## 4. Long-Context Visual Workloads

Document understanding and video QA push context lengths into the hundreds of thousands of tokens.

### 4.1 Token budget estimation

| Workload | Calculation | Token count |
|---|---|---|
| 50-page PDF (high-res) | 50 pages x ~1000 tokens/page | ~50K |
| 10-min video (1 fps, 256 tok/frame) | 600 frames x 256 | ~154K |
| 1-hour video (1 fps, 128 tok/frame) | 3600 frames x 128 | ~461K |
| 10-min screen recording (5 fps, 64 tok/frame) | 3000 frames x 64 | ~192K |
| 50-slide presentation | 50 x 1000 tokens | ~50K |

### 4.2 Mitigations for long visual context

1. **Frame sampling.** Reduce effective fps via keyframe detection or uniform sampling. A 1-hour video at 0.1 fps produces only 360 frames.
2. **Token compression.** Average adjacent patch embeddings, apply learned compression, or use hierarchical encoders (Qwen2-VL groups video frames temporally).
3. **Chunked processing.** Process video in temporal chunks, summarize each, attend to summaries for the final answer.
4. **Sparse attention.** NSA-style or MoBA-style sparse attention over the full visual token sequence.
5. **KV compression.** MLA, KIVI, or SnapKV applied to visual tokens -- visual tokens may tolerate more aggressive compression than text.

### 4.3 Video understanding pipeline

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    VID["Video file"] --> DEC["Decode frames<br/>(FFmpeg)"]
    DEC --> SMP["Sample N frames<br/>(fps strategy)"]
    SMP --> VIT["ViT encode<br/>each frame"]
    VIT --> TMP["Temporal pooling<br/>(optional compression)"]
    TMP --> LLM["VLM forward<br/>(frames + question)"]
    Q["User question"] --> LLM
    LLM --> ANS["Answer"]

    style VID fill:#f9f,stroke:#333
    style ANS fill:#9f9,stroke:#333
```

---

## 5. Audio Models

### 5.1 ASR -- Whisper architecture

Whisper is an encoder-decoder transformer. The encoder processes mel-spectrogram features; the decoder autoregressively generates transcript tokens.

**Encoder:** Mel spectrogram $\in \mathbb{R}^{T \times 80}$ $\to$ 2 conv layers $\to$ $L_{\text{enc}}$ transformer blocks $\to$ encoded features $\in \mathbb{R}^{T' \times D}$.

**Decoder:** Standard autoregressive transformer with cross-attention to encoder output. Generates text tokens with special timestamp tokens.

| Variant | Params | $L_{\text{enc}}$ | $L_{\text{dec}}$ | $D$ | Relative speed |
|---|---|---|---|---|---|
| tiny | 39M | 4 | 4 | 384 | 32x |
| base | 74M | 6 | 6 | 512 | 16x |
| small | 244M | 12 | 12 | 768 | 6x |
| medium | 769M | 24 | 24 | 1024 | 2x |
| large-v3 | 1550M | 32 | 32 | 1280 | 1x |

**Inference patterns:** Batched 30-second chunks (Whisper's native window), streaming via sliding window (Faster-Whisper, WhisperX), VAD integration (Silero VAD) to split on silence, and CTranslate2 INT8 backend for 4x throughput with negligible accuracy loss.

### 5.2 Audio tokenization for LLMs

Audio LLMs represent waveforms as discrete tokens via Residual Vector Quantization (RVQ): Audio $\to$ encoder $\to$ latent $\to$ RVQ($K$ codebooks $\times$ $T_{\text{frames}}$). At 12.5 Hz frame rate with 8 codebooks, one second of audio produces $12.5 \times 8 = 100$ tokens; a 5-minute conversation is 30,000 tokens. The interleaving pattern matters: either flatten all codebooks per frame or use a delay pattern across time.

### 5.3 Moshi-style full-duplex audio LLM

Moshi (Kyutai, 2024) achieves full-duplex voice interaction through interleaved audio token streams at 12.5 Hz with RVQ tokenization. At each timestep the model consumes user audio tokens and generates its own audio tokens, with a small "inner monologue" text stream for grounding.

**Serving constraints:** end-to-end turn latency < 500 ms, 80 ms audio chunks (12.5 Hz frame), bidirectional streaming, interrupt handling (cancel current decode on new user speech), and persistent KV cache with streaming eviction.

### 5.4 Real-time voice agent stack

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    MIC["Microphone<br/>(16 kHz PCM)"] --> VAD["VAD"]
    VAD -->|"speech detected"| ASR["ASR<br/>(Whisper / streaming)"]
    ASR --> LLM["LLM / Audio-LLM"]
    LLM -->|"text tokens"| TTS["TTS<br/>(streaming)"]
    TTS --> SPK["Speaker"]
    VAD -->|"silence"| EP["Endpoint<br/>detection"]

    style MIC fill:#faa,stroke:#333
    style SPK fill:#afa,stroke:#333
```

**Illustrative voice budget.** Adding VAD and chunking (50–100 ms), ASR (50–150 ms), first language token (100–200 ms), first phrase (50–100 ms), first synthesized audio (50–100 ms) and network (20–50 ms) gives 320–700 ms in series. Measure overlapping stages on a common time line before estimating the benefit of a streaming model.

---

## 6. Video and Image Generation -- Diffusion Architecture

### 6.1 Diffusion inference loop

A diffusion model generates samples by iteratively denoising a Gaussian latent over $N_{\text{steps}}$ steps:

$$\mathbf{z}_{t-1} = \mathbf{z}_t - \sigma_t \cdot \epsilon_\theta(\mathbf{z}_t, t, \mathbf{c})$$

where $\epsilon_\theta$ is the denoiser network, $t$ is the timestep, and $\mathbf{c}$ is the conditioning (text embedding from CLIP/T5).

**Key property: each denoising step is a full forward pass through the model.** A 50-step image generation runs the denoiser 50 times. A 200-step video generation runs it 200 times.

### 6.2 Architecture variants

A U-Net carries information across resolutions with skip connections. A diffusion transformer (DiT) instead processes a sequence of latent patches. Its sequence length depends on the video autoencoder's compression and the denoiser's patch stride. Use those dimensions before estimating the number of attention pairs.

### 6.3 Temporal attention in video diffusion

Video diffusion models extend image diffusion by adding temporal attention across frames. The latent representation is $\mathbf{z} \in \mathbb{R}^{F \times C \times H' \times W'}$ where $F$ is the number of frames.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    LAT["Latent video z<br/>[F x C x H' x W']"] --> SPA["Spatial attention<br/>(per-frame, 2D)"]
    SPA --> TMP["Temporal attention<br/>(cross-frame, 1D)"]
    TMP --> FFN["Feed-forward"]
    FFN --> OUT["Denoised latent"]

    subgraph "DiT Block (repeated x L)"
        SPA --> TMP --> FFN
    end

    style LAT fill:#ff9,stroke:#333
    style OUT fill:#9ff,stroke:#333
```

For $F$ latent frames and $N$ spatial positions per frame, spatial attention has $FN^2$ score entries per head. Temporal attention has $NF^2$. Across $L$ layers with combined head width $D$, the two attention products per axis cost about $4LD(FN^2+NF^2)$ FLOPs, before projections and MLPs. The temporal-to-spatial ratio is $F/N$. With 16 frames and 256 positions, the spatial term is sixteen times larger.

### 6.4 Video generation cost estimation

Suppose a measured denoiser evaluation takes 80 ms, the sampler makes 30 evaluations, and the final video decoder takes 300 ms. The serial path takes $30\cdot80+300=2700$ ms. A compatible ten-evaluation sampler would take 1,100 ms at the same per-evaluation rate. The speedup is 2.45× because the decoder still runs. Count extra evaluations used by guidance, if any.

### 6.5 Diffusion inference optimizations

Compare fewer sampling steps, lower-precision denoiser weights and a tiled attention kernel separately. Keep the prompt set, seeds, resolution and frame count fixed. Check temporal consistency as well as single-frame quality. For repeated text conditioning, verify that the cached projections are independent of the current denoising step.

### 6.6 Distributed inference for video generation

Sharding latent positions reduces per-rank activation memory. A spatial partition can require inter-rank communication for spatial attention, and a temporal partition can require it for temporal attention. Measure the collective time exposed after overlap and include the final video decode in end-to-end latency.

---

## 7. Image generation and grounding

### 7.1 Janus-Pro uses two visual paths

[Janus-Pro §2](https://arxiv.org/html/2501.17811) shares an autoregressive transformer between image understanding and image generation. The distinction is what a visual representation must preserve.

1. **Answer a question.** A SigLIP encoder extracts semantic features from the image. Flatten the grid and map it through an understanding adaptor into the language model. The text head generates the answer.
2. **Train image generation.** A vector-quantized tokenizer assigns discrete codebook IDs to the target image. A separate generation adaptor maps the embeddings of these codes to the same backbone width. An image prediction head learns the next code.
3. **Generate from text.** Sample an image code, feed its adapted embedding back, and repeat until the grid is complete. The image decoder maps the resulting code grid to pixels.

The [Janus-Pro-7B model card](https://huggingface.co/deepseek-ai/Janus-Pro-7B) gives a generation downsampling factor of 16. A 384 × 384 output therefore needs $24\cdot24=576$ image codes. Here 576 counts autoregressive output decisions. In §2.2 the same number counted encoder patches for a different model and resolution. Counting one as the other would put work in the wrong stage.

### 7.2 How Molmo 3 points

Suppose the prompt asks for the center of a button. A coordinate string would require the text head to spell out numbers. [Ai2's December 17 walkthrough](https://allenai.org/blog/molmo3-vllm) describes three special tokens whose hidden states instead query progressively finer image keys. Each head returns a location ID. Features for that selection are added to the following token's embedding.

1. **Patch.** Build keys from the final hidden states of the pooled visual tokens, each covering 28 × 28 pixels. For a toy query $q=(2,1)$ and candidate keys $k_A=(1,0)$ and $k_B=(0,3)$, the dot products are 2 and 3. Select B.
2. **Subpatch.** The four 14 × 14 regions inside B have keys built from vision features before pooling. Suppose a new query $(1,2)$ sees keys $(1,0),(0,1),(1,1),(2,2)$ in row-major order. Scores are 1, 2, 3 and 6. Select the bottom-right subpatch.
3. **Location.** The last head chooses among 16 cells in a 4 × 4 grid within that subpatch. Each cell spans 3.5 × 3.5 pixels. Suppose the best index is 6 in zero-based row-major order. Integer division by four gives row 1 and the remainder gives column 2.
4. **Recover coordinates.** Let B start at $(28,0)$ in a toy processed image. Its bottom-right subpatch starts at $(42,14)$. The center of the selected cell is $(42+2.5\cdot3.5,\ 14+1.5\cdot3.5)=(50.75,19.25)$. A real processor must map through the crop and resize metadata to the original image.

For segmentation a patch anchors a mask token. Its head scores keys at all three resolutions and combines the scores into a mask. The final postprocessor maps that mask back to the original image dimensions.

### 7.3 What survives prefill?

A language KV cache alone cannot reconstruct the unpooled features in step 2. The grounding path retains image keys, vision features, the mapping from pooled tokens to patches, image dimensions and past grounding choices. As a toy budget, 1,024 unpooled vectors of width 1,024 at two bytes per value occupy 2 MiB per image, or 64 MiB for 32 distinct images before keys and metadata. Track this state per request across decode steps and release it on completion or cancellation.

---

## 8. Serving Considerations -- Systems View

### 8.1 Variable sequence length challenge

Use the processed image and video sizes for admission. A queue of ten 336-pixel squares in the Qwen2-VL example requires 1,460 image positions in total. The single 1,064 × 1,904 image in the same example takes 2,586. Counting images alone would order those jobs incorrectly. Reserve capacity for generated positions and any per-request grounding data.

### 8.2 Prefill-heavy workload scheduling

A ratio of prompt to answer tokens cannot predict the latency split. Suppose a request prefills 5,000 positions at 10,000 positions/s and generates 200 tokens at 40 tokens/s. Prefill takes 0.5 s and decode takes 5 s. Even though there are 25 times more prompt positions, decode lasts ten times longer. Measure encoder work separately.

[Chunked prefill](03_Batching_and_Scheduling.md) can let a scheduler interleave long prompts with active decodes. Check first whether the model's visual attention mask allows a split inside a single image.

### 8.3 Image token throughput

If a batch with eight images of 500 positions each takes 0.4 s in decoder prefill, the rate is $8\cdot500/0.4=10{,}000$ visual positions/s. Report additional text positions, encoder duration and cache hits alongside this figure.

### 8.4 Multimodal-aware scheduling

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    REQ["Incoming requests<br/>(mixed modalities)"] --> CLS["Classify by<br/>token budget"]
    CLS --> SHORT["Short context<br/>(< 4K tokens)"]
    CLS --> MED["Medium context<br/>(4K--32K tokens)"]
    CLS --> LONG["Long context<br/>(> 32K tokens)"]

    SHORT --> POOL1["GPU Pool A<br/>(standard KV budget)"]
    MED --> POOL2["GPU Pool B<br/>(2x KV budget)"]
    LONG --> POOL3["GPU Pool C<br/>(8x KV budget, or disaggregated<br/>prefill)"]

    POOL1 --> OUT["Response"]
    POOL2 --> OUT
    POOL3 --> OUT

    style LONG fill:#faa,stroke:#333
    style POOL3 fill:#faa,stroke:#333
```

Production deployments often tier GPU pools by KV cache budget. Short-context text requests go to cheap instances; long-context video/document requests go to instances with more HBM or disaggregated prefill.

### 8.5 Which Molmo 3 path supports grounding?

The [vLLM 0.36.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) lists Molmo3 multimodal support. The [implementation PR](https://github.com/vllm-project/vllm/pull/73788) specifies its scope. The native path for `allenai/Molmo3-4B` accepts text, single and multiple images, and video. It skips the grounding head weights. A successful caption test therefore tells you little about interactive pointing or segmentation.

[Ai2's grounding plugin](https://github.com/allenai/molmo3-vllm) uses a different integration, pinned to vLLM and vLLM-Omni 0.26.0 in the reviewed version. It disables prefix caching and prevents a prefill chunk boundary from splitting an image whose tokens attend bidirectionally. The plugin can offload large grounding tensors to the CPU or put them into a dedicated GPU cache group with `MOLMO3_GROUNDING_STORE=kv`. Encoder output caching is separate.

**Test the output contract.** Start with an image containing one labeled object. Request a caption, then a point and a mask using the corresponding integration. Check that the returned point falls inside the object and that the mask dimensions match the original image. Repeat while interleaving a second request with the object on the opposite side. Swapped points suggest a problem in request state or coordinate mapping.

---

## 9. Compare work by stage

| Request | Main units of work | State to account for |
|---|---|---|
| Qwen2-VL image question | Raw patches, merged positions, text decode | Encoder outputs and decoder KV |
| Janus-Pro image generation | Autoregressive code grid and image decoding | Code history and decoder KV |
| Molmo 3 pointing | Three levels of image-key scoring | Decoder KV, vision features, image keys and location metadata |
| Streaming speech | Frames, audio codebooks and text or audio output | Streaming buffers and model state |
| Video diffusion | Latent positions per evaluation and evaluation count | Latents, conditioning and workspace |

---

## 10. Common Pitfalls

1. **Confusing patches with positions.** Compare the processor grid with the decoder prompt length after special tokens are inserted.
2. **Ignoring video KV memory.** With the illustrative GQA layout of §2.3, FP8 halves the raw payload to 64 KiB per position. At 200,000 positions that is 12.2 GiB before scales and padding.
3. **Cold-starting ViT encoders.** Record the first request and steady-state requests separately.
4. **Audio buffering.** Measure turn latency and recognition quality together when changing chunk size.
5. **Cache identity.** A changed crop can alter a label or the coordinate map. Match the image and preprocessing exactly for reuse.
6. **Batching text-only with multimodal.** Mixed-modality batches have extreme variance in prefill cost. A single video prefill can stall decode for all text-only requests in the same batch. Use separate queues or chunked prefill.
7. **Speech synthesis latency.** Measure time to the first playable audio chunk as well as the time to complete the utterance.
8. **Neglecting diffusion VAE decode cost.** The final VAE decode of a video latent is itself a significant computation ($F \times$ spatial decode). Budget for it separately from denoiser steps.

---

## 11. Numbers to Memorize

| Quantity | Value | Why it matters |
|---|---|---|
| Qwen2-VL 336 × 336 input | 576 patches → 144 embeddings → 146 positions | Includes two delimiters |
| Illustrative GQA cache | 128 KiB per position | 18.25 MiB for that span |
| 72B backbone with 5,200 positions | 748.8 TFLOPs | 378 ms at an ideal 1,979 TFLOP/s |
| Janus-Pro 384 × 384 generation | 576 code decisions | Downsample by 16 on each axis |
| Molmo 3 grounding | 28 → 14 → 3.5 pixels | Keep features from before pooling |
| One hour at one frame/s | 460,800 positions if each contributes 128 | Check actual frame sampling and temporal merging |
