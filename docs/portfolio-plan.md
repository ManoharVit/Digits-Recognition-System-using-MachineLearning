# Post-release portfolio enhancement plan

Base: published v0.1.0, main 1d00e3b. Preserve release and all original bytes.
No Repository 02. No replacement release/tag without separate decision.

1. Relocate original notebook and scripts to legacy/ by original blob IDs.
   Update legacy verification mapping; add root training/benchmark CLI and
   prediction wrapper that delegate to tested modern modules.
2. Generate an executable Jupyter notebook with historical measured results
   read from committed JSON reports; include a small deterministic KNN parity
   example and optional full experiment commands. No fabricated cell outputs.
3. Produce technical DOCX and PDF, architecture diagram, benchmark plots and
   actual screenshots. Use historical measurements with source references.
4. Build a static portfolio site. No FastAPI server or user data upload.
   Browser-only FP32 inference: extract constant tensors from the SHA-256
   verified v0.1.0 FP32 LiteRT binary; implement only the fixed original CNN
   (valid Conv2D/ReLU, 2x2 pooling twice, flatten NHWC, dense, softmax).
   No new learned parameters, no npm runtime or third-party network requests.
   Fail if shapes/hashes differ. Verify numerical output against the actual
   LiteRT reference on 100 stratified reserved calibration examples, with
   >=99% class agreement and max absolute score error <=0.001. The separately
   versioned browser preprocessor follows polarity/crop/resize/centering using
   Canvas resampling, not pixel-identical Pillow Lanczos. Test actual drawing,
   PNG/JPEG upload, blank rejection, mobile viewport, no external requests;
   distinguish functional cases from real-world accuracy. Scores uncalibrated.
5. Branch CI executes notebook, builds site with exact release assets, tests
   browser, builds reports and uploads preview evidence. Retain prior CI gates.
   Main integration only after successful branch CI and PR checks. Pages
   deploy only on main after successful build/test; use official pinned
   Actions and minimal permissions. Repository Pages settings may require
   owner enablement; verify public site after deploy, do not claim live if
   unavailable. No credentials in source; no arbitrary model uploads.

Research references:
https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site
https://developers.google.com/edge/litert/web/index
https://developer.mozilla.org/en-US/docs/Web/API/CanvasRenderingContext2D/getImageData
https://jupyter.readthedocs.io/
The official LiteRT.js WASM runtime is an alternative; this narrowly scoped
reference CNN avoids an additional JS dependency and is independently checked.
