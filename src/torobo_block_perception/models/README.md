# Runtime model

The runtime expects exactly:

```text
yolo26s_blocks_seg_cpu_416.torchscript.pt
```

The project owner trained this model and has approved including it in Git. A
fresh clone therefore already contains the runtime weight. To replace or
restore it from another copy, run:

```bash
./scripts/import_model.sh /path/to/yolo26s_blocks_seg_cpu_416.torchscript.pt
```

The script verifies the expected 41,596,082 byte file and SHA-256 before
copying it here. Do not rename the model: the current loader reads the 416 input
size and segmentation task from the filename.

Expected SHA-256:

```text
93fa7ea204b5e662109805611fa882970683d6034b4108cc0ad5170c770076fc
```

The model is owned by the project owner and is not covered by the repository's
Apache-2.0 source-code license. See the repository's `MODEL_LICENSE.md`.
