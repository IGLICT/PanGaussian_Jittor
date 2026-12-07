# PanGaussian for Jittor

This Jittor implementation of PanGaussian learns a hierarchy of semantic fields on a frozen 3D Gaussian scene. Open a field in the desktop editor to select an object, move it across views, remove it from the rendering, or export a new Gaussian PLY.

## Install

Use Linux, an NVIDIA GPU, a C++17 host compiler and GLM headers (the Ubuntu package `libglm-dev`). The GPU setup used here is Python 3.12, Jittor 1.3.11.0 and CUDA Toolkit 12.4, including the nvcc, cuBLAS, cuRAND and NPP development headers. The desktop editor requires an OpenGL-capable X11 display. Run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export conv_opt=1 use_mkl=0
export nvcc_path=$(command -v nvcc)
python -m pip install -r requirements.txt
bash rasterizer/build.sh
python -c 'import jittor as jt; jt.flags.use_cuda=1; print(jt.ones((1,)).numpy())'
```

The build targets the first visible GPU. Set `CUDAARCHS` to the desired compute capability, for example `89`, when compiling for another machine. Set `GLM_INCLUDE_DIR` to the include directory containing `glm/` for a non-system installation. Jittor compiles its operators on first use.

## Open a trained scene

```bash
python semantic_gui.py --scene scenes/my_scene --output runs/my_scene --exports-dir edits
```

The editor reads `hierarchy_level/level_K/features.npy` with the original Gaussian PLY, or a semantic PLY under `point_cloud/level_K/Final/`. Entity picking and entity colors use `entity_labels.npy` when present. Object-class controls use an optional NPZ classification head at the corresponding level (`object_head_level1.npz` or `object_head_level2.npz` alongside the level PLY, with float arrays `weight` and `bias`).

| Action | Controls |
|---|---|
| Navigate | Step through registered cameras with **<** and **>** or the view slider. Choose **Orbit** to rotate with left drag, pan with middle drag and zoom with the wheel. The canvas fits the window and preserves the image aspect ratio. |
| Select | Under **Method**, choose **Entity** and right-click the object. Its outline and Gaussian count follow the selection across views. Choose **Feature prompts** to add points with right-click, adjust **Similarity** and apply **Select in 3D**. |
| Move | Enable **Drag selected object** and left-drag in the image plane. For a precise translation, expand **Translate by offset**, enter X, Y and Z in world-space scene units, and choose **Apply offset**. |
| Remove and undo | **Remove selected object** hides the selection in every view. Undo with **Ctrl+Z** and redo with **Ctrl+Shift+Z** or **Ctrl+Y**. History follows the geometry across hierarchy levels and retains up to 12 recent edits under a 128 MiB target. One larger edit can occupy the history on its own. |
| Save | **Save edited scene** (**Ctrl+S**) writes a new full PLY. **Export selected object** writes only the selection. The inspector shows unsaved changes and asks before opening another PLY or resetting a modified scene. |
| Inspect appearance | Choose **RGB** or **Features**, or use **Display and scene options** for label overlays, the point view and a repaired scene preview. The renderer waits for changes while the view is idle. |

Reopen an export using **Open PLY...** or with `python semantic_gui.py --scene scenes/my_scene --ply edits/edited.ply`, substituting the saved filename. To inspect an already repaired scene from the same cameras, supply `--inpaint-ply repaired.ply` and use **Toggle repaired scene**.

### Fit an object repair

Export the selected object, remove it, then save the edited scene. Supply background-filled RGB images from the same cameras, stored as `repaired_views/CAMERA_NAME.png`. The repair command fits the positions, base colors and opacities of visible Gaussians near the selection to those images. It preserves row order, semantic labels and the removal of the selected object. The repaired images can be prepared with an external image editor or inpainter.

```bash
python refine_repair.py --scene scenes/my_scene --edited edits/scene.ply \
  --selection edits/selection.ply --images repaired_views --output edits/repaired.ply
python semantic_gui.py --scene scenes/my_scene --ply edits/scene.ply --inpaint-ply edits/repaired.ply
```

## Train a hierarchy

A scene directory contains a trained 3DGS `point_cloud.ply`, undistorted images under `images/`, and a COLMAP PINHOLE or SIMPLE_PINHOLE model under `sparse/0/` (text or binary). Preserve the relative camera image names throughout.

For prepared instance masks, place boolean stacks of shape `(count, height, width)` under the `arr_0` key in `sam/FRAME_e.npz`. For finer levels add `sam/FRAME_sam3.npz`. Nested image names use matching subdirectories. Legacy `*_nms.npz` candidates are also supported.

```bash
bash scripts/run_pangaussian.sh scenes/my_scene runs/my_scene --levels 3
```

The wrapper uses the frozen-field training configuration with reciprocal mask association, a squared prototype anchor and bounded camera storage. Set `--levels 1` to train entities only. Use `--cache-dir DIR` for reusable mask projections, `--scratch DIR` for temporary mappings and `--no-write-ply` to keep just the field, labels and hierarchy metadata. The editor reads either output format. Run `python train_pangaussian.py --help` for lower-level options.

### Prepare the 2D masks

Use CropFormer, SAM3 or another external 2D predictor to supply the registered per-image mask stacks above. All subsequent steps, including the full-image and sampled-ray renderers, semantic-field optimization, queries and repair fitting, run in the Jittor environment.

## Transfer a prompt across views

Supply two grayscale PNGs the same size as the reference image. Mark foreground pixels white in the first image and background pixels white in the second. The command sets the threshold from those marks and writes binary PNG masks for the requested views. Camera names are registered image names without their extension.

```bash
python query_masks.py --scene scenes/my_scene --model runs/my_scene --level 0 \
  --reference frame_001 --positive foreground.png --negative background.png \
  --views frame_002 frame_003 --output masks
```

Spatial matching uses backprojected depth rendered by the frozen Gaussians. Set `--decay` for the coordinate scale of the scene. The scorer processes bounded blocks. `--max-anchors` optionally limits the points sampled from very dense prompts.

## Headless selection

```bash
python render_hierarchy.py --scene scenes/my_scene --model runs/my_scene \
  --views frame_001 frame_002 --click frame_001 320 240 0 \
  --extract edits/object.ply --output previews
```

The click arguments are view name, horizontal pixel, vertical pixel and hierarchy level. The preview shows the same selected entity across the requested cameras.

## License

PanGaussian contributions are available for non-commercial research. Third-party components retain their upstream terms. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
