# PanGaussian workflows

The commands below run from the repository root after [installation and scene preparation](../README.md#installation). Replace example camera names and PLY filenames with those from your scene.

## Desktop editor

```bash
python semantic_gui.py --scene scenes/my_scene --output runs/my_scene --exports-dir edits
```

The editor reads `hierarchy_level/level_K/features.npy` with the original Gaussian PLY, or a semantic PLY under `point_cloud/level_K/Final/`. Entity picking and entity colors use `entity_labels.npy` when present. Object-class controls use an optional NPZ classification head when opening a run directory at the corresponding level (`object_head_level1.npz` or `object_head_level2.npz` alongside the level PLY, with finite floating-point arrays `weight[K, 16, 1, 1]` and `bias[K]` for K classes). To reuse an older classification head, export its two tensors as NumPy arrays in this format. Standard Gaussian PLY files and matching per-Gaussian NumPy fields can be reused directly.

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

## Transfer a prompt across views

Supply two grayscale PNGs the same size as the reference image. Mark foreground pixels white in the first image and background pixels white in the second. The command sets the threshold from those marks and writes binary PNG masks for the requested views. Camera names are registered image names without their extension.

```bash
python query_masks.py --scene scenes/my_scene --model runs/my_scene --level 0 \
  --reference frame_001 --positive foreground.png --negative background.png \
  --views frame_002 frame_003 --output masks
```

The query also accepts original PyTorch run directories. It reads `hierarchy_level/level_K/features.npy` with the matching scene geometry, or the coordinates and 16 `segfeat_*` channels together from `point_cloud/level_K/Final/point_cloud.ply`. Both paths run in Jittor.

Spatial matching uses backprojected depth rendered by the frozen Gaussians. Set `--decay` for the coordinate scale of the scene. The scorer processes bounded blocks. `--max-anchors` optionally limits the points sampled from very dense prompts.

## Headless selection

```bash
python render_hierarchy.py --scene scenes/my_scene --model runs/my_scene \
  --views frame_001 frame_002 --click frame_001 320 240 0 \
  --extract edits/object.ply --output previews
```

The click arguments are view name, horizontal pixel, vertical pixel and hierarchy level. The preview shows the same selected entity across the requested cameras.

## Training and storage

For matched runs, use the same GPU model, seed, cameras, 2D masks, clustering backend and training options in both implementations. Use a fresh output directory when retraining a field produced by an earlier optimizer. Existing fields still open in the editor and query tools.

When extending an existing hierarchy, `--parent-model` keeps its parent point assignments and fits every semantic field in Jittor. For a three-level run, levels 0 and 1 use the supplied partitions. Level 2 is clustered from the newly fitted field. Omit this option to discover every partition in Jittor.

```bash
bash scripts/run_pangaussian.sh scenes/my_scene runs/new_fields --levels 3 \
  --parent-model runs/original_hierarchy
```

Use a separate output directory. The source run needs `hierarchy_level/level_K/entity_labels.npy` for each parent. The trainer verifies point order against the scene recorded in `complete.json`. For older or relocated runs, supply the source run’s `point_cloud/level_K/Final/point_cloud.ply` so it can verify the geometry directly. Each finer partition must subdivide its parent.

The training wrapper uses reciprocal mask association, a squared prototype anchor and up to 2,000 optimization steps per level by default. It samples every fourth registered view. With `--levels 1` it trains the entity field alone. With `--levels 3` it can train two additional levels, each within its parent segments. Training stops early when no unused finer masks align with the current parents.

| Option | Use |
| --- | --- |
| `--cache-dir DIR` | Reuse projected masks across compatible runs. |
| `--scratch DIR` | Place temporary memory-mapped arrays on a disk with space for the scene. |
| `--view-cache-mb N` | Limit retained camera data on the GPU. Other training tensors also occupy GPU memory. |
| `--view-storage recompute` | Recompute evicted camera projections. The wrapper selects this mode by default. |
| `--no-write-ply` | Keep hierarchy metadata, per-Gaussian features and labels. The editor combines them with the original scene PLY. |

For the complete set of options, run `python train_pangaussian.py --help`. Use `bash scripts/run_pangaussian.sh scenes/my_scene runs/my_scene --levels 1` to train an entity field for a first editing session.
