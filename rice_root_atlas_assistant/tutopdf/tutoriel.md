# Analyzing a root system

**Rice Root Atlas Assistant · Practical guide V1**

## Why this tool? {#pourquoi}

Building a root atlas means comparing anatomical traits across structures with complex shapes, branches and connections. These structures are captured in 3D tomographic TIFF volumes that can be several gigabytes in size. Rice Root Atlas Assistant helps explore them in 3D and collect traits at the right locations: primarily **aerenchyma**, but also **xylem**, **stele** and **diameter**.

This makes it possible to study how traits vary **along a root**, **between roots of the same plant** and **between plants in a population**, depending on root type, genotype, environment or experimental setup.

Centerline tracking uses **SegFormer3D**. Validated paths from TILLER, MAZE and ATLAS can contribute to subsequent training of the shared model when those populations are selected. As annotations accumulate, the model has more examples to refine its suggestions.

## Contents {#sommaire}

1. [What the assistant does](#assistant)
2. [Prepare and open your data](#donnees), including the [plant wizard](#wizard)
3. [Locate tillers and calibrate](#talles)
4. [Track your first root](#suivi)
5. [Review, correct and accept](#verification)
6. [Resume work and export](#export)
7. [How does it work?](#methode)

## 1. What the assistant does {#assistant}

This guide follows **one root** from the first click to export: locate it in 3D, trace its centerline, check it in cross-sections, then export a stack of slices perpendicular to the path. The V1 described here focuses on **roots**, not stem analysis or a complete protocol for anatomical measurements.

[↑ Contents](#sommaire)

## 2. Prepare and open your data {#donnees .nouvelle-page}

Use the **Rice Root Atlas Assistant** launch icon. For developers, from the source directory and in the environment containing Napari:

```sh
python -m rice_root_atlas_assistant
```

### Start with a single plant

Choose **Create a plant from a TIFF…**, open a grayscale 3D TIFF stack (axes **Z, Y, X**), then choose a project folder. The source stack remains separate from the annotations. A series of 2D files is not assembled automatically.

### Start with a population

Group the acquisitions in an `Images/` folder, with subfolders per plant if needed. Under **Create a population from a folder…**, select this folder and check the acquisitions to study. The assistant proposes a sibling `Atlas/` folder for the `population.json` manifest and individual plant projects; the TIFF files remain in place. Fill in useful descriptors such as genotype, environment, replicate or protocol.

If the stem and roots appear in the same volume, prepare a cropped TIFF for each plant if useful, keeping the lower portion and the root–shoot junction. If both the original and the crop appear in the population mosaic, analyze only the crop. To start working on a plant, double-click its card in the mosaic.

![Mosaic of plants in a population](imagespdf/00-mosaique.jpg)
{: .capture .large}

*Figure 1 — One card per plant in the mosaic. Double-click the plant you want to annotate.*
{: .legende}

### Finding your way around the views {.nouvelle-page}

![XY, XZ and YZ slices and the 3D view](imagespdf/01-vues.jpg)
{: .capture .large}

*Figure 2 — Left: the XY slice and control panel. Right: XZ and YZ slices and the 3D view.*
{: .legende}

[↑ Contents](#sommaire)

## Optional: use the plant wizard {#wizard .nouvelle-page}

When a plant is opened for the first time, choose **Yes** to estimate its
background and find its support stake. **No** leaves the annotations unchanged.
To start the wizard later, click **Plant wizard…** in the plant panel.

### 1. Check the background

The wizard measures the mean and noise in small cubes of the original image.
Click **Next sampled cube** to inspect several marked locations. If they are
homogeneous background, click the green **Confirm background and continue**
button. The background is saved at this point, even if you later close the
wizard without confirming a stake. If a background is already saved, **Keep
saved background** retains it. If the proposed cubes are unsuitable, close the
wizard and use the manual background calibration instead.

### 2. Check the stake

The wizard proposes a material and contour using reference templates or the
active shared stake model. Check the voxel size if prompted. **Yes** chooses
the TIFF value for this stake; **No** chooses the project value. This choice
does not change the project's general calibration. If voxel metadata are
missing or anisotropic, verify the project setting; anisotropic images should
first be resampled to an isotropic grid.

Use the slider to inspect different Z slices and **Review boundary / uncertain
slice** to jump to a slice needing attention. The **orange** contour is the
proposed mask; inspect it along the stake, especially near roots and where the
stake crosses the image boundary. Select the correct material and adjust the
margin in µm. The initial margin is 5% of the estimated radius. **Edit
ellipse…** lets you correct the contour at the current slice.

The displayed Z range is the only part proposed for masking. If tracking stops,
the remaining slices are unchanged. A **cyan** contour, when shown, is an
unverified preview and is never included in the mask. If the result is
unsuitable, choose **Draw two ellipses instead** to mark the stake manually.
Otherwise click the green **Confirm stake mask** (or **Confirm replacement
stake**) to save it. The mask replaces the stake in the display with
background-like noise; it does not change the original TIFF or tracking data.
Use **Stake mask enabled** to turn the display mask off.

> The stake detector uses 2D templates and geometric tracking, not a SegFormer
> neural network. An active shared stake model may also include an optional
> pixel classifier. Check every proposal before confirming it, particularly
> when the stake diameter differs from the reference.

[↑ Contents](#sommaire)

## 3. Locate tillers and calibrate {#talles .nouvelle-page}

1. In the XY view, click the center of the first tiller, then click **Add a tiller**.
2. When prompted, click three distinct locations in **homogeneous watery tissue**, away from the xylem, then three locations in the **background**, outside the tissue. Stay at least two voxels away from the image boundary and avoid boundaries between materials.
3. Add the other tillers in the same way. Background and watery-tissue calibration does not need to be repeated for the other tillers.

If a support stake obscures the view, use **Redefine the stake**: mark its outline with six points on each of two widely separated XY slices, then accept the two ellipses. Check the mask in 3D. It changes the display, not the original TIFF or tracking calculations.

> **Getting comfortable with the views.** In 3D, hold the left mouse button and drag to rotate; hold the middle mouse button and drag to pan; scroll the wheel to zoom. From the home screen, **3D driving license** lets you practice on a synthetic plant.

[↑ Contents](#sommaire)

## 4. Track your first root {#suivi .nouvelle-page}

Select the tiller to which the root belongs. On an **XY slice**, choose a section where the root profile is well isolated and click **in the center of the root**. Avoid starting where two profiles touch.

Start **Track upward** (increasing Z) or **Track downward** (decreasing Z). If necessary, use the other button afterward to complete the other side from the initial click. **Pause** interrupts tracking without discarding the draft.

![Starting point for tracking in the XY slice](imagespdf/02-amorce.jpg)
{: .capture .detail}

*Figure 3 — A click at the center of the profile sets the starting point. Then choose a tracking direction in the panel.*
{: .legende}

Check the proposed path in 3D and in the XY slice.

- **Stopped too early:** on the XY slice shown when tracking stops, click the true root center to restart tracking. To resume beyond the endpoint, **Shift + left-click** the end of the pink path in 3D, move to an XY slice where the same root is clearly visible, then click its center. Check the connection.
- **Stopped too late:** **Shift + left-click** the last point to keep in 3D to display its XY slice. Click **Cut path at a point…**, then click the point on the path in the XY slice. The remainder of that branch is removed. Alternatively, activate the cut button and left-click the path directly in 3D, without Shift.

[↑ Contents](#sommaire)

## 5. Review, correct and accept {#verification .nouvelle-page}

Once the overall path looks right, **double-click the pink path in 3D** or click **Review path in slices…** to open the unrolled view. Check the centering, particularly at crossings, bends and the **orange** sections flagged by the smoothing process.

To refine the spline, specify the correct centers on **at least two different slices** in the unrolled view: click the true center on each slice, or use **Confirm displayed center** if the displayed point is already correct. Then click **Compute unrolled-path refinement** to update the path around these landmarks and recompute the slices. Check the result before accepting it.

![Draft path to inspect in slices and in 3D](imagespdf/03-verification.jpg)
{: .capture .large .compact}

*Figure 4 — Draft path: the 3D view helps reveal drift, while slices help check centering.*
{: .legende}

When the path is satisfactory, name the root (for example `R2`), then click **Accept path**. The path turns **green** and appears in the count. Repeat for the other roots.

![First accepted root in the project](imagespdf/04-validation.jpg)
{: .capture .large .compact}

*Figure 5 — Accepted path in green. The count excludes drafts.*
{: .legende}

[↑ Contents](#sommaire)

## 6. Resume work and export {#export .nouvelle-page}

Annotations and the current draft path are saved automatically. To resume, use **Browse shared data… → Open another project…** and choose `projet-racines.json` for a plant or `population.json` to return to the mosaic. If the TIFF has moved, specify its new location.

Under **Project → Export validated roots…**, choose a destination folder. The assistant creates a new export without overwriting earlier ones: **one straightened TIFF per root** and **one JSON file** containing names, associations and paths in ZYX coordinates.

Available TIFF calibration and the voxel size used are stored in each plant project. If no usable isotropic calibration is found, the assistant displays a warning and can continue with **13 µm per voxel** by default for a new project. This is an assumption to verify before comparing physical measurements.

[↑ Contents](#sommaire)

## 7. How does it work? {#methode}

**Tracking and straightening.** Starting from the click and the tiller, tracking estimates a direction and advances by proposing new centers. An encoder derived from SegFormer3D ranks candidate centers alongside geometric information. The line is then smoothed; straightening samples the source TIFF and stacks slices perpendicular to the line.

**Acquisitions at different resolutions.** The shared model using 64 × 64 patches uses a **pixel size of 17 µm**. If the TIFF has a different pixel size, small 3D blocks oriented along the root are automatically resampled to 17 µm, **during both training and inference**. The entire TIFF is not converted. If the axes have different spacings, first resample the volume to an isotropic grid.

**Improving the model.** From **Shared model…**, examples from validated paths in several populations can be combined to retrain the model. Corrections provide useful examples, but improvement is not guaranteed after every training run. To assess transfer, check results on plants not used for training.

*Reference:* Shehan Perera, Pouyan Navard and Alper Yilmaz. “[SegFormer3D: An Efficient Transformer for 3D Medical Image Segmentation](https://openaccess.thecvf.com/content/CVPR2024W/DEF-AI-MIA/html/Perera_SegFormer3D_An_Efficient_Transformer_for_3D_Medical_Image_Segmentation_CVPRW_2024_paper.html)”. *2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, IEEE, 2024.

> **To add when anatomical work begins.** Document the workflow from straightened TIFF to anatomical review, the landmarks and measurement criteria for aerenchyma, xylem, stele and diameter, and the checks and exports needed to compare populations.

[↑ Contents](#sommaire)
