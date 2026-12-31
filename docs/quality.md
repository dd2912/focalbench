# Capture and quality checks

Use one camera, one focus setting and one image size. Choose the region and error tolerance that matter for your application **before** comparing models. Reserve an independent set of images at fresh angles. If you tune against that set, collect another set for the final check.

![The FocalBench capture guide shows the proposed ChArUco placement in gold and measured corners in teal](quality.png)

## Start with better observations

After importing photos, **Photo check** updates when you check or uncheck a row. The map uses the selected working area. Teal dots show selected detections, gold dots show the current photo and dashed corner boxes have no measured crossing. Click a populated cell to cycle through its photos. **Distinct grids** counts exact copies only once. Similar poses can still belong to one group during model selection.

Mixed image sizes prevent fitting. **Keep … only** unchecks other resolutions while preserving earlier exclusions and all source files. A fit needs at least three distinct detections. **Coverage gaps** means fewer than 48 cells have points or a corner box is empty. You can still calibrate and use the guide to plan more photos.

![Photo check showing 12 sample photos with 69 occupied cells and four empty corner boxes](photo-check.png)

1. Enter the measured **Target** dimensions. A 14 × 13 checkerboard has 13 × 12 interior corners. For ChArUco, specify the marker dictionary, printed black marker side and first marker ID too.
2. Select **Capture**. Pick a camera by name, choose a resolution and save folder, then click **Start camera**. The number distinguishes feeds with the same name. Refresh the list after connecting a device, or use **Camera number…** if a name is missing. The camera opens only on request. **Replay folder** steps through local photos with automatic saving disabled.
3. Follow the arrow and match the gold outline. The first poses use approximate perspective. After three usable views, the preview attempts a quick calibration. Move the board across the image, vary its distance and tilt it about both axes. Keep it rigid, sharp and well lit.
4. Click **Save frame** or press **Space** during live capture. Each save writes an unannotated, full-resolution PNG under a unique name. **Auto-save when aligned and steady** waits for three consecutive frames with stable detection, adequate contrast, edge strength, square pitch and a distinct pose that matches the outline. With a camera estimate, possible print flex or motion also pauses auto-save. You can still save a usable, distinct view manually.
5. Choose **Import saved frames**. The selected workflow refits from the saved images. Closing without importing leaves the PNGs in the save folder.

**Prefer sharpest of 3 steady frames** appears when auto-save is on. It keeps the frame with the highest median edge strength along the weaker direction at each crossing. A tie goes to the later frame. All three must qualify in a row. Motion, a failed check or changing the goal resets the selection. **Save frame** still takes the current image. The option starts off because a stronger edge does not guarantee a more accurate camera. See the [controlled burst experiment](desktop-roadmap.md#what-we-measured).

### Balance a capture session

To resume a session, **Import** the folder, select **Capture**, and keep **Add to current images** checked. Use the same camera, focus, print and resolution. The guide starts from the checked photos. **Replay folder** by itself previews files without counting them as saved observations.

**Saved points by area** shows each quarter’s share of measured crossings. Brighter cells have more saved points. Gold dots preview the current frame. Only a save changes the counts. Click an available quarter to choose a different target.

Match the gold outline and hold still. **Partial board** allows part of the ChArUco print to extend outside the frame. Match the visible portion. Keep plain checkerboards fully visible. You can save an aligned shot even if no point lands in the extreme corner.

The guide considers sparse areas, previous poses and the expected improvement in projection precision. It favors repeat measurements near the corners and recalculates the choices after each save. When feasible it changes sides after two views on the same half.

With auto-save enabled, **Pause at coverage goal** pauses after at least 12 views cover at least 48 of 96 working-area cells, with at least 15% of measured points in each quarter. Leave it off to keep adding photos to an already balanced session. The camera stays open when auto-save pauses. Check accuracy on fresh photos with detections in each corner you care about.

### Which way should I move?

**Mirror live preview** starts on so the board follows your hand when you face the camera. Switch it off under the image to see the camera view directly. The app remembers the choice until you close it. The outline, dots, corner names, movement hints and roll angle follow the preview. Detection, calibration, saved PNGs and folder replay always use the original camera orientation.

![The mirror switch sits below the live image. A note maps the top right of the preview to the top left of the saved photo.](live-mirrored.png)

In this synthetic example the guide asks you to move **right and up** on screen. Compare the [same frame with mirroring off](live-camera.png). The instruction changes to **left and up** and the outline switches sides. Both views aim for the top left of the saved photo.

**Quality → Capture guide** projects feasible full-board placements through the fitted lens. It considers missing coverage and predicted corner uncertainty after accounting for target pose, corner weights and any fitted bend. Each proposal assumes the previous suggestions have been taken. Opening live capture from here starts with the selected pose. Open **Capture** directly to plan from your checked images, including partial ChArUco views. The estimate uses typical precision for new points. A defective print or changing focus can defeat these predictions.

The gold outline in **Quality → Capture guide** shows a suggested board placement. In live capture follow the outline and movement hints. You can review actual corner coverage afterward in **Photo check**.

If a tilted board cannot reach the corner at a readable scale, the planner tries a flatter pose. Keep a variety of tilts elsewhere. If even the flattest plan misses the box, try a higher resolution in a new session or a target with more squares. A smaller print of the same grid also shrinks its markers. You still need enough pixels per marker to decode it.

The planner builds on the information-based approach of [Peng and Sturm](https://arxiv.org/abs/1811.03264). It samples placements and scores up to 24 directions that contribute most to corner uncertainty. JSON records the modeled share in `diagnostics.guide.variance_retained`. Predicted points never enter the measured coverage or fit.

See [the capture simulation](precision.md#capture-guide-check) for the detection results and limitations on small frames.

### Check the print scale

Use **Target → Check print size**. Measure the width and height of the patterned rectangle in millimetres, excluding the paper margin. Include all the squares. Set an uncertainty for each complete length. The dialog starts at ±0.5 mm as an example. Use the accuracy of your own measurement.

![Where to measure the printed grid and how a four percent shrink changes the assumed distance](print-size.png)

For example, the default 9 × 6 grid should be 225 × 150 mm. A 216 × 144 mm print has 24 mm squares. Keeping 25 mm in the app could make a true 480 mm depth read as 500 mm while leaving the same pixel projections. **Use measured size** proposes a new square side and scales ChArUco markers in proportion. Verify the black marker width before choosing **Apply target**. If the axes disagree beyond your uncertainty, check your endpoints, the square counts and printer stretching. Reprint if needed.

The Python equivalent is `Board().measured(216, 144, uncertainty_mm=0.5)`. It returns a new board. For equal uncertainty on both measurements, dividing the sum of the lengths by the sum of the square counts minimizes the larger absolute length discrepancy. The editor checks that both dimensions still agree after rounding the pitch to 0.001 mm. Measuring the target sets the scale. Use [independent measurements](#check-a-measured-distance) to check the finished calibration.

## Read the errors

Open **Explain errors** under the photo, or **Quality → Explain errors**. The number beside an image describes that photo. The fit summary uses every included corner. The limit applies to your chosen working area. Set it to match what you need from the camera.

Read the bars across the top first. Teal means the gap is within the limit, including an exact match to the limit. Orange means it is larger. Each row gives the counts and P95 **inside your working area**. A few points can exceed the limit even when P95 is small. Check the individual corner regions too. **Inspect worst in area** goes to the largest fitted miss in the region named in the advice. **Largest miss** in the examples below covers the entire sensor.

**Fitted photos** were used to estimate the camera. **New photos** keep the lens fixed but use the points in each new photo to locate the board. **Separate corners** use other points to locate the board. A small or partially visible board may supply too few points for this last check. Compare the denominators. The JSON fields `points`, `points_over_limit` and `tolerance_px` appear under `support` and, when available, `crossfit_support` in validation results.

| The app shows | What it means | What to do |
| --- | --- | --- |
| Median 0.20 px | Half of the measured corners are within one fifth of a pixel of the prediction. | Compare with P95 to see how far the larger misses extend. |
| RMS much higher than the median | Squaring the distances gives a few large misses extra influence. | Click a tall bar or **Inspect largest miss**. Check focus, motion and corner indexing. |
| 95% within 0.80 px | About one in twenty misses is larger. A small region can still be much worse. | Inspect the error map, including the number of points behind a large value. |
| Small fit RMS, poor new photos | The fitted views may be too similar, the print may have changed or the lens may fit noise. | Vary the poses and check the camera settings. Compare a simpler lens. |
| Good new photos, poor separate corners | Using all corners to place the board can hide a local prediction error. | Open **Inspect flagged area**, look at the actual point and repeat the view. |
| Large peak shift | Changing the photos used to calibrate changes the predicted pixel position. | Check the stability map and add distinct views in the unstable areas. |
| Unchecked or striped area | The app lacks a measurement or a reliable inverse there. | Get measured corners into that area. A blank cell cannot pass a check. |

The diagram uses one magnification for three real examples. Switch from **Largest miss** to **Near median** or **Near P95**. A percentile may fall between measured values, so each example uses the nearest actual corner. The orange ring marks the prediction and the teal dot marks the detection. The dotted legs show the horizontal and vertical components. The straight line gives their combined length.

### Inspect a corner

Choose **Inspect this corner** or **Inspect largest miss** to center a measurement on its photo. You can also select **Original** and combine **Corners**, **IDs**, **Residuals** and **Error colors**. Residuals and error colors appear on photos used in the fit. Press **F11** or the expand button for full screen. **Esc** returns to the workspace.

The orange line runs **from predicted to detected**. The dot stays on the detection. **Error scale** moves the orange ring away from the dot so you can see a tiny miss. At **1×** the ring marks the actual prediction. At **100×**, a 0.05 px miss spans 5 image pixels. Zooming the photo to 200% makes that line 10 pixels long on screen. The measured error stays 0.05 px.

Hover over a dot to see the original pixels and both positions without the extra error magnification. Δx and Δy are detected minus predicted, positive to the right and down. The error is their combined distance. In this example the detection is slightly left of the prediction and about 0.22 px below it.

![A selected corner with a 100× residual and a magnifier showing the measured and predicted positions](corner-inspection.png)

**Auto** picks one multiplier for the run so the 95th percentile error spans about 4% of the shorter image side, within the 1× to 500× range. Drag the slider or type a multiplier to override it. **Error colors** shades detections from cyan at zero to red at or above the 95th percentile. Repeated lines pointing the same way in the same sensor area deserve a closer look. The area average gives one vote to each distinct pose group.

### Possible print flex or motion

The guide lists suspect photos in order of decreasing separate-corner RMS. **Inspect photo** keeps the selection unchanged. With the lens fixed, an extra pose-and-shape fit on alternating corners predicts the remaining corners, then swaps roles. A warning needs at least eight points per half, a rigid RMS above both 0.25 px and your tolerance on each half, and improvements of at least 25% and 0.10 px in both directions. This diagnostic allows a shape scale of 2% of the longer board dimension.

The two values show the same photo under the rigid and flexible assumptions. They do not change the reported camera fit. Camera model errors, motion and a misplaced detection can mimic a bend. Mount the entire sheet on a rigid backing, wait for it to stop moving and repeat the pose. Avoid deleting difficult views just to lower RMS.

### Recovered corners

Checkerboard detection checks the order and spacing of the grid. A crossed cell, a large jump in spacing or an abrupt turn triggers a second detector. If both attempts look inconsistent the photo is skipped. A complete corner count alone can conceal a skipped grid line.

For small ChArUco boards first try moving closer. For existing images, **Retry small markers** below the photo list enables **Lens → Measurements → Recover small markers**. The CLI option is `--recover-markers`. Retrying clears the current fit and keeps manually excluded photos unchecked. **Review recovered photos** cycles through the amber rows and zooms to each grid. Check that each dot is on a real crossing and calibrate again. Double-click to reset the zoom.

Recovery only runs on detections with fewer than six corners. It needs a recognizable marker to locate the crop. It decodes a sharpened enlargement, checks at least three unique marker IDs against the layout and tests dark and light quadrants in the original pixels. Opposite intensities around each crossing refine its center once on the native image, even with `--refine`. The projection check cannot create observations. Clear detections are unchanged. The [METRIC checks](precision.md#real-robot-check) give measured examples and limitations.

## Compare two runs

**Quality → Compare runs** lets you test a change to the fit or the training set. **Lens comparison** instead uses folds within the training set to suggest a model.

Try this from the project root after [installing from source](../README.md#run-the-sample).

```sh
focalbench gui --mode professional --demo
```

1. Open **Quality → Compare runs → Pin current as baseline**. The initial pinhole fit estimates k3. This is run A.
2. Select **Edit lens settings**, uncheck **k3** under **Estimated parameters**, apply the settings and select **Calibrate**. This fixes k3 at zero for run B.
3. Return to **Quality → Compare runs**. Click **Test both on sample**. On OpenCV 4.14 the two training errors are close, about 0.0451 and 0.0457 px RMS. On 314 corners from eight new photos, A scores 0.0890 px and B scores 0.1100 px RMS. A positive change means higher error in B. Deltas use unrounded values.
4. Pick a row, then use **Inspect A** and **Inspect B** to see the same corner on each version of the photo. The app picks the point where error magnitude changed most. Try **Separate corners** to check each prediction using other points for the board pose. The photo inspector shows the whole photo, while the comparison table summarizes B's working area.
5. Select **Guide to peak** or click the map to plan another observation. The map aligns baseline rays to the current camera with one rotation over shared valid directions. It shows disagreement in B's pixels at 40 × 30 sample locations. Stripes indicate missing rays. The map alone cannot identify the more accurate run.

![Two pinhole runs differ most in their corner predictions](compare-runs.png)

For your own data, keep the same camera, focus, resolution and print. Pin A before adding photos or changing settings. **Test both…** detects the check images once with the current marker recovery setting. Both runs use the original measurements and their own frozen lens and shared print shape. Detections used or automatically filtered by either fit are excluded from both tests. Similar poses can still give weak evidence. The table pools only corners scored by both runs, sorts photos by the absolute change in RMS and shows how many were usable. Hover over the count for skipped photos. **Save JSON** records both validation reports, the paired scores and the ray map when available.

The comparison stays separate from the current camera's validation. Keep fresh photos for a final **Validate photos** check after tuning. A new fit clears the paired scores. The baseline stays in memory while editing this project and clears on a new image set, opening a project, changing targets or closing the app.

### Inspect the correction

After calibration click **Split view** above the photo. Drag the divider or use the left and right arrow keys. Both sides share zoom and pan. Double-click to reset. Look for lines near the edges that still curve after correction. The right side uses the same mapping as the undistorted PNG export. Choose **Original** to restore your overlays in sensor coordinates.

![A divider compares the original photo with its undistorted version](split-view.png)

## Compare models fairly

**Automatic** compares pinhole with k3 fixed or free, fisheye and rational lenses. **Precision** also tests smooth local corrections and a fixed target shape. **Research** adds the pinhole spline with fixed k3 and the stereographic spline with free k3 to the comparison and keeps your chosen fit active. **Professional** lets you run a comparison on demand. **Fit selected model** switches to a manual fit on the checked images.

- The default four folds keep poses within 1.2% RMS displacement of the image diagonal together, including chains of similar photos. **Session folders and poses** also keeps each folder together. Lens comparison needs at least four groups and six usable photos, or five photos for Precision. Every fold must leave at least three training views. If selection fails, Automatic warns and attempts a pinhole fit with k3 fixed.
- Each candidate screens only its training portion. An unusually large per-view RMS must exceed a robust cutoff. Filtering preserves unique grid cells and corner boxes, removes at most 20% of the views and never deletes a file. Disable it under **Lens → Quality checks**.
- Each held-out pose is fitted with the camera fixed. RMS and P95 use all original detector coordinates for every candidate. Corner shift is the largest corner RMS displacement on a 20 × 20 working-area grid across refits. Each refit is aligned to the first fold with a single rotation. Hover over **Corner boxes** to see how many training points reached each box.
- Use **Lens → Measurements** to test adaptive subpixel refinement, gradient-based directional weights and shared or per-photo bow. Refinement uses local intensity symmetry for ChArUco and an adaptive OpenCV window for checkerboards. When the data is available, **Advanced** shows **Refinement** and **Corner weights** below the photo. Purple squares show the starting points of magnified refinement shifts. Longer ellipse axes indicate weaker gradients. Hover for the weak and strong edge strengths. Glare and clipping can make these relative precision estimates misleading.

This is an independent implementation informed by [Hu’s preprint on held-out model selection](https://arxiv.org/abs/2609.10082), [Hagemann et al. on target deformation](https://arxiv.org/abs/2110.07322) and [Schöps et al. on flexible camera models](https://arxiv.org/abs/1912.02908). See [the model equations](calibration.md) for the specific parameterization and assumptions.

### How Automatic decides

1. Reject failed folds, suspect geometry and unverified inverses. Start from the lowest pooled RMS among the remaining models. The normal tie margin is the larger of 1% or 0.001 px.
2. If either model missed a corner box in any training fold, compare their paired fold RMS differences. The margin can widen to twice the sample standard deviation of those differences divided by the square root of the fold count, capped at 5% of the best RMS. This allows a small trade for stability when corner predictions depend on extrapolation. Folds share training observations, so this is a heuristic. If the best RMS meets the tolerance, a competitor above it cannot win.
3. Among comparable fits, prefer those within the tolerance for pooled RMS, working-area P95, measured corner P95s and corner shift. If none pass, retain a **Provisional** result with the failed checks. Missing working-area measurements also trigger review. Missing individual boxes remain unknown in the coverage checklist.
4. Keep shifts within 1.5 times the lowest remaining shift, with a 0.02 px floor. Prefer the simpler model within the normal tie margin of the lowest remaining RMS.

Select a rejected row to see the failed fold or threshold. The CLI prints these reasons too. Automatic JSON records the decision under `diagnostics.selection`, including `review_required`, `review_reason` and each candidate’s measurements. A suggestion still needs independent validation.

### What Precision adds

- Ordinarily, seven lens configurations are fitted to both a flat board and a shared bend. A square checkerboard can swap axes, so the shared alternative is a single bow. Precision tests a bend only against the **same** successful flat lens. It must lower pooled error, improve at least three quarters of folds and lower separate-corner RMS across all held-out photos.
- A small training split can limit the grid size. Precision then adds two low-order pinholes and a fisheye with k3 and k4 fixed. Below 24 occupied full-sensor cells it skips local splines and uses a [soft sensor prior](calibration.md#what-the-fit-measures) on the two low-order lenses. The result stays provisional. Manual fits can turn this preference off.
- Missing training corner boxes, a large bend, inadequate tilt or missing separate-corner checks require review. A failed final refit or inverse check triggers another selection from the remaining candidates. With too few independent poses, the app may compare two halves of the corners within each photo for gross projection mismatch. That fallback always needs new poses.
- An inner comparison helps choose the lens. Measure generalization on photos that never participated in the selection. See the [public comparisons](precision.md) for outer splits, reference software and known failures.

## Interpret the maps

Set **Lens → Quality checks** to a working region and pixel tolerance. The CLI accepts normalized left, top, right and bottom bounds, for example `--region 0.1 0.1 0.9 0.9 --tolerance-px 0.3`. These controls change the evaluation region and guide. The detector still reads full-resolution images.

The **Stability map** selector offers three ways to inspect the same 40 × 30 grid. You can also jump directly from **Uncertainty → Open uncertainty map** in the image workspace. Gray stripes mark unavailable values. Hover for a measurement and the number of training points in the surrounding coverage cell.

- **Stability** shows how much predictions move across resampled fits. The middle of the color scale is your tolerance.
- **Projection uncertainty** shows the longer one-standard-deviation axis for a fixed camera ray at each sensor location. The color scale spans this map's range. Gold stripes mark predictions affected by at least one spline coefficient with zero direct influence on all fitted observations. A low estimate in such an area may reflect smoothing. Even unstriped cells can be poorly constrained.
- **Model disagreement** uses **Compare rays** to refit other eligible candidates on the same retained photos. Run **Compare lenses** first if needed. Each comparison aligns directions with one rotation and measures the shift in the active camera's pixels. The map shows the largest shift among successful alternatives. A missing ray in any of those fits leaves that cell blank. JSON records the compared models, failures and map under `diagnostics.disagreement`. The active camera stays fixed.

Click any cell in these maps or a point-count map to see the nearest predicted crossing among the proposed views. **Guide me to the peak** selects the highest available value. The white ring marks the requested cell center. Check the displayed distance before choosing **Open live capture**. The selected pose may only reach a nearby location. Validation error maps still open the measured photo when you click an occupied cell.

![Projection uncertainty on the sample photos, with the highest estimates near the corners](uncertainty.png)

| View | How to read it |
| --- | --- |
| Coverage | A 12 × 8 grid counts measured points. Each corner box spans the outer 10% in both axes. Hover over validation error for each cell’s P95 and sample count. Click an occupied check cell to inspect its largest miss. Empty cells are unknown. |
| Stability map | Refit groups of images sampled with replacement. At each of 40 × 30 locations, show the 95th percentile of ray displacement in reference pixels after aligning the cameras by a rotation. Hover for values. Stripes mean the location lacked a reliable ray in at least one otherwise usable fit. |
| Validate photos | Fit only a pose on each independent image. The disjoint check fits alternate corners and predicts the rest, then swaps the sets. Adaptive RMS is secondary. |
| View checks | Review missing training or validation coverage, repeated poses, insufficient checks, solver warnings, tolerance violations and unsuccessful resamples. |

Automatic and Precision use 60 seeded resamples by default. Use 300 or more to investigate the tail. Resampling holds the lens choice and original pool of selected images fixed. The map measures sensitivity to photo selection. Shared bias can persist in every refit, as discussed in [Hagemann et al. on calibration uncertainty](https://arxiv.org/abs/2107.13484).

**Similar photos stay together.** A burst of nearly identical frames can make the estimate look more repeatable than it is. FocalBench uses the same groups as lens comparison. Each draw includes all the photos in a group. With `--group-by folder`, a session stays together too. With one photo per group this is ordinary whole-photo resampling. With only one group the app asks for more data. This [cluster bootstrap](https://journal.r-project.org/articles/RJ-2023-015/) assumes the groups can vary independently. It cannot establish that they do. The JSON reports the group sizes, failed refits and missing locations.

In a repeatability check on the twelve sample photos, the fixed-k3 pinhole fit gave 0.442 px peak shift over 120 resamples (seed 117). Counting four copies of each photo independently reduced the estimate to 0.163 px without adding a single new view. Resampling the twelve groups with all copies together gave 0.442 px. The [regression test](../tests/test_quality.py) also checks this property with a known simulated camera.

![Sample separate-corner validation map with point counts and peak errors](validation-map.png)

![The largest error in a selected region with separate measured and predicted positions](validation-photo.png)

The pixel checklist asks for at least 48 occupied cells and all four corner boxes in both sets, at least three distinct external poses, a disjoint check, and a usable resampling result. It checks overall and corner P95 in the working region for fitted photos, new photos and separate corners. A failed corner can trigger review even if the overall P95 looks good. It also checks peak shift against your tolerance. The thresholds are practical screening rules. A pass cannot certify physical accuracy.

## Check a measured distance

Choose **Check distance**. Use a separate, flat, dimensionally verified board. Measure the distance between two identifiable interior corner IDs independently. Supply its uncertainty and an optional absolute error limit. Prefer ChArUco when the orientation matters. The two endpoints are excluded from pose fitting. At least four other non-collinear anchors must be visible.

For example, if the measured length is 111.81 mm, the reference uncertainty is ±0.02 mm and your limit is 0.15 mm, run

```sh
focalbench validate camera.json check-images --board-project check.focal.json \
  --span 9 29 --distance-mm 111.81 --uncertainty-mm 0.02 --tolerance-mm 0.15 \
  -o distance-check.json
```

The report intersects endpoint rays with the fitted plane and records image position, depth, signed error, RMS and worst absolute error. The worst error plus reference uncertainty must fit within the limit. Verify the anchor spacing separately because it sets the plane scale. Repeat at different depths and image locations. This is a planar check. Applications that require full 3D accuracy need appropriate independent 3D references, as explored by [Ruppel et al.](https://arxiv.org/abs/2608.05066).

## Reproduce the Bouguet check

Get the 20 original TIFFs and the five additional images from [Bouguet’s first calibration example](https://robots.stanford.edu/cs223b04/JeanYvesCalib/htmls/example.html). Put Image1–20 in `captures/bouguet/calibration/` and Image21–25 in `captures/bouguet/validation/`. Run from the repository root with the virtual environment active.

```sh
mkdir -p results/check
focalbench calibrate captures/bouguet/calibration/Image{1..20}.tif \
  --kind checkerboard --columns 14 --rows 13 --square-mm 30 \
  --mode automatic --bootstrap 300 -o results/check/automatic.json
focalbench calibrate captures/bouguet/calibration/Image{1..20}.tif \
  --kind checkerboard --columns 14 --rows 13 --square-mm 30 \
  --mode precision --bootstrap 300 -o results/check/precision.json
focalbench calibrate captures/bouguet/calibration/Image{1..20}.tif \
  --kind checkerboard --columns 14 --rows 13 --square-mm 30 \
  --mode research --model spline --fix k3 --bootstrap 300 -o results/check/spline.json
for model in automatic precision spline; do
  focalbench validate "results/check/$model.json" captures/bouguet/validation \
    -o "results/check/$model-validation.json"
done
```

Use Bash or Zsh for the numeric filename expansion. The order matters for seeded splits and resampling. OpenCV 4.14 detected 19 training views (2,964 corners) and four check views (624 corners), skipping Image18 and Image23. The fits used seed 117 and completed 300 resamples.

| Method | Train RMS | Four-fold RMS | Separate RMS | Disjoint RMS | Peak P95 shift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Automatic, fixed k3 | 0.2339 | 0.2370 | 0.2449 | 0.2817 | 1.279 |
| Precision, stereographic spline with fixed k3 | 0.2240 | 0.2306 | 0.2369 | 0.2745 | 1.192 |
| Research, spline with fixed k3 | 0.2240 | 0.2305 | 0.2369 | 0.2745 | 1.426 |
| Same spline, `--smoothing 10` | 0.2288 | 0.2334 | 0.2402 | 0.2775 | 1.354 |
| Same spline, `--spline-cells 8 --smoothing 3` | 0.2237 | 0.2304 | 0.2371 | 0.2747 | 1.318 |

All values are pixels. Separate RMS uses the new photos. Disjoint RMS also separates pose-fitting and check corners. P95 on the new photos improved from 0.4691 to 0.4518 px with Precision, while the separate-corner P95 was still 0.5485 px. The finer Research grid triggered sparse coverage warnings in 11 of 300 refits. No check points reached any outer corner box and only one training point reached one box. Both automated choices remain provisional. Prioritize better edge observations over extra coefficients.

## Test against known geometry

```sh
focalbench benchmark --trials 20 --seed 117 --noise-px 0.12 \
  --bow-mm 0.5 --variation-mm 0.15 --ripple-px 0.45 -o simulation.json
```

The estimators use the same simulated observations in each trial. When any deformation is nonzero, the benchmark adds a flat control with identical poses, lens ripple, visible corner IDs, noise draws and weights. The desktop shows the two targets on separate tabs. JSON keeps the requested case in `methods` and the matched control in `flat_control.methods`. Add `--include-selection` to benchmark Automatic and Precision. See the [3D simulation](precision.md#known-geometry) for a paired reconstruction experiment.

The simulator samples 1,200 ideal rays on a 40 × 30 grid. After aligning the recovered rays with one rotation, it measures reprojection RMS in pixels and the angle between each pair of rays in degrees. The mean and 95th percentile are reported over the grid and separately over the 48 samples in the four corner boxes. Summary values are medians of successful trial statistics. The simulator supplies known noise weights and bypasses image detection.

With the command above, all 20 trials completed for every estimator. The weighted per-view bow fit with the pinhole spline produced mean / P95 errors of 0.01792° / 0.03152° on deformed boards and 0.01450° / 0.02655° on matched flat boards. Corner P95 was 0.04149° and 0.03472° respectively. These results describe this synthetic setup only.

## Repeat the seven-camera comparison

This historical table gives pooled held-out reprojection RMS in pixels on identical four-fold splits from `b80ee99` to `e3abc32`. All runs used the full image, flat targets, seed 117 and OpenCV 4.14.0. The last four columns compare the two spline projections at matching k3 settings with six long-side intervals and smoothing 1. See [Precision results](precision.md) for the newer comparisons.

| Camera | Views | Automatic before | Automatic e3abc32 | Pinhole spline fixed | Stereographic fixed | Pinhole spline free | Stereographic free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Samyang | 84 | 27.8260 | 0.5314 | 19.8731 | 0.5439 | Inverse failed | 0.4966 |
| ROS left | 12 | 0.3925 | 0.2090 | 0.2143 | 0.1929 | 0.2739 | 0.2304 |
| ROS right | 12 | 0.1886 | 0.1886 | 0.1867 | 0.1829 | 0.1847 | 0.1843 |
| OpenCalib front | 22 | 0.2666 | 0.2673 | 0.2554 | 0.2553 | 0.2467 | 0.2464 |
| OpenCV left | 11 | 0.2621 | 0.2621 | 0.2637 | 0.2636 | 0.2636 | 0.2639 |
| OpenCV right | 11 | 0.2582 | 0.2563 | 0.2594 | 0.2600 | 0.2599 | 0.2598 |
| Bouguet | 23 | 0.2379 | 0.2379 | 0.2302 | 0.2302 | 0.2302 | 0.2302 |

Automatic selected fisheye on every Samyang split. Manual fisheye gave 0.5313 px. Using alternating corners to estimate each held-out pose and the rest to check error, Automatic went from 28.6869 to 0.5412 px on Samyang and from 0.4042 to 0.2172 px on ROS left. On the third ROS left split, fisheye’s inner RMS of 0.2116 px narrowly beat fixed-k3 pinhole’s 0.2161 px, but its corner shift was 50.80 versus 6.35 px. No training fold reached a corner box. The steadier pinhole reduced outer RMS on that split from 0.6952 to 0.2042 px.

All four Samyang choices still needed review at the default 0.5 px tolerance. The free-k3 pinhole spline failed inversion on held-out Samyang points, so it has no pooled score. The small OpenCalib regression and the different effects of k3 illustrate why these development sets cannot establish a universal ranking or physical 3D accuracy.

Download only the sets you want to run. Keep original filenames and use the following paths under `captures/`.

| Script argument | Source and files |
| --- | --- |
| `samyang` | Save [published mrgingham corners](https://mrcal.secretsauce.net/docs-3.0/external/2022-11-05--dtla-overpass--samyang--alpha7/2-f22-infinity/corners.vnl) as `comparison/mrcal/corners.vnl`. This bypasses detection and uses all 16,464 points with equal weights. |
| `ros-left`, `ros-right` | From the [ROS archive](http://download.ros.org/data/camera_calibration/camera_calibration.tar.gz), copy the wide left and right PGM files numbered 0003–0014 to `comparison/ros/`. |
| `opencalib` | Copy [OpenCalib](https://github.com/PJLab-ADG/SensorsCalibration/tree/master/camera_intrinsic/intrinsic_calib/data) files 2.png–23.png to `comparison/opencalib/`. |
| `opencv-left`, `opencv-right` | Copy the [OpenCV stereo samples](https://github.com/opencv/opencv/tree/4.x/samples/data) left and right JPEGs 01–09 and 11–14 to `comparison/opencv/`. |
| `bouguet` | Use the two directories from [the Bouguet check](#reproduce-the-bouguet-check). Here all usable photos rotate through the outer folds. |

Run from the repository root with the package installed. For each camera the script assigns distinct pose groups round-robin to four outer folds in input order. Automatic chooses its lens using only the training portion of each split. The output lists held-out filenames and the inner decisions. Use a fresh output filename on each run.

```sh
mkdir -p results/check
python scripts/check_selection.py samyang -o results/check/samyang.json
python scripts/check_selection.py samyang --method fisheye
python scripts/check_selection.py ros-left -o results/check/ros-left.json
for model in spline stereographic; do
  python scripts/check_selection.py ros-left --method "$model" --fix-k3
  python scripts/check_selection.py ros-left --method "$model" --no-fix-k3
done
```
