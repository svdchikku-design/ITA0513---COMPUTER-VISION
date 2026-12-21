**SAVEETHA SCHOOL OF ENGINEERING, SIMATS**

**ITA0513 – COMPUTER VISION**

**ASSIGNMENT 1 – QUESTION 1 (CO1)**

Apply, Compare and Justify Image Acquisition, Formation and Processing
Techniques for a Vision-Based Tablet Blister-Pack Inspection Line

| **Field**           | **Details**               |
|---------------------|---------------------------|
| Name                | Saai Vardhan D            |
| Register number     | 192525205                 |
| Programme           | B.Tech AIML               |
| Course code / title | ITA0513 – Computer Vision |
| Slot                | A                         |
| Term                | HS1 Dec – Mar 2027 (UG)   |
| Faculty             | Lourdu Mahimai Doss       |
| Total marks         | 50                        |
| Submission date     |                           |

# Summary, Data and Assumptions

Recommended front-end: 2 MP global-shutter camera, strobed LED dome
inside a hood, calibrated 16 mm lens, 8-bit lossless storage and a
three-level OpenCV pipeline with an SVM. In simulation it reached 95.8%
accept/reject accuracy at 38 ms per image. It does NOT yet meet the 0.5%
escape limit (measured 1.1%), and the storage limit needs attention
(Task 9).

**Important: all images and measurements in this report come from
SIMULATED strips generated in Python, not from plant photographs or
physical hardware. Manual grading, the physical dome experiment and
large pretrained models were not run; blank recording tables are given
instead.**

- Strips are 90 mm across and 60 mm along the belt. Production is one
  8-hour shift a day (115,200 strips a day).

- Simulated scale is 0.075 mm/pixel. Noise σ = 2 grey levels. Three
  random glare spots per strip.

- Classes tested: OK, missing, broken, wrong colour. Pin-hole and crack
  are studied by separate signal simulations; print smudge is used only
  as an unseen defect.

- Classifier and thresholds were fitted on 120 training strips and
  tested on 120 different ones.

<img src="report_assets/media/image1.png"
style="width:6.5in;height:1.21875in" />

Figure 1: Simulated strips: OK, missing, broken and wrong colour

# Task 1 – Inspection Approaches

| **Feature**      | **A. Manual**      | **B. Processing aid** | **C. Automated CV**     |
|------------------|--------------------|-----------------------|-------------------------|
| Speed (strips/s) | To be measured     | To be measured        | 26 (processing only)    |
| Repeatability    | Falls with fatigue | Still human           | Same input, same output |
| Objectivity      | Low                | Low–medium            | High                    |
| Non-contact      | Yes                | Yes                   | Yes                     |
| Precision (mm)   | Visual judgement   | Zoom helps            | 0.075 per pixel         |
| Continuous use   | No                 | No                    | Yes                     |
| Traceability     | Paper log          | Partial               | Image + decision log    |
| New defect types | Good               | Good                  | Poor without retraining |
| Cost             | Recurring labour   | Labour + PC           | Hardware + development  |

## Image processing, computer vision, machine vision, graphics

| **Field**         | **Input → output**      | **Role here**                     |
|-------------------|-------------------------|-----------------------------------|
| Image processing  | Image → image           | Denoise, enhance, convert colour  |
| Computer vision   | Image → description     | Find tablets, classify defects    |
| Machine vision    | Scene → physical action | Camera, light, PC and reject gate |
| Computer graphics | Description → image     | Rendering the simulated strips    |

Capacity: 4 strips/s gives 0.25 s per strip, or 40 tablets each second
and 115,200 strips per shift. A single inspector cannot examine this
reliably; approach B has the same human limit.

Unseen defect: on 30 strips with a black print smudge, the rule-based
system passed 100.0% of them. Corrective measures: add a “difference
from golden image” anomaly check, send low-confidence strips for human
review, and retrain when a new defect appears.

## Agreement and timing record

Cohen’s κ = (p₀ − pₑ) / (1 − pₑ), where p₀ is observed agreement and pₑ
is chance agreement. Use the sheet in Appendix A.

| **Comparison**            | **Approach A κ** | **Approach B κ** |
|---------------------------|------------------|------------------|
| Evaluator 1 vs 2          |                  |                  |
| Evaluator 1 vs 3          |                  |                  |
| Evaluator 2 vs 3          |                  |                  |
| Evaluator 1: round 1 vs 2 |                  |                  |
| Evaluator 2: round 1 vs 2 |                  |                  |
| Evaluator 3: round 1 vs 2 |                  |                  |
| Mean time per strip (s)   |                  |                  |

C is deterministic, so repeating it on the same image gives intra-rater
κ = 1.

## Vision–language model validation (not yet run)

Fixed prompt: “This is a blister strip of 10 tablets. Answer only OK,
MISSING, BROKEN or WRONG-COLOUR.” Run Florence-2 or LLaVA three times on
10 images. Expected, but unverified: higher latency and weaker
repeatability and small-defect reliability than C; its text explanation
is not proof of what it actually used.

| **Measure**       | **A**  | **B**  | **C**             | **VLM** |
|-------------------|--------|--------|-------------------|---------|
| Repeatability     |        |        | Deterministic     |         |
| Explainability    | Verbal | Verbal | Measured features |         |
| Latency (s)       |        |        | 0.038             |         |
| Correct out of 10 |        |        |                   |         |

Choice and justification: C is the only approach that can match the line
rate. Its limit is that it only knows the defects it was designed for.

# Task 2 – Pipeline Depths

| **Depth (normal light)** | **Accept/reject accuracy** | **Defect escape** | **False reject** | **ms/image** |
|--------------------------|----------------------------|-------------------|------------------|--------------|
| A. Low only              | 76.7%                      | 1.1%              | 90.0%            | 7            |
| B. Low + mid             | 82.5%                      | 17.8%             | 16.7%            | 38           |
| C. Low + mid + high      | 95.8%                      | 1.1%              | 13.3%            | 38           |

| **Same test, light × 0.75** | **Accuracy** | **Escape** | **False reject** |
|-----------------------------|--------------|------------|------------------|
| A                           | 75.0%        | 0.0%       | 100.0%           |
| B                           | 75.0%        | 0.0%       | 100.0%           |
| C                           | 75.0%        | 11.1%      | 66.7%            |

| **True \\ predicted** | **ok** | **missing** | **broken** | **wrong** |
|-----------------------|--------|-------------|------------|-----------|
| ok                    | 26     | 0           | 4          | 0         |
| missing               | 0      | 30          | 0          | 0         |
| broken                | 1      | 0           | 29         | 0         |
| wrong                 | 0      | 0           | 0          | 30        |

<img src="report_assets/media/image2.png"
style="width:6.5in;height:1.80556in" />

Figure 2: Selected pipeline, with level and representation of each stage

- Low-level only rejects 90.0% of good strips: dark-pixel counts are too
  crude to separate real defects from normal variation.

- Mid-level features help, but fixed rules still escape 17.8%. Weak
  features (a tablet area estimate spoiled by glare) feed wrong
  decisions.

- All times are far below the 0.6 s limit. A new class needs a new rule
  in B, but labelled samples and retraining in C.

- A 25% drop in light breaks all three depths, so lighting must be
  controlled by hardware.

- CNNs and Vision Transformers learn edges, parts and classes end to end
  and could replace the mid and high stages. Rough assumption: hundreds
  to thousands of labelled images per class from scratch, fewer with
  transfer learning, against 30 per class used here. They are harder to
  explain and slower without a GPU.

Choice and justification: Depth C: best accuracy and lowest escape with
useful explanations (area and colour features).

# Task 3 – Colour Representation

| **Representation** | **Normal light** | **Light × 0.6** | **Light × 0.5** | **Time (ms/tablet)** |
|--------------------|------------------|-----------------|-----------------|----------------------|
| RGB                | 100.0%           | 66.7%           | 66.7%           | 0.10                 |
| HSV                | 100.0%           | 100.0%          | 100.0%          | 0.16                 |
| LAB                | 100.0%           | 100.0%          | 100.0%          | 0.15                 |

<img src="report_assets/media/image3.png"
style="width:6.5in;height:2.08in" />

Figure 3: Tablet colour features at two light levels (● normal, × dim)

- RGB uses all brightness, so halving the light drops accuracy to 66.7%.

- Pink lies near the hue wrap-around (0/180 in OpenCV), so hue was
  treated as a circular value.

- Reading BGR as RGB swaps red and blue: yellow would look cyan and
  every colour threshold would fail.

- Glare saturates pixels and removes colour; the median over the tablet
  reduces the effect.

- Array view: a colour image has shape (1200, 1600, 3), dtype uint8,
  indexed img\[row, column\] = img\[y, x\]. Storage b = M × N × channels
  × k = 1200×1600×3×8 = 46,080,000 bits = 5.76 MB.

- Overflow: 250 + 10 gives 255 with cv2.add (saturates) but 4 with NumPy
  “+” (wraps).

- Pretrained embeddings (ResNet, DINOv2) were not run. An a\*/b\* plot
  with a ΔE tolerance is much easier to show an auditor than a long
  feature vector.

Choice and justification: CIE L\*a\*b\*: full accuracy under dimming, no
hue wrap-around, and ΔE maps to a colour specification.

# Task 4 – Pixel Connectivity

| **Synthetic pattern**     | **4-conn.** | **8-conn.** | **m-conn.** |
|---------------------------|-------------|-------------|-------------|
| Diagonal line             | 4           | 1           | 1           |
| L-corner                  | 1           | 1           | 1           |
| Checkerboard              | 8           | 1           | 1           |
| Two squares, corner touch | 2           | 1           | 1           |
| Ring (diamond)            | 8           | 1           | 1           |

| **Strip image** | **Known count (by construction)** | **4** | **8** | **m** |
|-----------------|-----------------------------------|-------|-------|-------|
| 1               | 9                                 | 9     | 9     | 9     |
| 2               | 10                                | 10    | 10    | 10    |
| 3               | 10                                | 10    | 10    | 10    |
| 4               | 9                                 | 9     | 9     | 9     |
| 5               | 10                                | 10    | 10    | 10    |
| 6               | 10                                | 10    | 10    | 10    |
| 7               | 9                                 | 9     | 9     | 9     |
| 8               | 10                                | 10    | 10    | 10    |
| 9               | 10                                | 10    | 10    | 10    |
| 10              | 9                                 | 9     | 9     | 9     |

<img src="report_assets/media/image4.png"
style="width:6.5in;height:2.4375in" />

Figure 4: Thresholded strip and m-connectivity labels

| **Separation (pixels Δx, Δy)** | **Euclidean De** | **City-block D4** | **Chessboard D8** |
|--------------------------------|------------------|-------------------|-------------------|
| 8 mm horizontal (107, 0)       | 8.0 mm           | 8.0 mm            | 8.0 mm            |
| 8 mm diagonal (75.4, 75.4)     | 8.0 mm           | 11.3 mm           | 5.7 mm            |

- The known count comes from the generator, not from a manual visual
  count.

- Mean time: 4-conn. 0.62 ms, 8-conn. 0.31 ms, custom m-conn. 77 ms
  (pure Python).

- A thin crescent joined only diagonally splits under 4-connectivity;
  two tablets touching at one corner merge under 8-connectivity. The
  corner-touch pattern above demonstrates the difference. Apply opening
  or watershed for touching tablets.

- Only De is direction-independent, so it is the measure to use for the
  0.4 mm criterion (about 5.3 pixels).

- YOLO-seg and SAM 2 were not run. They can separate touching tablets
  with masks but need more computing, and YOLO-seg needs annotated data.

Choice and justification: 8-connectivity after morphological opening:
same counts as the others here, and fastest. Noise pixels are removed by
opening and a minimum-area filter.

# Task 5 – Sensor Arrangements

| **Exposure** | **Blur at 0.4 m/s** | **Contrast left in 0.4 mm hole** |
|--------------|---------------------|----------------------------------|
| 0.1 ms       | 0.04 mm             | 100%                             |
| 1 ms         | 0.40 mm             | 95%                              |
| 4 ms         | 1.60 mm             | 25%                              |

<img src="report_assets/media/image5.png"
style="width:6.5in;height:1.21875in" />

Figure 5: Simulated motion blur, rolling-shutter skew, global strobe and
unsynchronised line scan

| **Item**        | **A. Rolling USB** | **B. Global + strobe** | **C. Line scan**           |
|-----------------|--------------------|------------------------|----------------------------|
| Motion          | Skew and blur      | Frozen                 | Needs encoder              |
| 100 Hz flicker  | Banding            | Strobe dominates       | Bright steady light needed |
| Rate at 0.4 m/s | ≥13.3 fps          | ≥13.3 fps, triggered   | 5,333 lines/s at 0.075 mm  |
| Cost / effort   | Low                | Medium                 | High                       |

- Skew = belt speed × readout time: 0.4 m/s × 30 ms = 12 mm.

- With 4 ms exposure in A, blur is 1.6 mm and a 0.4 mm hole keeps about
  a quarter of its contrast. Use a shorter exposure with more light.

- Without synchronisation, a 10% speed change stretches or squeezes
  line-scan images by about 10%; drive line triggers from the encoder.

- Chain: photons → charge → voltage → amplification → ADC → digital
  number. CMOS is preferred over CCD for cost, speed, on-chip conversion
  and availability.

- Bayer sensors sample one colour per pixel and interpolate;
  three-sensor cameras give full colour resolution at higher cost.

- Event cameras report brightness changes with very fine timing but no
  ordinary still image. Multispectral/hyperspectral cameras can reveal
  material differences. Both add cost and integration work and are not
  needed for the present defects.

Choice and justification: B: global shutter with encoder-triggered
strobe.

# Task 6 – Spatial Sampling

| **Camera** | **mm/px** | **Pixels on 0.4 / 0.1 mm** | **Detect 0.4 / 0.1 mm** | **Size error (mm)** | **MB/s at 15 fps** | **30-day TB** | **Basic ops ms** |
|------------|-----------|----------------------------|-------------------------|---------------------|--------------------|---------------|------------------|
| 0.3 MP     | 0.1875    | 2.1 / 0.5                  | 100% / 0%               | 0.030               | 4.6                | 1.1           | 0.7              |
| 2 MP       | 0.0750    | 5.3 / 1.3                  | 100% / 33%              | 0.010               | 28.8               | 6.6           | 4.8              |
| 6 MP       | 0.0400    | 10.0 / 2.5                 | 100% / 100%             | 0.005               | 90                 | 20.7          | 21.2             |

<img src="report_assets/media/image6.png"
style="width:6in;height:1.88889in" />

Figure 6: The same strip region at three resolutions

- MB/s and storage assume an 8-bit Bayer full frame and one saved image
  per strip.

- Frame rate: spare length is 90 − 60 = 30 mm, so fps ≥ 400/30 = 13.3.
  If a strip were 90 mm ALONG the belt there would be no margin and
  encoder triggering would be essential.

- 0.3 MP gives only 2.1 pixels on a 0.4 mm defect. It met Nyquist’s
  minimum and missed none in this ideal simulation, but lens blur and
  lower contrast would reduce this, so the 0.5% limit is not assured.

- INTER_AREA averages pixels and limits aliasing; INTER_NEAREST can skip
  small defects and jag edges.

- 6 MP ran basic operations fast enough, but the full pipeline at 6 MP
  was not timed.

- Super-resolution such as Real-ESRGAN invents plausible detail. It
  cannot recover evidence the sensor never recorded and should not be
  used for audit images.

Choice and justification: 2 MP: 5.3 pixels on a 0.4 mm defect with
moderate data rate.

# Task 7 – Quantization

| **Bits** | **Crack contrast (grey levels, ± SD)** | **Detection** | **False alarm** | **PNG size of one grey frame (KB)** |
|----------|----------------------------------------|---------------|-----------------|-------------------------------------|
| 8        | 9.9 ± 1.1                              | 100.0%        | 0.0%            | 737                                 |
| 6        | 10.1 ± 1.1                             | 100.0%        | 0.0%            | 389                                 |
| 5        | 9.8 ± 1.3                              | 100.0%        | 0.0%            | 93                                  |
| 4        | 10.3 ± 5.4                             | 76.0%         | 0.0%            | 44                                  |

<img src="report_assets/media/image7.png"
style="width:6.5in;height:0.90278in" />

Figure 7: Smooth ramp with a faint crack: false contouring appears as
bits reduce

- 12-bit raw (4096 levels) stored as uint16 takes twice the space of
  8-bit unpacked, or 1.5× packed. It was not simulated separately; it
  mainly helps with wide dynamic range.

- Daily storage = size × 115,200. PNG sizes from synthetic images are
  optimistic and must be re-measured on real ones.

- 5-bit kept 100% detection here, but it permanently discards detail (ΔE
  and faint marks). It is not recommended as audit evidence without
  validation on real images.

- Under fixed storage, keep spatial resolution and 8 bits, and save only
  the strip region with lossless compression.

- Image bit depth describes the data captured; INT8 quantization
  describes model arithmetic. They are independent. HDR combines
  exposures to handle glare.

Choice and justification: 8-bit lossless.

# Task 8 – Image Formation: Optics and Lighting

Geometric model: x = f·X/Z. Photometric model: f(x,y) = i(x,y)·r(x,y).
For a 7.2 mm wide sensor, 120 mm FOV and 300 mm distance: f = Z·w/(FOV +
w) = 300×7.2/127.2 = 17.0 mm; use 16 mm and crop.

Perspective error for the 6 mm raised PVC: 300/294 − 1 = 2.04%, which is
0.16 mm on an 8 mm tablet and 1.84 mm on a 90 mm strip.

| **Configuration (modelled)** | **Size error if uncalibrated** | **Illumination non-uniformity** | **Glare** | **Cost**  |
|------------------------------|--------------------------------|---------------------------------|-----------|-----------|
| A. Ambient + standard lens   | 2.04% plus distortion          | 27.8%                           | Severe    | Low       |
| B. Dome + calibrated lens    | Correctable by height          | 4.2%                            | Low       | Medium    |
| C. Dome + telecentric        | Near zero                      | Dome similar to B               | Low       | Very high |

<img src="report_assets/media/image8.png"
style="width:6.5in;height:2.4375in" />

Figure 8: Flat-field correction on an unevenly lit strip

Flat-field correction reduced mean grey-level error from 13.3 to 1.1.
This used the exact known illumination field, so real results will be
weaker. Defect detection before and after was not separately measured.

## Physical emulation record (to be done with a paper-lined cardboard dome)

| **Object / height** | **True size (mm)** | **A measured** | **B measured** |
|---------------------|--------------------|----------------|----------------|
| Coin at 0 mm        |                    |                |                |
| Coin raised 6 mm    |                    |                |                |
| Uniformity (%)      | –                  |                |                |

Monocular depth networks such as Depth Anything mainly give relative
depth and should not be relied on for ±0.2 mm. Use calibrated geometry,
a height sensor or telecentric optics.

Choice and justification: B. Calibrate with a checkerboard
(cv2.findChessboardCorners, cv2.calibrateCamera) at the measurement
height and enclose the station.

# Task 9 – Integrated System

| **Simulated configuration** | **Accuracy** | **Escape** | **False reject** | **ms** |
|-----------------------------|--------------|------------|------------------|--------|
| A. Budget                   | 80.0%        | 4.4%       | 66.7%            | 23     |
| B. Balanced                 | 95.8%        | 1.1%       | 13.3%            | 32     |
| C. Premium\*                | 95.8%        | 1.1%       | 13.3%            | 32     |

\*C was modelled with the same image quality as B, so it shows no
measured advantage; 6 MP, telecentric and 12-bit effects were not
simulated end to end.

| **Indicative listed prices (Dec 2026)**                           | **₹**    |
|-------------------------------------------------------------------|----------|
| 2 MP GigE global-shutter camera (JB Instruments, IndiaMART) \[1\] | 28,000   |
| C-mount lens (Integri Robotics, IndiaMART) \[2\]                  | 7,500    |
| Dome light (Cvit Solution, IndiaMART) \[3\]                       | 18,900   |
| Balanced total, before strobe controller, encoder, cables and tax | 54,400   |
| Alternative branded 2 MP mono camera (Edmund Optics India) \[4\]  | 1,52,663 |
| Premium: one telecentric lens (Edmund Optics India) \[5\]         | 5,98,665 |

The listed telecentric lens alone exceeds the ₹2,00,000 budget. The
budget configuration price depends on the USB camera chosen and needs a
quotation. Listings must be confirmed with vendors (colour sensor, size,
lens fit).

<img src="report_assets/media/image9.png"
style="width:6.5in;height:2.70833in" />

Figure 9: End-to-end block diagram with time allocation (design targets)

Time budget: about 130 ms against the 600 ms limit.

| **Decision**                 | **Justification**      | **What if not**               |
|------------------------------|------------------------|-------------------------------|
| Global shutter + strobe      | No skew, little blur   | Blurred, skewed defects       |
| Hooded dome                  | Even light, less glare | All pipelines fail on dimming |
| 2 MP                         | 5.3 px per 0.4 mm      | Weak small-defect margin      |
| L\*a\*b\*                    | Robust to dimming      | Colour errors                 |
| 8-bit lossless, strip region | Keeps evidence         | Loss of faint detail          |
| SVM on 3 levels              | Best accuracy          | Higher escapes                |

Predictions versus results: blur, light sensitivity and depth ranking
were supported. A result against simple theory: 0.3 MP detected every
0.4 mm defect despite only 2.1 pixels, because the simulation has high
contrast and no lens blur. Testing only clean, well-lit images would
hide the failure seen under dimming. Touching strips and cast shadows
were not tested.

- Escape limit: 1.1% is above 0.5%. Raise the rejection sensitivity and
  re-test. Roughly 600 defective strips with no misses are needed to
  show a rate below 0.5% with 95% confidence.

- Storage: 2 TB over 3,456,000 images allows only about 0.58 MB each. A
  1200×800 Bayer strip region is 0.96 MB, so about 1.7:1 lossless
  compression is needed, with no spare. Verify this or add storage.

- Maintenance: clean the dome and window, re-check calibration and keep
  a reference strip for daily validation.

- Fourth option, smart camera with AI accelerator: it offloads the PC
  and simplifies wiring, but needs a quotation and audit-friendly model
  version control. Keep B until a trial shows a benefit.

| **Application**          | **Sensing band**       | **Sampling / quantization**        | **Formation model**                  |
|--------------------------|------------------------|------------------------------------|--------------------------------------|
| Medical X-ray            | X-ray                  | Fine; 12–16 bit                    | Attenuation (transmission)           |
| Satellite remote sensing | Visible, IR, microwave | Metres/pixel; 10–16 bit            | Reflection, emission or radar return |
| Number-plate reading     | Visible / near-IR      | Enough pixels per character; 8-bit | Reflection, retro-reflection         |

# Task 10 – Re-apply and Adapt

- Invalid assumptions: smallest defect (0.4 → 0.1 mm), belt speed (0.4 →
  0.8 m/s), stable light (daylight), reflected imaging only, decision
  time (0.6 → 0.375 s) and data volume. The Task 9 system must not be
  retained unchanged.

- For at least 3 pixels on 0.1 mm: ≤0.033 mm/px, so at least 3,600
  pixels across 120 mm (4,096 used). Blur of 0.05 mm at 800 mm/s needs
  exposure ≤62 µs. Line scan needs about 27,300 lines/s.

- Strip region 3072×2048 at 8-bit = 6.3 MB: about 25 MB/s at 4 strips/s
  (within Gigabit Ethernet) and about 22 TB per 30 days per view, far
  above 2 TB.

| **Strategy** | **mm/px** | **Pixels on 0.1 mm** | **Blur (mm)** | **Contrast left** | **Transmission defects** |
|--------------|-----------|----------------------|---------------|-------------------|--------------------------|
| A retain     | 0.075     | 1.3                  | 0.080         | 81%               | No                       |
| B modify     | 0.029     | 3.4                  | 0.040         | 100%              | No                       |
| C redesign   | 0.029     | 3.4                  | 0.032         | 100%              | Yes                      |

Old front-end test: at 0.075 mm/px only 33% of 0.1 mm spots were
detected. The PC, lens mount approach and software structure can be
reused; the camera and exposure cannot. Processing at the new size was
not timed: scaling by pixel count suggests roughly 0.25 s, which leaves
little margin within 0.375 s.

Physical limit: aluminium foil is opaque, so tablet coating cracks
cannot be back-lit after sealing. Inspect tablets by transmission BEFORE
the foil is applied (only where the tablet and PVC transmit enough
light), and back-light the sealed foil separately to find pin-holes, if
the PVC side allows the light through. Both need a physical feasibility
test.

| **Strategy** | **Storage**        | **Cost**                  | **Robustness to daylight** |
|--------------|--------------------|---------------------------|----------------------------|
| A            | Similar to now     | Lowest                    | Poor                       |
| B            | ~22 TB             | Camera quotation needed   | Good with hood             |
| C            | ~44 TB (two views) | Highest; quotation needed | Good with enclosure        |

- Decision: REDESIGN (C), combining B’s high resolution and hood. Keep
  the edge PC, OpenCV pipeline and calibration method.

- The ₹2,00,000 budget, 2 TB storage and timing are not yet proven. Ask
  for more storage or permission to keep full images only for rejects
  and samples, subject to the regulator.

- It would no longer be suitable if the belt exceeds 0.8 m/s or if
  tablets or packaging block the transmitted light.

- Few-shot foundation models can help with new defects, but limited
  samples and domain shift affect false accepts and rejects. Freeze
  model versions, log inputs and scores, validate on a held-out set and
  keep human review.

# Conclusion

Controlled lighting matters most: a 25% drop in light defeated every
pipeline, while controlled simulation gave strong results with a
three-level design. Before deployment, the system needs real-image
testing, a lower escape rate, a storage solution and physical tests for
transmission imaging.

# References

\[1\] IndiaMART, industrial cameras:
https://m.indiamart.com/impcat/industrial-cameras.html

\[2\] IndiaMART, Integri Robotics lenses:
https://m.indiamart.com/integrirobotics-and-automation/camera-lens.html

\[3\] IndiaMART, Cvit Solution lights:
https://m.indiamart.com/cvit-solution/machine-vision-light.html

\[4\] Edmund Optics India, Alvium G5-203m:
https://www.edmundoptics.in/p/allied-vision-alvium-g5-203m-117-2mp-c-mount-5gige-poe-monochrome-camera/58078/

\[5\] Edmund Optics India, telecentric lens:
https://www.edmundoptics.in/p/006x-goldtlt-telecentric-lens-mount-included/50205/

# Appendix A – Manual Grading Sheet

Grade each strip as O (OK), M (missing), B (broken) or W (wrong colour;
the intended colour is shown in the label). Do round 2 on another day
without seeing round 1. For approach B, view the enlarged,
contrast-enhanced image. Note the total time.

<img src="report_assets/media/image10.png"
style="width:6.5in;height:5.2in" />

Figure 10: 30 strips for grading

| **Strip** | **E1 R1** | **E1 R2** | **E2 R1** | **E2 R2** | **E3 R1** | **E3 R2** |
|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
| S01       |           |           |           |           |           |           |
| S02       |           |           |           |           |           |           |
| S03       |           |           |           |           |           |           |
| S04       |           |           |           |           |           |           |
| S05       |           |           |           |           |           |           |
| S06       |           |           |           |           |           |           |
| S07       |           |           |           |           |           |           |
| S08       |           |           |           |           |           |           |
| S09       |           |           |           |           |           |           |
| S10       |           |           |           |           |           |           |
| S11       |           |           |           |           |           |           |
| S12       |           |           |           |           |           |           |
| S13       |           |           |           |           |           |           |
| S14       |           |           |           |           |           |           |
| S15       |           |           |           |           |           |           |
| S16       |           |           |           |           |           |           |
| S17       |           |           |           |           |           |           |
| S18       |           |           |           |           |           |           |
| S19       |           |           |           |           |           |           |
| S20       |           |           |           |           |           |           |
| S21       |           |           |           |           |           |           |
| S22       |           |           |           |           |           |           |
| S23       |           |           |           |           |           |           |
| S24       |           |           |           |           |           |           |
| S25       |           |           |           |           |           |           |
| S26       |           |           |           |           |           |           |
| S27       |           |           |           |           |           |           |
| S28       |           |           |           |           |           |           |
| S29       |           |           |           |           |           |           |
| S30       |           |           |           |           |           |           |

Make separate copies for approach A and approach B. Total time:
\_\_\_\_\_\_

Larger grading pages (6 strips each) are in Task01/grading in the
repository. Enter results in sheet_A.csv and sheet_B.csv, then run
Task01/kappa.py.

# Appendix B – Key Code (full programs are in the task folders)

## Feature extraction and classification

def feats(img, col):  
"""B/C: locate 10 pockets, measure tablet area fraction and LAB
difference per pocket."""  
g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)  
lab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB).astype(np.float32)  
ref=cv2.cvtColor(np.uint8(\[\[COL\[col\]\]\]),cv2.COLOR_BGR2LAB)\[0,0\].astype(np.float32)  
circles=cv2.HoughCircles(cv2.GaussianBlur(g,(9,9),2),cv2.HOUGH_GRADIENT,1.2,150,param1=60,param2=18,minRadius=50,maxRadius=72)  
found = \[\] if circles is None else circles\[0\]  
F=\[\]  
for r in range(2):  
for c in range(5):  
gx,gy=200+px(11+17\*c),200+px(17+26\*r)  
near=\[p for p in found if np.hypot(p\[0\]-gx,p\[1\]-gy)\<40\]  
cx,cy=(int(near\[0\]\[0\]),int(near\[0\]\[1\])) if near else (gx,gy)  
roi=lab\[cy-60:cy+60,cx-60:cx+60\]  
m=np.zeros((120,120),np.uint8); cv2.circle(m,(60,60),51,1,-1)  
dab=np.linalg.norm(roi\[...,1:\]-ref\[1:\],axis=2)  
tab=((dab\<12)&(np.abs(roi\[...,0\]-ref\[0\])\<45)&(m\>0))  
frac=tab.sum()/m.sum()  
med=np.median(roi\[m\>0\],axis=0)  
F.append(\[frac, np.linalg.norm(med\[1:\]-ref\[1:\])/40,
abs(med\[0\]-ref\[0\])/100\])  
return np.array(F,np.float32)  
def rule(F):  
i=int(np.argmin(F\[:,0\])); f=F\[i\]  
if F\[:,1\].max()\>0.4 and F\[int(F\[:,1\].argmax()),2\]\<0.6: return
'wrong'  
if f\[0\]\<0.3: return 'missing'  
if f\[0\]\<0.88: return 'broken'  
return 'ok'  
def worst(F):  
a=F\[np.argmin(F\[:,0\])\]; b=F\[np.argmax(F\[:,1\])\]  
return np.r\_\[a,b\].astype(np.float32)

## m-connectivity labelling

def m_label(b):  
"""m-adjacency labelling (BFS). A diagonal link is used only if no
shared 4-neighbour exists."""  
H,W=b.shape; lab=np.zeros((H,W),int); n=0  
for y,x in zip(\*np.nonzero(b)):  
if lab\[y,x\]: continue  
n+=1; lab\[y,x\]=n; st=\[(y,x)\]  
while st:  
cy,cx=st.pop()  
for dy in (-1,0,1):  
for dx in (-1,0,1):  
ny,nx=cy+dy,cx+dx  
if (dy or dx) and 0\<=ny\<H and 0\<=nx\<W and b\[ny,nx\] and not
lab\[ny,nx\]:  
if dy and dx and (b\[cy,nx\] or b\[ny,cx\]): continue  
lab\[ny,nx\]=n; st.append((ny,nx))  
return n,lab
