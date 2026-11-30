# Lab 9 – Edge Detection with OpenCV

From the repository root, open the lab folder and install the dependencies.

```powershell
cd lab9
python --version
python -m pip install -r requirements.txt
```

Save the Moodle image as `ATU.jpeg` or `ATU.jpg` in this folder. Run with
`--preview` to see the original in an OpenCV window. Press any key in that
window to open the Matplotlib figures.

```powershell
python edge_detection.py --preview
```

Repeat the pipeline with a second image. Replace `second-image.jpg` with its
actual filename. The default Canny thresholds are 100 and 200.

```powershell
python edge_detection.py second-image.jpg
python edge_detection.py second-image.jpg --canny 50 125
python edge_detection.py second-image.jpg --canny 150 300
```

Compare which outlines appear at each setting. In the Sobel threshold plots,
white pixels meet or exceed the displayed threshold. The manual detector
adds the absolute differences to the right and below each pixel where those
neighbours exist.
