Place Serbian license plate images in this directory.

Each image should be a JPEG or PNG file.
The corresponding ground-truth labels must be added to `data/ground_truth.json`
in the following format:

    {
      "plates": [
        { "filename": "plate_001.jpg", "text": "BG 123-AB" },
        { "filename": "plate_002.jpg", "text": "NS 456-CD" }
      ]
    }

Serbian plate format examples:
  BG 123-AB  (Belgrade)
  NS 456-CD  (Novi Sad)
  NI 789-EF  (Niš)
  KG 111-GH  (Kragujevac)
